"""Маршрутизатор агента: нормализация входа → определение намерения → нужный сценарий.

Каждый вход (текст, команда, кнопка, голос, файл) приводится к одному объекту Incoming (лекция 5:
«любой вход — один объект»). Намерение определяет код (команды, состояние диалога), а не модель:
маршрут известен заранее, агентность нужна только внутри навыков.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from .config import Settings, get_settings
from .deps import Deps, esc
from .intake import IntakeService
from .kb import KnowledgeBase
from .llm import LLMClient
from .models import Outgoing
from .review import ReviewService
from .storage import Storage
from .tracker import GitHubTracker

log = logging.getLogger("delivery_agent")
ROLES = {"customer": "заказчик", "lead": "тимлид", "dev": "разработчик", "reviewer": "ревьюер"}

HELP = (
    "<b>ИИ-агент поставки задач</b>\n\n"
    "<b>Заказчику</b>: опишите задачу обычным сообщением — я проверю готовность по DoR, задам уточняющие вопросы, "
    "предложу критерии приёмки и передам тимлиду на подтверждение.\n\n"
    "<b>Разработчику</b>: /review &lt;ссылка на PR&gt; — предревью по стандарту команды (blocker / nit / later), "
    "комментарии в PR и бриф ревьюеру.\n\n"
    "/status — мои заявки и ревью\n/cancel — отменить заявку, ожидающую ответа\n/help — эта справка"
)


@dataclass
class Incoming:
    user_id: int
    chat_id: int
    name: str | None
    kind: str  # text | command | callback | voice | unsupported
    text: str = ""
    event_id: str = ""


class Agent:
    def __init__(self, deps: Deps):
        self.d = deps
        self.intake = IntakeService(deps)
        self.review = ReviewService(deps)

    @classmethod
    def from_settings(cls, s: Settings | None = None) -> Agent:
        s = s or get_settings()
        llm = LLMClient(s)
        deps = Deps(
            s=s,
            store=Storage(s.db_path),
            llm=llm,
            kb=KnowledgeBase(s.kb_dir, llm),
            tracker=GitHubTracker(s.github_token, s.github_repo, s.github_api),
        )
        return cls(deps)

    # --------------------------------------------------------------- вход
    async def handle(self, msg: Incoming) -> list[Outgoing]:
        if msg.event_id and not self.d.store.claim(f"evt:{msg.event_id}"):
            log.info("повторное событие %s пропущено", msg.event_id)
            return []
        user = self.d.store.upsert_user(msg.user_id, msg.chat_id, msg.name)
        if msg.kind == "voice":
            return [Outgoing(msg.chat_id, "Голосовые сообщения пока не поддерживаются — опишите задачу текстом.")]
        if msg.kind == "unsupported":
            return [Outgoing(msg.chat_id, "Этот тип сообщения не поддерживается. Пришлите текст или ссылку на PR.")]
        if msg.kind == "callback":
            return await self._callback(user, msg)
        if msg.kind == "command":
            return await self._command(user, msg)
        return await self._text(user, msg)

    async def _command(self, user: dict, msg: Incoming) -> list[Outgoing]:
        cmd, _, arg = msg.text.partition(" ")
        cmd = cmd.split("@")[0].lower()
        arg = arg.strip()
        chat = msg.chat_id
        if cmd in ("/start", "/help"):
            role_hint = f"\n\nВаша роль: {ROLES[user['role']]}." + (
                " Сменить для демо: /role customer|lead|dev|reviewer" if self.d.s.demo_mode else ""
            )
            return [Outgoing(chat, HELP + role_hint)]
        if cmd == "/role":
            if not self.d.s.demo_mode:
                return [Outgoing(chat, "Роли назначает администратор.")]
            if arg not in ROLES:
                return [Outgoing(chat, "Укажите роль: /role customer | lead | dev | reviewer")]
            self.d.store.set_role(user["user_id"], arg)
            return [Outgoing(chat, f"Роль переключена: {ROLES[arg]}.")]
        if cmd == "/review":
            if not arg:
                return [Outgoing(chat, "Пришлите ссылку: /review https://github.com/owner/repo/pull/1")]
            return await self.review.start(chat, arg)
        if cmd == "/justify":
            parts = arg.split(" ", 1)
            review = self._last_review(chat)
            if not review or len(parts) < 2 or not parts[0].isdigit():
                return [Outgoing(chat, "Формат: /justify N текст обоснования (N — номер замечания из последнего предревью).")]
            return await self.review.justify(review, int(parts[0]) - 1, parts[1])
        if cmd == "/cancel":
            task = self.d.store.open_task_for(user["user_id"])
            return self.intake.cancel(task) if task else [Outgoing(chat, "Нет заявок, ожидающих вашего ответа.")]
        if cmd == "/status":
            return [Outgoing(chat, self._status(user))]
        if cmd == "/new":
            return [Outgoing(chat, "Опишите задачу одним сообщением: что нужно, зачем и как проверить результат.")]
        return [Outgoing(chat, "Неизвестная команда. /help — список возможностей.")]

    async def _text(self, user: dict, msg: Incoming) -> list[Outgoing]:
        text = msg.text.strip()
        if not text:
            return [Outgoing(msg.chat_id, "Пустое сообщение. Опишите задачу текстом.")]
        if len(text) > 4000:
            return [Outgoing(msg.chat_id, "Сообщение слишком длинное (больше 4000 символов). Сократите описание или разбейте на части.")]
        pending = self.d.store.pop_pending(msg.chat_id)
        if pending and pending["kind"] == "lead_edit":
            task = self.d.store.get_task(pending["entity_id"])
            if task and task["state"] == "awaiting_lead":
                return await self.intake.lead_edit(task, text)
        if text.startswith("https://github.com/") and "/pull/" in text:
            return await self.review.start(msg.chat_id, text)
        open_task = self.d.store.open_task_for(user["user_id"])
        if open_task:
            return await self.intake.answer(open_task, text)
        return await self.intake.start(user["user_id"], msg.chat_id, text)

    async def _callback(self, user: dict, msg: Incoming) -> list[Outgoing]:
        action, _, rest = msg.text.partition(":")
        chat = msg.chat_id
        if action in ("ac_ok", "cancel", "to_lead", "lead_ok", "lead_edit", "lead_no", "hf_ok", "hf_no"):
            task = self.d.store.get_task(rest)
            if not task:
                return [Outgoing(chat, "Заявка не найдена.")]
            if action in ("ac_ok", "cancel", "to_lead"):
                if task["customer_id"] != user["user_id"]:
                    return [Outgoing(chat, "Это действие доступно только автору заявки.")]
                if task["state"] != "awaiting_customer":
                    return [Outgoing(chat, f"Заявка {rest} уже обработана.")]
                if action == "to_lead":
                    return await self.intake.escalate_now(task)
                return await self.intake.accept_draft_ac(task) if action == "ac_ok" else self.intake.cancel(task)
            if not self._may(user, "lead"):
                return [Outgoing(chat, "Решение по пакету принимает тимлид.")]
            if task["state"] not in ("awaiting_lead", "approved"):
                return [Outgoing(chat, f"По заявке {rest} решение уже принято.")]
            if action == "lead_ok" or action == "hf_ok":
                return await self.intake.lead_approve(task)
            if action == "lead_no":
                return await self.intake.lead_reject(task)
            if action == "hf_no":
                return await self.intake.hotfix_reject(task)
            self.d.store.set_pending(chat, "lead_edit", rest)
            return [Outgoing(chat, "Напишите правки одним сообщением: например, «исполнитель — Борис, добавь AC про экспорт в CSV».")]

        rid, _, idx = rest.partition(":")
        review = self.d.store.get_review(rid)
        if not review:
            return [Outgoing(chat, "Предревью не найдено.")]
        if review["dev_chat"] != chat and not self.d.s.demo_mode:
            return [Outgoing(chat, "Действие доступно только автору PR.")]
        if action == "rv_go":
            if review["state"] != "awaiting_size_confirm":
                return [Outgoing(chat, "Уже обработано.")]
            return await self.review.size_go(review)
        if action == "rv_stop":
            return self.review.size_stop(review)
        if action == "rv_re":
            if review["state"] != "awaiting_fixes":
                return [Outgoing(chat, "Перепроверка не требуется: предревью уже завершено.")]
            return await self.review.recheck(review)
        if action in ("later", "later_no", "fp") and idx.isdigit():
            i = int(idx)
            if action == "later":
                return await self.review.create_later(review, i)
            if action == "later_no":
                return self.review.skip_later(review, i)
            return self.review.mark_false_positive(review, i)
        return [Outgoing(chat, "Неизвестное действие.")]

    # ------------------------------------------------------------ helpers
    def _may(self, user: dict, role: str) -> bool:
        return self.d.s.demo_mode or user["role"] == role

    def _last_review(self, chat: int) -> dict | None:
        row = self.d.store.one("SELECT review_id FROM reviews WHERE dev_chat = ? ORDER BY updated_at DESC LIMIT 1", (chat,))
        return self.d.store.get_review(row["review_id"]) if row else None

    def _status(self, user: dict) -> str:
        tasks = self.d.store.all(
            "SELECT task_id, state, card, issue_urls FROM tasks WHERE customer_id = ? ORDER BY created_at DESC LIMIT 5", (user["user_id"],)
        )
        reviews = self.d.store.all(
            "SELECT review_id, pr_number, state, cycle FROM reviews WHERE dev_chat = ? ORDER BY created_at DESC LIMIT 5", (user["chat_id"],)
        )
        lines = ["<b>Мои заявки</b>"]
        for t in tasks:
            title = json.loads(t["card"]).get("title", "") if t["card"] else ""
            lines.append(f"{t['task_id']} — {STATE_TITLES.get(t['state'], t['state'])}: {esc(title)}")
        if len(lines) == 1:
            lines.append("нет")
        lines.append("\n<b>Мои предревью</b>")
        lines += [
            f"{r['review_id']} — PR #{r['pr_number']}, цикл {r['cycle']}: {STATE_TITLES.get(r['state'], r['state'])}" for r in reviews
        ] or ["нет"]
        return "\n".join(lines)


STATE_TITLES = {
    "qualifying": "анализируется",
    "awaiting_customer": "ждёт вашего ответа",
    "awaiting_lead": "у тимлида на подтверждении",
    "approved": "подтверждена, создаётся карточка",
    "created": "заведена",
    "rejected": "отклонена тимлидом",
    "cancelled": "отменена",
    "manual": "передана тимлиду вручную",
    "checking": "идёт проверка",
    "awaiting_size_confirm": "ждёт решения по размеру",
    "awaiting_fixes": "ждёт исправлений",
    "ready_for_human": "передано ревьюеру",
    "handoff": "передано человеку",
}
