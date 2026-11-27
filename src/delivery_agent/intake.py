"""Квалификация задачи (область SG1 графа навыков, этап «Квалификация задачи» TO-BE).

Сценарий: заказчик пишет заявку → A1 нормализация → A2 поиск похожих задач (RAG) →
параллельно A3 DoR, A4 тип, A5 объём → A6 маршрут (код) →
    hotfix: A7 срочная эскалация лиду;
    не хватает данных: A8 вопросы + проект AC → ответ заказчика → A10 → снова A3 (цикл, максимум N раундов);
    готово: A11 декомпозиция при объёме > 500 строк → A12 исполнитель (код) → A13 пакет лиду (H1).
Лид подтверждает, правит или отклоняет; после подтверждения карточки создаются в трекере.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

from . import prompts
from .deps import Deps, esc, numbered
from .llm import LLMUnavailable
from .models import (
    Button,
    Card,
    Clarification,
    Classification,
    Decomposition,
    DoRResult,
    DraftAC,
    Outgoing,
    PackageEdit,
    ScopeGuess,
)
from .observability import Run
from .rules import choose_route, dor_gaps, estimate_size, majority_dor, rank_assignees
from .storage import now_iso
from .tracker import TrackerError

log = logging.getLogger("delivery_agent.intake")

DOR_TITLES = {
    "goal": "цель",
    "acceptance_criteria": "проверяемые критерии приёмки",
    "scope_single": "одна задача (не смешаны две)",
    "inputs_examples": "примеры входа и выхода",
    "access_data": "данные и доступы",
    "deadline": "срок",
}
TYPE_TITLES = {"bug": "ошибка", "feature": "доработка", "refactoring": "рефакторинг", "incident": "инцидент"}


class IntakeService:
    def __init__(self, d: Deps):
        self.d = d

    # ------------------------------------------------------------------ вход
    async def start(self, user_id: int, chat_id: int, text: str) -> list[Outgoing]:
        """Новая заявка заказчика."""
        run = Run(self.d.store, "intake", prompt_version=self.d.s.prompt_version)
        task_id = f"T-{uuid.uuid4().hex[:4].upper()}"
        try:
            async with run.step("A1", "Чтение и нормализация заявки") as st:
                card = await self.d.llm.json(Card, system=prompts.NORMALIZE, user=f"<request>{text}</request>", temperature=0.0)
                st.detail = card.title
            if not card.is_work_request:
                run.finish("success", "not_a_task")
                return [Outgoing(chat_id, texts_not_a_task())]
            self.d.store.insert(
                "tasks",
                {
                    "task_id": task_id,
                    "run_id": run.run_id,
                    "customer_id": user_id,
                    "customer_chat": chat_id,
                    "state": "qualifying",
                    "raw_request": text,
                    "card": card.model_dump(),
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                },
            )
            run.bind(task_id)
            self.d.store.event(task_id, "task_received", {"chars": len(text)})
            analysis = await self._analyze(run, card)
            return await self._act(run, self.d.store.get_task(task_id), card, analysis)
        except LLMUnavailable as exc:
            return self._degraded(run, task_id, user_id, chat_id, text, exc)
        except Exception as exc:  # noqa: BLE001 — любой сбой фиксируем в журнале и честно сообщаем
            log.exception("intake failed")
            run.finish("error", "internal_error", error=exc)
            return [Outgoing(chat_id, texts_internal_error(run.run_id))]

    async def answer(self, task: dict, text: str) -> list[Outgoing]:
        """Ответ заказчика на уточняющие вопросы (A10) и повторная квалификация."""
        run = Run(self.d.store, "intake_answer", task["task_id"], self.d.s.prompt_version)
        chat = task["customer_chat"]
        try:
            clar = (task.get("analysis") or {}).get("clarification") or {}
            async with run.step("A10", "Разбор ответа заказчика") as st:
                card = await self.d.llm.json(
                    Card,
                    system=prompts.MERGE_ANSWER.format(
                        card=json.dumps(task["card"], ensure_ascii=False),
                        questions=numbered(clar.get("questions", [])),
                        draft_ac=numbered(clar.get("draft_ac", [])),
                    ),
                    user=f"<answer>{text}</answer>",
                )
                card.is_work_request = True
                st.detail = f"AC: {len(card.acceptance_criteria)}"
            self.d.store.update("tasks", "task_id", task["task_id"], {"card": card.model_dump(), "updated_at": now_iso()})
            self.d.store.event(task["task_id"], "customer_answered", {"round": task["rounds"]})
            analysis = await self._analyze(run, card)
            return await self._act(run, self.d.store.get_task(task["task_id"]), card, analysis)
        except LLMUnavailable as exc:
            return self._degraded(run, task["task_id"], task["customer_id"], chat, text, exc)
        except Exception as exc:  # noqa: BLE001
            log.exception("intake answer failed")
            run.finish("error", "internal_error", error=exc)
            return [Outgoing(chat, texts_internal_error(run.run_id))]

    async def accept_draft_ac(self, task: dict) -> list[Outgoing]:
        """Заказчик подтвердил предложенные AC кнопкой (H1). Это решение человека: пункт DoR «критерии приёмки»
        закрывается правилом, модель его больше не пересматривает. Остальные пункты проверяются заново."""
        run = Run(self.d.store, "intake_answer", task["task_id"], self.d.s.prompt_version)
        chat = task["customer_chat"]
        clar = (task.get("analysis") or {}).get("clarification") or {}
        draft = [ac.replace("(предположение)", "").strip() for ac in clar.get("draft_ac", [])]
        card = Card(**task["card"])
        card.acceptance_criteria = draft
        self.d.store.update("tasks", "task_id", task["task_id"], {"card": card.model_dump(), "updated_at": now_iso()})
        self.d.store.event(task["task_id"], "ac_confirmed", {"count": len(draft)})
        try:
            analysis = await self._analyze(run, card)
            return await self._act(run, self.d.store.get_task(task["task_id"]), card, analysis)
        except LLMUnavailable as exc:
            return self._degraded(run, task["task_id"], task["customer_id"], chat, task["raw_request"], exc)
        except Exception as exc:  # noqa: BLE001
            log.exception("accept AC failed")
            run.finish("error", "internal_error", error=exc)
            return [Outgoing(chat, texts_internal_error(run.run_id))]

    def _ac_confirmed(self, tid: str) -> bool:
        return self.d.store.one("SELECT 1 FROM events WHERE entity_id = ? AND kind = 'ac_confirmed'", (tid,)) is not None

    async def escalate_now(self, task: dict) -> list[Outgoing]:
        """Заказчик сам передаёт заявку тимлиду как есть (нет данных для ответа) — без оставшихся раундов уточнений."""
        run = Run(self.d.store, "intake_answer", task["task_id"], self.d.s.prompt_version)
        tid, chat = task["task_id"], task["customer_chat"]
        self.d.store.event(tid, "customer_escalated", {"round": task["rounds"]})
        try:
            card, analysis = Card(**task["card"]), task["analysis"]
            package = await self._package(run, card, analysis, kind="incomplete", rounds=task["rounds"])
        except LLMUnavailable as exc:
            return self._degraded(run, tid, task["customer_id"], chat, task["raw_request"], exc)
        self._save(tid, "awaiting_lead", analysis, package, lead_asked=True)
        lead = self.d.lead_chat(chat)
        run.finish("handoff", "escalated_by_customer", human_required=True)
        return [
            Outgoing(chat, f"Заявка {tid} передана тимлиду с открытыми вопросами. Я сообщу о решении."),
            Outgoing(lead, self.d.addressed("Тимлид", lead, chat, render_package(tid, package)), lead_buttons(tid)),
        ]

    def cancel(self, task: dict) -> list[Outgoing]:
        self.d.store.update("tasks", "task_id", task["task_id"], {"state": "cancelled", "closed_at": now_iso(), "updated_at": now_iso()})
        self.d.store.event(task["task_id"], "cancelled_by_customer")
        return [Outgoing(task["customer_chat"], f"Заявка {task['task_id']} отменена.")]

    # ------------------------------------------------------------- анализ
    async def _analyze(self, run: Run, card: Card) -> dict:
        query = f"{card.title}. {card.description}"
        async with run.step("A2", "Поиск похожих задач и модулей") as st:
            hits = await self.d.kb.search(query, kind="task", k=5)
            similar = [doc.meta for doc, _ in hits]
            st.detail = ", ".join(t["id"] for t in similar)
        card_json = json.dumps(card.model_dump(), ensure_ascii=False)
        similar_txt = "\n".join(
            f"- {t['id']}: {t['title']} (модули: {', '.join(t['modules'])}; вид: {t['change_kind']}; дифф {t['actual_lines']} строк)"
            for t in similar
        )
        modules_txt = "\n".join(f"- {k}: {v}" for k, v in self.d.kb.modules.items())

        async def dor() -> DoRResult:
            async with run.step("A3", "Проверка по Definition of Ready") as st:
                system = prompts.DOR_CHECK.format(dor=self.d.kb.dor_text)
                votes = self.d.s.dor_votes
                results = await asyncio.gather(
                    *(
                        self.d.llm.json(
                            DoRResult, system=system, user=f"<request>{card_json}</request>", temperature=0.0 if votes == 1 else 0.4
                        )
                        for _ in range(votes)
                    ),
                    return_exceptions=votes > 1,
                )
                valid = [r for r in results if isinstance(r, DoRResult)]
                if not valid:
                    raise results[0]
                r = majority_dor(valid)
                st.detail = (",".join(dor_gaps(r)) or "ok") + (f" (голосов: {len(valid)})" if votes > 1 else "")
                return r

        async def classify() -> Classification:
            async with run.step("A4", "Классификация типа и срочности") as st:
                r = await self.d.llm.json(Classification, system=prompts.CLASSIFY, user=f"<request>{card_json}</request>", temperature=0.0)
                st.detail = f"{r.task_type}/{r.urgency}"
                return r

        async def scope() -> ScopeGuess:
            async with run.step("A5", "Оценка размера изменений") as st:
                r = await self.d.llm.json(
                    ScopeGuess,
                    system=prompts.SCOPE.format(modules=modules_txt, similar=similar_txt or "—"),
                    user=f"<request>{card_json}</request>",
                )
                r.modules = [m for m in r.modules if m in self.d.kb.modules] or list(self.d.kb.modules)[:1]
                st.detail = f"{r.change_kind}: {', '.join(r.modules)}"
                return r

        dor_r, cls_r, scope_r = await asyncio.gather(dor(), classify(), scope())
        size = estimate_size(scope_r, similar, self.d.s.pr_size_limit)
        return {
            "dor": dor_r.model_dump(),
            "gaps": dor_gaps(dor_r),
            "classification": cls_r.model_dump(),
            "scope": scope_r.model_dump(),
            "size": size.__dict__ | {"label": size.label()},
            "similar": [t["id"] for t in similar],
        }

    # --------------------------------------------------------------- маршрут
    async def _act(self, run: Run, task: dict, card: Card, analysis: dict) -> list[Outgoing]:
        cls = Classification(**analysis["classification"])
        dor = DoRResult(**analysis["dor"])
        if self._ac_confirmed(task["task_id"]):
            for item in dor.items:  # AC подтверждены заказчиком — решение человека важнее оценки модели
                if item.key == "acceptance_criteria":
                    item.status, item.evidence = "ok", "критерии подтверждены заказчиком"
            analysis["dor"] = dor.model_dump()
            analysis["gaps"] = dor_gaps(dor)
        async with run.step("A6", "Выбор маршрута квалификации") as st:
            route = choose_route(card, cls, dor, task["rounds"], self.d.s.max_clarification_rounds)
            st.detail = f"{route.kind}: {route.reason}"
        analysis["route"] = route.__dict__
        tid, chat = task["task_id"], task["customer_chat"]
        self.d.store.event(tid, "routed", {"route": route.kind, "gaps": analysis["gaps"], "round": task["rounds"]})

        if route.kind == "hotfix":
            package = await self._package(run, card, analysis, kind="hotfix", rounds=task["rounds"])
            async with run.step("A7", "Срочная эскалация инцидента") as st:
                self._save(tid, "awaiting_lead", analysis, package, lead_asked=True)
                lead = self.d.lead_chat(chat)
                st.detail = f"лиду в чат {lead}"
            run.finish("handoff", "hotfix_escalated", human_required=True)
            return [
                Outgoing(chat, f"Заявка {tid} распознана как инцидент на проде и передана тимлиду вне очереди."),
                Outgoing(
                    lead,
                    self.d.addressed("Тимлид", lead, chat, render_package(tid, package)),
                    [[Button("Создать hotfix-задачу", f"hf_ok:{tid}"), Button("Не инцидент", f"hf_no:{tid}")]],
                ),
            ]

        if route.kind in ("clarify", "confirm_ac"):
            gaps_txt = ", ".join(DOR_TITLES[g] for g in analysis["gaps"])
            card_txt = f"<request>{json.dumps(card.model_dump(), ensure_ascii=False)}</request>"
            async with run.step("A8", "Формулирование вопросов и проекта AC") as st:
                if route.kind == "confirm_ac":
                    draft = await self.d.llm.json(DraftAC, system=prompts.DRAFT_AC, user=card_txt)
                    clar = Clarification.model_construct(questions=[], draft_ac=draft.draft_ac, message=draft.message)
                    st.detail = f"проект AC: {len(draft.draft_ac)} критериев"
                else:
                    clar = await self.d.llm.json(Clarification, system=prompts.CLARIFY.format(gaps=gaps_txt), user=card_txt)
                    st.detail = f"{len(clar.questions)} вопросов"
            analysis["clarification"] = clar.model_dump()
            async with run.step("A9", "Публикация запроса уточнений") as st:
                rounds = task["rounds"] + 1
                self.d.store.update(
                    "tasks",
                    "task_id",
                    tid,
                    {"state": "awaiting_customer", "analysis": analysis, "rounds": rounds, "updated_at": now_iso()},
                )
                self.d.store.event(tid, "clarification_requested", {"round": rounds, "questions": len(clar.questions)})
                st.detail = f"раунд {rounds}"
            run.finish("success", "needs_info" if route.kind == "clarify" else "ac_confirmation_requested")
            ac_done = self._ac_confirmed(tid)
            buttons: list[list[Button]] = []
            if not ac_done:  # AC уже подтверждены — повторно их не предлагаем, иначе кажется, что агент ходит по кругу
                buttons.append(
                    [Button("Подтвердить критерии" if route.kind == "confirm_ac" else "Принять предложенные AC", f"ac_ok:{tid}")]
                )
            if ac_done or rounds >= 2:  # выход из цикла по решению заказчика: нет данных — пусть решает тимлид
                buttons.append([Button("Передать тимлиду как есть", f"to_lead:{tid}")])
            buttons.append([Button("Отменить заявку", f"cancel:{tid}")])
            text = render_clarification(tid, card, clar, gaps_txt, rounds, self.d.s.max_clarification_rounds, ac_done=ac_done)
            return [Outgoing(chat, text, buttons)]

        kind = "incomplete" if route.kind == "escalate_incomplete" else "normal"
        package = await self._package(run, card, analysis, kind=kind, rounds=task["rounds"])
        self._save(tid, "awaiting_lead", analysis, package, lead_asked=True)
        lead = self.d.lead_chat(chat)
        msg_customer = (
            f"Заявка {tid} передана тимлиду: за {task['rounds']} раунда уточнений не удалось закрыть все пункты, решение примет человек."
            if kind == "incomplete"
            else f"Заявка {tid} прошла проверку готовности и передана тимлиду на подтверждение. Я сообщу, когда задача будет заведена."
        )
        run.finish(
            "handoff" if kind == "incomplete" else "success",
            "escalated_incomplete" if kind == "incomplete" else "sent_to_lead",
            human_required=kind == "incomplete",
        )
        return [
            Outgoing(chat, msg_customer),
            Outgoing(lead, self.d.addressed("Тимлид", lead, chat, render_package(tid, package)), lead_buttons(tid)),
        ]

    async def _package(self, run: Run, card: Card, analysis: dict, *, kind: str, rounds: int) -> dict:
        size = analysis["size"]
        subtasks: list[dict] = []
        if kind == "normal" and size["needs_decomposition"]:
            async with run.step("A11", "Проектирование декомпозиции") as st:
                dec = await self.d.llm.json(
                    Decomposition,
                    system=prompts.DECOMPOSE.format(limit=self.d.s.pr_size_limit, modules=", ".join(self.d.kb.modules)),
                    user=f"<request>{json.dumps(card.model_dump(), ensure_ascii=False)}</request>",
                )
                subtasks = [s.model_dump() for s in dec.subtasks]
                st.detail = f"{len(subtasks)} подзадач"
        async with run.step("A12", "Рекомендация исполнителя") as st:
            try:
                load = await self.d.tracker.open_load()
            except TrackerError as exc:  # трекер недоступен — рекомендуем без учёта загрузки, но помечаем
                log.warning("загрузка команды недоступна: %s", exc)
                load = {}
                st.status = "fallback"
            recent: dict[str, list[str]] = {}
            for t in self.d.kb.tasks:
                for m in t["modules"]:
                    recent.setdefault(m, []).append(t["assignee"])
            ranked = rank_assignees(analysis["scope"]["modules"], self.d.kb.developers, load, recent)
            st.detail = ", ".join(f"{c.login}={c.score}" for c in ranked[:3])
        cls = analysis["classification"]
        return {
            "kind": kind,
            "title": card.title,
            "goal": card.goal,
            "description": card.description,
            "acceptance_criteria": card.acceptance_criteria,
            "inputs_examples": card.inputs_examples,
            "deadline": card.deadline,
            "task_type": cls["task_type"],
            "urgency": cls["urgency"],
            "modules": analysis["scope"]["modules"],
            "size": size,
            "similar": analysis["similar"],
            "assignee": ranked[0].__dict__,
            "backup": ranked[1].__dict__ if len(ranked) > 1 else None,
            "subtasks": subtasks,
            "gaps": analysis["gaps"],
            "dor_summary": analysis["dor"]["summary"],
            "rounds": rounds,
        }

    def _save(self, tid: str, state: str, analysis: dict, package: dict, lead_asked: bool = False) -> None:
        data = {"state": state, "analysis": analysis, "package": package, "updated_at": now_iso()}
        if lead_asked:
            data["lead_asked_at"] = now_iso()
        self.d.store.update("tasks", "task_id", tid, data)
        self.d.store.event(tid, "package_sent", {"kind": package["kind"], "est_lines": package["size"]["lines"]})

    def _degraded(self, run: Run, task_id: str, user_id: int, chat_id: int, text: str, exc: Exception) -> list[Outgoing]:
        """Модель недоступна: не теряем заявку, передаём человеку как есть (контролируемое ограничение функций)."""
        if self.d.store.get_task(task_id) is None:
            self.d.store.insert(
                "tasks",
                {
                    "task_id": task_id,
                    "run_id": run.run_id,
                    "customer_id": user_id,
                    "customer_chat": chat_id,
                    "state": "manual",
                    "raw_request": text,
                    "card": {},
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                },
            )
            run.bind(task_id)
        else:
            self.d.store.update("tasks", "task_id", task_id, {"state": "manual", "updated_at": now_iso()})
        self.d.store.event(task_id, "degraded_to_manual", {"error": str(exc)[:200]})
        run.finish("handoff", "llm_unavailable_handoff", human_required=True, error=exc)
        lead = self.d.lead_chat(chat_id)
        return [
            Outgoing(
                chat_id, f"Сервис анализа временно недоступен. Заявка {task_id} сохранена и передана тимлиду для ручной квалификации."
            ),
            Outgoing(
                lead,
                self.d.addressed(
                    "Тимлид", lead, chat_id, f"<b>Ручная квалификация {task_id}</b>\nИИ-анализ недоступен. Текст заявки:\n\n{esc(text)}"
                ),
            ),
        ]

    # ------------------------------------------------------- решения лида
    async def lead_approve(self, task: dict) -> list[Outgoing]:
        run = Run(self.d.store, "lead_decision", task["task_id"], self.d.s.prompt_version)
        pkg, tid = task["package"], task["task_id"]
        self.d.store.update("tasks", "task_id", tid, {"state": "approved", "lead_decided_at": now_iso(), "updated_at": now_iso()})
        self.d.store.event(tid, "lead_approved", {"edits": task["lead_edits"]})
        try:
            async with run.step("A13", "Создание карточек в трекере после подтверждения") as st:
                urls = await self._create_issues(tid, pkg)
                st.detail = ", ".join(urls)
        except TrackerError as exc:
            self.d.store.event(tid, "tracker_failed", {"error": str(exc)[:200]})
            run.finish("error", "tracker_error", error=exc, error_stage="A13")
            lead = self.d.lead_chat(task["customer_chat"])
            return [
                Outgoing(
                    lead,
                    f"Пакет {tid} подтверждён, но трекер недоступен ({esc(exc)}). Подтверждение сохранено, карточка будет создана повторной попыткой.",
                    [[Button("Повторить создание", f"lead_ok:{tid}")]],
                )
            ]
        self.d.store.update(
            "tasks", "task_id", tid, {"state": "created", "issue_urls": urls, "closed_at": now_iso(), "updated_at": now_iso()}
        )
        self.d.store.event(tid, "issue_created", {"issues": len(urls)})
        run.finish("success", "issue_created")
        links = "\n".join(urls)
        lead = self.d.lead_chat(task["customer_chat"])
        out = [Outgoing(task["customer_chat"], f"Задача {tid} заведена и назначена: {esc(pkg['assignee']['name'])}.\n{links}")]
        if lead != task["customer_chat"]:
            out.append(Outgoing(lead, f"Карточки по {tid} созданы:\n{links}"))
        return out

    async def lead_reject(self, task: dict) -> list[Outgoing]:
        run = Run(self.d.store, "lead_decision", task["task_id"], self.d.s.prompt_version)
        tid = task["task_id"]
        self.d.store.update(
            "tasks", "task_id", tid, {"state": "rejected", "lead_decided_at": now_iso(), "closed_at": now_iso(), "updated_at": now_iso()}
        )
        self.d.store.event(tid, "lead_rejected")
        run.finish("success", "rejected_by_lead")
        return [
            Outgoing(task["customer_chat"], f"Тимлид отклонил заявку {tid}. Если задача ещё актуальна, опишите её заново с уточнениями.")
        ]

    async def lead_edit(self, task: dict, edit_text: str) -> list[Outgoing]:
        run = Run(self.d.store, "lead_decision", task["task_id"], self.d.s.prompt_version)
        tid, pkg = task["task_id"], task["package"]
        lead = self.d.lead_chat(task["customer_chat"])
        try:
            team = ", ".join(f"{d['login']} ({d['name']})" for d in self.d.kb.developers)
            async with run.step("A13", "Применение правок лида к пакету") as st:
                edit = await self.d.llm.json(
                    PackageEdit,
                    system=prompts.EDIT_PACKAGE.format(team=team, package=json.dumps(pkg, ensure_ascii=False)),
                    user=f"<edit>{edit_text}</edit>",
                )
                st.detail = edit.change_summary
        except LLMUnavailable as exc:
            run.finish("error", "llm_unavailable", error=exc)
            return [
                Outgoing(
                    lead,
                    "Не удалось применить правки: сервис анализа недоступен. Попробуйте позже или подтвердите пакет как есть.",
                    lead_buttons(tid),
                )
            ]
        pkg |= {
            "title": edit.title,
            "goal": edit.goal,
            "description": edit.description,
            "acceptance_criteria": edit.acceptance_criteria,
            "task_type": edit.task_type,
        }
        dev = self.d.kb.developer(edit.assignee)
        if dev and dev["login"] != pkg["assignee"]["login"]:
            pkg["assignee"] = {"login": dev["login"], "name": dev["name"], "score": None, "reasons": ["назначен тимлидом"]}
        self.d.store.update("tasks", "task_id", tid, {"package": pkg, "lead_edits": task["lead_edits"] + 1, "updated_at": now_iso()})
        self.d.store.event(tid, "lead_edited", {"summary": edit.change_summary})
        run.finish("success", "package_edited")
        return [Outgoing(lead, f"Правки применены: {esc(edit.change_summary)}\n\n{render_package(tid, pkg)}", lead_buttons(tid))]

    async def hotfix_confirm(self, task: dict) -> list[Outgoing]:
        return await self.lead_approve(task)

    async def hotfix_reject(self, task: dict) -> list[Outgoing]:
        """Лид решил, что это не инцидент: продолжаем обычную квалификацию."""
        run = Run(self.d.store, "lead_decision", task["task_id"], self.d.s.prompt_version)
        card = Card(**task["card"])
        analysis = task["analysis"]
        analysis["classification"] |= {"is_incident": False, "task_type": "bug", "urgency": "high"}
        self.d.store.event(task["task_id"], "hotfix_downgraded")
        try:
            return await self._act(run, task, card, analysis)
        except LLMUnavailable as exc:
            return self._degraded(run, task["task_id"], task["customer_id"], task["customer_chat"], task["raw_request"], exc)

    async def _create_issues(self, tid: str, pkg: dict) -> list[str]:
        labels = ["source:agent", f"type:{pkg['task_type']}", f"size:{pkg['size']['band']}", f"dev:{pkg['assignee']['login']}"]
        labels += [f"module:{m}" for m in pkg["modules"]]
        if pkg["kind"] == "hotfix":
            labels.append("hotfix")
        parent = await self.d.tracker.create_issue(pkg["title"], issue_body(tid, pkg), labels, marker=f"delivery-agent:task:{tid}")
        urls = [parent]
        if pkg["subtasks"]:
            parent_no = parent.rstrip("/").rsplit("/", 1)[-1]
            lines = []
            for i, sub in enumerate(pkg["subtasks"], 1):
                body = (
                    f"Часть задачи #{parent_no}.\n\n## Описание\n{sub['description']}\n\n## Критерии приёмки\n"
                    + "\n".join(f"- [ ] {a}" for a in sub["acceptance_criteria"])
                    + f"\n\n## Оценка\n~{sub['est_lines']} строк, модули: {', '.join(sub['modules'])}"
                )
                sub_labels = ["source:agent", f"type:{pkg['task_type']}", f"dev:{pkg['assignee']['login']}"] + [
                    f"module:{m}" for m in sub["modules"] if m in self.d.kb.modules
                ]
                url = await self.d.tracker.create_issue(
                    f"{pkg['title']}: {sub['title']}", body, sub_labels, marker=f"delivery-agent:task:{tid}:{i}"
                )
                urls.append(url)
                lines.append(f"- [ ] #{url.rsplit('/', 1)[-1]} {sub['title']}")
            await self.d.tracker.update_issue_body(
                parent, issue_body(tid, pkg) + "\n\n## Подзадачи\n" + "\n".join(lines) + f"\n\n<!-- delivery-agent:task:{tid} -->"
            )
        return urls


# ---------------------------------------------------------------- тексты


def lead_buttons(tid: str) -> list[list[Button]]:
    return [[Button("Подтвердить", f"lead_ok:{tid}"), Button("Править", f"lead_edit:{tid}"), Button("Отклонить", f"lead_no:{tid}")]]


def texts_not_a_task() -> str:
    return (
        "Я принимаю заявки на доработку сервисов и провожу предревью merge request.\n"
        "Опишите задачу своими словами: что нужно, зачем и как проверить результат. Для предревью: /review &lt;ссылка на PR&gt;."
    )


def texts_internal_error(run_id: str) -> str:
    return f"Не удалось обработать сообщение из-за внутренней ошибки. Она записана в журнал (запуск {run_id}). Попробуйте ещё раз."


def render_clarification(tid: str, card: Card, clar: Clarification, gaps: str, rounds: int, max_rounds: int, ac_done: bool = False) -> str:
    if ac_done and clar.questions:
        return (
            f"<b>Заявка {tid}: {esc(card.title)}</b>\nКритерии приёмки приняты. Чтобы взять задачу в работу, осталось: {esc(gaps)}.\n\n"
            f"<b>Вопросы</b>\n{numbered(clar.questions)}\n\n"
            f"Ответьте одним сообщением. Если данных нет — передайте заявку тимлиду как есть. Раунд уточнений {rounds} из {max_rounds}."
        )
    if not clar.questions:
        return (
            f"<b>Заявка {tid}: {esc(card.title)}</b>\n{esc(clar.message)}\n\n"
            f"<b>Критерии приёмки по вашему описанию</b>\n{numbered(clar.draft_ac)}\n\n"
            "Подтвердите их кнопкой или ответьте сообщением, что поправить."
        )
    return (
        f"<b>Заявка {tid}: {esc(card.title)}</b>\n{esc(clar.message)}\n\n"
        f"Не хватает: {esc(gaps)}.\n\n<b>Вопросы</b>\n{numbered(clar.questions)}\n\n"
        f"<b>Проект критериев приёмки</b>\n{numbered(clar.draft_ac)}\n\n"
        f"Ответьте одним сообщением или примите проект AC кнопкой. Раунд уточнений {rounds} из {max_rounds}."
    )


def render_package(tid: str, p: dict) -> str:
    head = {"hotfix": "Инцидент — срочная эскалация", "incomplete": "Пакет с открытыми вопросами", "normal": "Пакет квалификации"}[
        p["kind"]
    ]
    a = p["assignee"]
    backup = f"; запасной — {esc(p['backup']['name'])}" if p.get("backup") else ""
    parts = [
        f"<b>{head} {tid}</b>",
        f"<b>{esc(p['title'])}</b>",
        f"Цель: {esc(p['goal']) or '—'}",
        f"Описание: {esc(p['description'])}",
        f"<b>Критерии приёмки</b>\n{numbered(p['acceptance_criteria'])}",
        f"Тип: {TYPE_TITLES.get(p['task_type'], p['task_type'])}, срочность: {p['urgency']}",
        f"Оценка: {p['size']['label']}, модули: {', '.join(p['modules'])} (по похожим: {', '.join(p['size']['basis'][:3]) or '—'})",
        f"Исполнитель: {esc(a['name'])} — {esc('; '.join(a['reasons']))}{backup}",
    ]
    if p["subtasks"]:
        parts.append(
            "<b>Декомпозиция</b> (оценка больше 500 строк)\n"
            + "\n".join(f"{i}. {esc(s['title'])} — ~{s['est_lines']} строк" for i, s in enumerate(p["subtasks"], 1))
        )
    if p["gaps"]:
        parts.append("Не закрыто по DoR: " + ", ".join(DOR_TITLES[g] for g in p["gaps"]))
    parts.append(f"Раундов уточнения: {p['rounds']}. DoR: {esc(p['dor_summary'])}")
    return "\n\n".join(parts)


def issue_body(tid: str, p: dict) -> str:
    ac = "\n".join(f"- [ ] {a}" for a in p["acceptance_criteria"]) or "- [ ] уточнить у заказчика"
    return (
        f"## Цель\n{p['goal'] or '—'}\n\n## Описание\n{p['description']}\n\n## Критерии приёмки\n{ac}\n\n"
        + (f"## Примеры\n{p['inputs_examples']}\n\n" if p.get("inputs_examples") else "")
        + f"## Оценка\n{p['size']['label']}, модули: {', '.join(p['modules'])}. "
        f"Основание: похожие задачи {', '.join(p['size']['basis'][:3]) or '—'}.\n\n"
        f"## Исполнитель\n{p['assignee']['name']}\n\n"
        f"## Квалификация\nТип: {TYPE_TITLES.get(p['task_type'], p['task_type'])}, срочность: {p['urgency']}. "
        f"Раундов уточнения: {p['rounds']}. Срок: {p.get('deadline') or 'не указан'}.\n"
        f"Заявка {tid} квалифицирована ИИ-агентом поставки задач и подтверждена тимлидом."
    )
