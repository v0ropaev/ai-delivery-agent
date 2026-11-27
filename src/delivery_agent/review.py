"""ИИ-предревью merge request (область SG4 графа, этап «ИИ-предревью» TO-BE).

Сценарий: разработчик присылает ссылку на PR → C3 проверка размера (код, пороги стандарта) →
D1 сборка контекста (дифф с номерами строк, AC связанной задачи, CLAUDE.md, стандарт) →
параллельно D2 логика, D3 безопасность, D4 необратимость и тесты, D5 соответствие AC →
D6 разметка blocker/nit/later (код по правилам стандарта) → D7 публикация в PR (только COMMENT) →
D8 черновики later-карточек (автор подтверждает) → D9 решение:
    есть blocker — автор исправляет или обосновывает, «Перепроверить» запускает новый цикл с E2-сверкой;
    blocker нет — D10 бриф ревьюеру-человеку.
После max_review_cycles без сходимости — передача ревьюеру-человеку (handoff).
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid

import numpy as np

from . import prompts
from .deps import Deps, esc, numbered
from .llm import LLMUnavailable
from .models import Button, CheckResult, Finding, Outgoing, RecheckResult, ReviewBrief
from .observability import Run
from .rules import dedupe, label_finding, size_mode
from .storage import now_iso
from .tracker import PRFile, PullRequest, TrackerError, parse_pr_url

log = logging.getLogger("delivery_agent.review")
CHECKS = [
    ("D2", "Поиск логических ошибок и регрессий", prompts.CHECK_LOGIC),
    ("D3", "Проверка безопасности данных", prompts.CHECK_SECURITY),
    ("D4", "Проверка необратимости и тестов", prompts.CHECK_IRREVERSIBLE),
    ("D5", "Сверка со scope и AC", prompts.CHECK_SCOPE),
]
CLOSES = re.compile(r"(?:closes|fixes|resolves|close|fix|resolve|задача|issue)\s*#(\d+)", re.I)
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class ReviewService:
    def __init__(self, d: Deps):
        self.d = d

    # ----------------------------------------------------------------- старт
    async def start(self, chat_id: int, url: str) -> list[Outgoing]:
        try:
            number = parse_pr_url(url, self.d.s.github_repo)
        except TrackerError as exc:
            return [Outgoing(chat_id, esc(exc))]
        existing = self.d.store.one(
            "SELECT review_id FROM reviews WHERE repo = ? AND pr_number = ? AND state NOT IN ('ready_for_human','handoff','cancelled') "
            "ORDER BY created_at DESC LIMIT 1",
            (self.d.s.github_repo, number),
        )
        if existing:
            return await self.recheck(self.d.store.get_review(existing["review_id"]))

        run = Run(self.d.store, "review", prompt_version=self.d.s.prompt_version)
        review_id = f"R-{uuid.uuid4().hex[:4].upper()}"
        run.bind(review_id)
        try:
            pr, files, ctx = await self._context(run, number)
            self.d.store.insert(
                "reviews",
                {
                    "review_id": review_id,
                    "run_id": run.run_id,
                    "pr_url": pr.url,
                    "repo": self.d.s.github_repo,
                    "pr_number": number,
                    "head_sha": pr.head_sha,
                    "dev_chat": chat_id,
                    "state": "checking",
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                },
            )
            self.d.store.event(review_id, "review_started", {"pr": number, "size": pr.size})
            async with run.step("C3", "Проверка размера диффа") as st:
                mode = size_mode(pr.size, self.d.s.pr_size_soft, self.d.s.pr_size_limit, self.d.s.pr_size_hard)
                st.detail = f"{pr.size} строк: {mode}"
            if mode == "refuse":
                self._set(review_id, "handoff", closed=True)
                run.finish("handoff", "size_refused", human_required=True)
                return [
                    Outgoing(
                        chat_id,
                        f"PR #{number}: {pr.size} строк. По стандарту больше {self.d.s.pr_size_hard} строк допускаются только "
                        "автогенерация, миграции и удаление файлов. Разбейте PR или согласуйте исключение с тимлидом — "
                        "автоматическое предревью для такого объёма не запускаю.",
                    )
                ]
            if mode == "split":
                self._set(review_id, "awaiting_size_confirm")
                run.finish("success", "size_confirmation_requested")
                return [
                    Outgoing(
                        chat_id,
                        f"PR #{number}: {pr.size} строк — больше {self.d.s.pr_size_limit}. По стандарту такой PR нужно разбить "
                        "или согласовать с тимлидом до ревью. Если исключение согласовано — продолжу.",
                        [
                            [Button("Исключение согласовано, продолжить", f"rv_go:{review_id}")],
                            [Button("Разобью PR", f"rv_stop:{review_id}")],
                        ],
                    )
                ]
            return await self._cycle(run, self.d.store.get_review(review_id), pr, files, ctx, previous=[])
        except TrackerError as exc:
            run.finish("error", "tracker_error", error=exc)
            return [Outgoing(chat_id, f"Не удалось получить PR из GitHub: {esc(exc)}. Запуск {run.run_id} записан в журнал.")]
        except LLMUnavailable as exc:
            self._set(review_id, "handoff", closed=True)
            run.finish("handoff", "llm_unavailable_handoff", human_required=True, error=exc)
            return [Outgoing(chat_id, "Сервис анализа недоступен, предревью не выполнено. Передайте PR ревьюеру напрямую.")]
        except Exception as exc:  # noqa: BLE001
            log.exception("review failed")
            run.finish("error", "internal_error", error=exc)
            return [Outgoing(chat_id, f"Внутренняя ошибка предревью, записана в журнал (запуск {run.run_id}).")]

    async def size_go(self, review: dict) -> list[Outgoing]:
        run = Run(self.d.store, "review", review["review_id"], self.d.s.prompt_version)
        self.d.store.event(review["review_id"], "size_exception_confirmed")
        try:
            pr, files, ctx = await self._context(run, review["pr_number"])
            return await self._cycle(run, review, pr, files, ctx, previous=[])
        except (TrackerError, LLMUnavailable) as exc:
            run.finish("error", "dependency_error", error=exc)
            return [Outgoing(review["dev_chat"], f"Предревью не выполнено: {esc(exc)}")]

    def size_stop(self, review: dict) -> list[Outgoing]:
        self._set(review["review_id"], "cancelled", closed=True)
        self.d.store.event(review["review_id"], "split_requested")
        return [Outgoing(review["dev_chat"], "Хорошо. Пришлите ссылки на новые PR после разбиения.")]

    async def _two_round_rule(self, run: Run, labeled: list[dict], base_sha: str | None, head_sha: str) -> tuple[list[dict], int]:
        """E3. Повторный цикл: новые nit/later не добавляются; новые blocker — только в файлах, изменённых с прошлой проверки."""
        async with run.step("E3", "Контроль правила двух раундов") as st:
            changed: set[str] | None = None
            if base_sha:
                try:
                    changed = await self.d.tracker.changed_between(base_sha, head_sha)
                except TrackerError as exc:
                    log.warning("compare недоступен, новые blocker не фильтруются по файлам: %s", exc)
                    st.status = "fallback"
            kept = [f for f in labeled if f["label"] == "blocker" and (changed is None or f["file"] in changed)]
            dropped = len(labeled) - len(kept)
            st.detail = f"оставлено {len(kept)}, отброшено {dropped} (новые nit/later и замечания вне изменённых файлов)"
        return kept, dropped

    async def recheck(self, review: dict) -> list[Outgoing]:
        run = Run(self.d.store, "review_recheck", review["review_id"], self.d.s.prompt_version)
        chat = review["dev_chat"]
        try:
            pr, files, ctx = await self._context(run, review["pr_number"])
            if pr.head_sha == review["head_sha"]:
                run.finish("success", "no_changes")
                return [
                    Outgoing(
                        chat, f"В PR #{pr.number} нет новых коммитов с прошлой проверки. Запушьте исправления и нажмите «Перепроверить»."
                    )
                ]
            cycle = review["cycle"] + 1
            base_sha = review["head_sha"]
            self.d.store.update("reviews", "review_id", review["review_id"], {"cycle": cycle, "updated_at": now_iso()})
            review = self.d.store.get_review(review["review_id"])
            previous = [f for f in (review.get("findings") or []) if f["label"] == "blocker" and not f.get("justified")]
            return await self._cycle(run, review, pr, files, ctx, previous=previous, base_sha=base_sha)
        except (TrackerError, LLMUnavailable) as exc:
            run.finish("error", "dependency_error", error=exc)
            return [Outgoing(chat, f"Перепроверка не выполнена: {esc(exc)}. Попробуйте позже.")]
        except Exception as exc:  # noqa: BLE001
            log.exception("recheck failed")
            run.finish("error", "internal_error", error=exc)
            return [Outgoing(chat, f"Внутренняя ошибка перепроверки, записана в журнал (запуск {run.run_id}).")]

    # ------------------------------------------------------------- контекст
    async def _context(self, run: Run, number: int) -> tuple[PullRequest, list[PRFile], dict]:
        async with run.step("D1", "Сборка контекста ревью") as st:
            pr = await self.d.tracker.get_pull(number)
            files = await self.d.tracker.get_pull_files(number)
            parts = []
            for path in [p.strip() for p in self.d.s.review_context_paths.split(",") if p.strip()]:
                content = await self.d.tracker.get_file(path, pr.head_sha)
                if content:
                    parts.append(f"--- {path} ---\n{content[:5000]}")
            rules = "\n\n".join(parts) or "нет"
            ac = "AC не найдены: в описании PR нет ссылки на задачу (Closes #N)."
            m = CLOSES.search(f"{pr.title}\n{pr.body}")
            if m:
                issue = await self.d.tracker.get_issue(int(m.group(1)))
                if issue:
                    ac = f"Задача #{issue['number']}: {issue['title']}\n{_section(issue.get('body') or '', 'Критерии приёмки') or issue.get('body', '')}"
            diff, valid = annotate_diff(files, self.d.s.max_diff_chars)
            st.detail = f"PR #{number}: {len(files)} файлов, {pr.size} строк"
        return pr, files, {"rules": rules[:9000], "ac": ac[:3000], "diff": diff, "valid": valid}

    # ----------------------------------------------------------------- цикл
    async def _cycle(
        self, run: Run, review: dict, pr: PullRequest, files: list[PRFile], ctx: dict, previous: list[dict], base_sha: str | None = None
    ) -> list[Outgoing]:
        rid, chat, cycle = review["review_id"], review["dev_chat"], review["cycle"]
        labeled = await self.analyze(run, pr.title, pr.body, ctx)
        counts = {k: sum(1 for x in labeled if x["label"] == k) for k in ("blocker", "nit", "later")}

        dropped = 0
        if review["cycle"] > 1:
            labeled, dropped = await self._two_round_rule(run, labeled, base_sha, pr.head_sha)

        matrix: list[dict] = []
        if previous:
            async with run.step("E2", "Сверка исправлений с blocker прошлого цикла") as st:
                rr = await self.d.llm.json(
                    RecheckResult,
                    system=prompts.RECHECK.format(
                        blockers=numbered([f"{b['file']}:{b.get('line')} — {b['title']}: {b['why']}" for b in previous])
                    ),
                    user=f"<diff>\n{ctx['diff']}\n</diff>",
                )
                for s in rr.statuses:
                    if 1 <= s.index <= len(previous):
                        matrix.append({"title": previous[s.index - 1]["title"], "status": s.status, "evidence": s.evidence})
                st.detail = ", ".join(m["status"] for m in matrix)

        async with run.step("D7", "Публикация замечаний в MR") as st:
            body, comments = render_review(labeled, matrix, cycle, dropped)
            review_url = await self.d.tracker.post_review(pr.number, pr.head_sha, body, comments)
            st.detail = f"{len(comments)} построчных"
        self.d.store.update("reviews", "review_id", rid, {"findings": labeled, "head_sha": pr.head_sha, "updated_at": now_iso()})
        self.d.store.event(rid, "review_published", {"cycle": cycle} | counts)

        blockers = [f for f in labeled if f["label"] == "blocker"]
        later = [i for i, f in enumerate(labeled) if f["label"] == "later"]
        out: list[Outgoing] = []

        async with run.step("D9", "Решение о готовности к человеческому ревью") as st:
            st.detail = "blockers" if blockers else "clean"
        if blockers and cycle >= self.d.s.max_review_cycles:
            self._set(rid, "handoff", closed=True)
            reviewer = self.d.reviewer_chat(chat)
            run.finish("handoff", "review_cycles_exceeded", human_required=True)
            out += [
                Outgoing(chat, f"Предревью PR #{pr.number} не сошлось за {cycle} цикла. Передаю ревьюеру-человеку с историей замечаний."),
                Outgoing(
                    reviewer,
                    self.d.addressed(
                        "Ревьюер",
                        reviewer,
                        chat,
                        f"<b>Нужен человек: PR #{pr.number}</b>\n{esc(pr.url)}\nОткрытые blocker:\n{numbered([b['title'] for b in blockers])}",
                    ),
                ),
            ]
            return out
        if blockers:
            self._set(rid, "awaiting_fixes")
            run.finish("success", "blockers_found")
            out.append(Outgoing(chat, render_dev_summary(pr, labeled, matrix, cycle, review_url), dev_buttons(rid, labeled)))
        else:
            history = [f"{f['label']}: {f['title']}" for f in labeled] + [
                f"снят blocker: {m['title']}" for m in matrix if m["status"] == "fixed"
            ]
            async with run.step("D10", "Формирование брифа для ревьюера") as st:
                brief = await self.d.llm.json(
                    ReviewBrief,
                    system=prompts.BRIEF.format(ac=ctx["ac"], history="\n".join(history) or "нет"),
                    user=f"PR #{pr.number}: {pr.title}\n<diff>\n{ctx['diff'][:30000]}\n</diff>",
                )
                brief_md = render_brief_md(brief)
                await self.d.tracker.comment(pr.number, brief_md)
                st.detail = f"{len(brief.risk_zones)} зон риска"
            self._set(rid, "ready_for_human", closed=True)
            self.d.store.event(rid, "ready_for_human", {"cycles": cycle})
            run.finish("success", "clean")
            reviewer = self.d.reviewer_chat(chat)
            out.append(
                Outgoing(
                    chat,
                    render_dev_summary(pr, labeled, matrix, cycle, review_url) + "\n\nBlocker нет — бриф отправлен ревьюеру.",
                    dev_buttons(rid, labeled, recheck=False),
                )
            )
            out.append(Outgoing(reviewer, self.d.addressed("Ревьюер", reviewer, chat, render_brief_tg(pr, brief))))

        if later:
            out.append(
                Outgoing(
                    chat,
                    "<b>Замечания later</b> — проблема реальна, но не этого PR. Создать карточки?\n"
                    + "\n".join(f"{i + 1}. {esc(labeled[i]['title'])}" for i in later),
                    [
                        [Button(f"Создать #{i + 1}", f"later:{rid}:{i}"), Button(f"Пропустить #{i + 1}", f"later_no:{rid}:{i}")]
                        for i in later
                    ],
                )
            )
        return out

    async def analyze(self, run: Run, title: str, body: str, ctx: dict) -> list[dict]:
        """D2–D6: параллельные проверки и разметка. Без побочных эффектов — используется и в проде, и в оценке качества."""
        standard = self.d.kb.standard_text[:7000]
        user = f"PR: {title}\n\nОписание PR:\n{body[:2000]}\n\n<diff>\n{ctx['diff']}\n</diff>"

        async def check(skill_id: str, name: str, prompt: str) -> list[Finding]:
            async with run.step(skill_id, name) as st:
                r = await self.d.llm.json(
                    CheckResult,
                    system=prompt.format(standard=standard, rules=ctx["rules"], ac=ctx["ac"]),
                    user=user,
                    model=self.d.s.model_strong,
                    max_tokens=6000,
                )
                st.detail = f"{len(r.findings)} замечаний"
                return r.findings

        results = await asyncio.gather(*(check(*c) for c in CHECKS))
        async with run.step("D6", "Разметка замечаний по стандарту") as st:
            raw = [f for group in results for f in group]
            findings = dedupe(raw, await self._similarity(raw))
            labeled = []
            for f in findings:
                item = f.model_dump() | {"label": label_finding(f)}
                if item["line"] is not None and item["line"] not in ctx["valid"].get(item["file"], set()):
                    item["line"] = None  # строки нет в диффе — не привязываем, чтобы не сломать публикацию
                labeled.append(item)
            order = {"blocker": 0, "nit": 1, "later": 2}
            labeled.sort(key=lambda x: order[x["label"]])
            counts = {k: sum(1 for x in labeled if x["label"] == k) for k in order}
            st.detail = f"из {len(raw)} после слияния дублей {len(labeled)}: " + ", ".join(f"{k}={v}" for k, v in counts.items())
        return labeled

    async def _similarity(self, findings: list[Finding]) -> list[list[float]] | None:
        """Семантическая близость замечаний для слияния дублей; без эмбеддингов — None (эвристика в rules.dedupe)."""
        if len(findings) < 2:
            return None
        try:
            emb = await self.d.llm.embed([f"{f.title}. {f.why}" for f in findings])
        except LLMUnavailable:
            return None
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return (emb @ emb.T).tolist()

    # -------------------------------------------------- действия разработчика
    async def create_later(self, review: dict, idx: int) -> list[Outgoing]:
        run = Run(self.d.store, "review_later", review["review_id"], self.d.s.prompt_version)
        f = (review.get("findings") or [])[idx]
        try:
            async with run.step("D8", "Создание карточки later") as st:
                body = (
                    f"Найдено при предревью PR #{review['pr_number']}, но проблема не относится к этому PR.\n\n"
                    f"**{f['file']}{':' + str(f['line']) if f.get('line') else ''}**\n\n{f['why']}\n\nПредложение: {f.get('suggested_fix') or '—'}"
                )
                url = await self.d.tracker.create_issue(
                    f"later: {f['title']}", body, ["source:agent", "later"], marker=f"delivery-agent:later:{review['review_id']}:{idx}"
                )
                st.detail = url
        except TrackerError as exc:
            run.finish("error", "tracker_error", error=exc)
            return [Outgoing(review["dev_chat"], f"Карточку создать не удалось: {esc(exc)}")]
        self.d.store.event(review["review_id"], "later_created", {"idx": idx})
        run.finish("success", "later_created")
        return [Outgoing(review["dev_chat"], f"Карточка создана: {url}")]

    def skip_later(self, review: dict, idx: int) -> list[Outgoing]:
        self.d.store.event(review["review_id"], "later_skipped", {"idx": idx})
        return [Outgoing(review["dev_chat"], f"Замечание {idx + 1} пропущено.")]

    def mark_false_positive(self, review: dict, idx: int) -> list[Outgoing]:
        """Обратная связь автора: замечание ложное. Источник метрики «доля полезных замечаний»."""
        findings = review.get("findings") or []
        if not 0 <= idx < len(findings):
            return [Outgoing(review["dev_chat"], "Нет такого замечания.")]
        f = findings[idx]
        self.d.store.event(review["review_id"], "false_positive", {"idx": idx, "label": f["label"], "category": f["category"]})
        if f["label"] == "blocker":
            f["justified"] = True
            self.d.store.update("reviews", "review_id", review["review_id"], {"findings": findings, "updated_at": now_iso()})
        return [
            Outgoing(
                review["dev_chat"],
                f"Замечание {idx + 1} отмечено как ложное. Учту в метриках качества и не буду считать его blocker при перепроверке.",
            )
        ]

    async def justify(self, review: dict, idx: int, text: str) -> list[Outgoing]:
        """Автор обосновывает, почему blocker не проблема: комментарий в PR, blocker снимается с подсчёта."""
        findings = review.get("findings") or []
        if not 0 <= idx < len(findings):
            return [Outgoing(review["dev_chat"], "Нет такого замечания.")]
        f = findings[idx]
        f["justified"] = True
        self.d.store.update("reviews", "review_id", review["review_id"], {"findings": findings, "updated_at": now_iso()})
        try:
            await self.d.tracker.comment(review["pr_number"], f"Обоснование автора по замечанию «{f['title']}»:\n\n{text}")
        except TrackerError as exc:
            return [Outgoing(review["dev_chat"], f"Обоснование сохранено, но в PR не опубликовано: {esc(exc)}")]
        self.d.store.event(review["review_id"], "blocker_justified", {"idx": idx})
        return [Outgoing(review["dev_chat"], f"Обоснование по замечанию {idx + 1} опубликовано в PR. Ревьюер увидит его в треде.")]

    def _set(self, rid: str, state: str, closed: bool = False) -> None:
        data = {"state": state, "updated_at": now_iso()}
        if closed:
            data["closed_at"] = now_iso()
        self.d.store.update("reviews", "review_id", rid, data)


# ---------------------------------------------------------------- дифф


def annotate_diff(files: list[PRFile], max_chars: int) -> tuple[str, dict[str, set[int]]]:
    """Дифф с номерами строк новой версии слева — модель ссылается на реальные строки, код проверяет ссылку."""
    out, valid = [], {}
    for f in files:
        lines_ok: set[int] = set()
        block = [f"### {f.path} ({f.status}, +{f.additions}/-{f.deletions})"]
        new_no = 0
        for raw in f.patch.splitlines():
            m = HUNK.match(raw)
            if m:
                new_no = int(m.group(1))
                block.append(raw)
                continue
            if raw.startswith("-"):
                block.append(f"      {raw}")
            elif raw.startswith("\\"):
                continue
            else:
                lines_ok.add(new_no)
                block.append(f"{new_no:5d} {raw}")
                new_no += 1
        valid[f.path] = lines_ok
        out.append("\n".join(block))
    text = "\n\n".join(out)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[дифф обрезан по лимиту контекста — проверены не все файлы]"
    return text, valid


def _section(md: str, title: str) -> str:
    m = re.search(rf"##\s*{title}\s*\n(.*?)(?=\n## |\Z)", md, re.S)
    return m.group(1).strip() if m else ""


# --------------------------------------------------------------- тексты


def comment_body(f: dict) -> str:
    fix = f"\n\nПредложение: {f['suggested_fix']}" if f.get("suggested_fix") else ""
    return f"**{f['label']}:** {f['title']}\n\n{f['why']}{fix}"


def render_review(labeled: list[dict], matrix: list[dict], cycle: int, dropped: int = 0) -> tuple[str, list[dict]]:
    counts = {k: sum(1 for f in labeled if f["label"] == k) for k in ("blocker", "nit", "later")}
    lines = [
        f"### ИИ-предревью, цикл {cycle}",
        f"blocker: {counts['blocker']} · nit: {counts['nit']} · later: {counts['later']}",
        "",
        "Метки по стандарту команды: `blocker` — не мержим, пока не исправлено; `nit` — на усмотрение автора; "
        "`later` — проблема не этого PR, заводится карточка. ИИ не ставит approve: решение принимает ревьюер.",
    ]
    if cycle > 1:
        lines += [
            "",
            "Повторный цикл по правилу двух раундов: проверяются исправления прошлых blocker и новые blocker в изменённых файлах; "
            "новые nit и later не добавляются" + (f" (отброшено: {dropped})." if dropped else "."),
        ]
    if matrix:
        lines += ["", "**Сверка blocker прошлого цикла**"] + [
            f"- {'исправлено' if m['status'] == 'fixed' else 'осталось'}: {m['title']} — {m['evidence']}" for m in matrix
        ]
    general = [f for f in labeled if f.get("line") is None]
    if general:
        lines += ["", "**Замечания без привязки к строке**"] + [f"- {comment_body(f)} (`{f['file']}`)" for f in general]
    comments = [
        {"path": f["file"], "line": f["line"], "side": "RIGHT", "body": comment_body(f)} for f in labeled if f.get("line") is not None
    ]
    return "\n".join(lines), comments


def render_dev_summary(pr: PullRequest, labeled: list[dict], matrix: list[dict], cycle: int, review_url: str) -> str:
    def fmt(i: int, f: dict) -> str:
        loc = f"{f['file']}:{f['line']}" if f.get("line") else f["file"]
        return f"{i + 1}. <b>{f['label']}</b> {esc(f['title'])} — <code>{esc(loc)}</code>\n   {esc(f['why'])}"

    head = f"<b>Предревью PR #{pr.number}, цикл {cycle}</b>\n{esc(pr.title)}"
    body = "\n".join(fmt(i, f) for i, f in enumerate(labeled)) or "Замечаний нет."
    fixed = [m for m in matrix if m["status"] == "fixed"]
    tail = f"\n\nИсправлено с прошлого цикла: {len(fixed)} из {len(matrix)}." if matrix else ""
    action = ""
    if any(f["label"] == "blocker" for f in labeled):
        action = (
            "\n\nИсправьте blocker или обоснуйте, почему это не проблема: <code>/justify N текст</code>. "
            "После пуша нажмите «Перепроверить». Ложное замечание отметьте кнопкой — это улучшает агента."
        )
    return f"{head}\n\n{body}{tail}\n\nКомментарии в PR: {esc(review_url or pr.url)}{action}"


def dev_buttons(rid: str, labeled: list[dict], recheck: bool = True) -> list[list[Button]]:
    rows: list[list[Button]] = []
    if recheck:
        rows.append([Button("Перепроверить", f"rv_re:{rid}")])
    fp = [Button(f"Ложное {i + 1}", f"fp:{rid}:{i}") for i in range(min(len(labeled), 8))]
    rows += [fp[i : i + 4] for i in range(0, len(fp), 4)]
    return rows


def render_brief_md(b: ReviewBrief) -> str:
    return (
        "### Бриф для ревьюера (ИИ-предревью)\n\n"
        f"{b.summary}\n\n**Где смотреть внимательнее**\n"
        + "\n".join(f"- {r}" for r in b.risk_zones)
        + "\n\n**Покрытие критериев приёмки**\n"
        + "\n".join(f"- {a}" for a in b.ac_coverage)
        + "\n\nBlocker-кандидатов не осталось. Решение об approve — за ревьюером."
    )


def render_brief_tg(pr: PullRequest, b: ReviewBrief) -> str:
    return (
        f"<b>Готово к ревью: PR #{pr.number}</b>\n{esc(pr.title)}\n{esc(pr.url)}\n\n{esc(b.summary)}\n\n"
        f"<b>Где смотреть</b>\n{numbered(b.risk_zones)}\n\n<b>AC</b>\n{numbered(b.ac_coverage)}\n\nSLA первого ответа — 4 часа."
    )
