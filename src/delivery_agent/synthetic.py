"""Синтетическая история эксплуатации агента за несколько недель — для дашборда и отработки мониторинга.

Почему синтетика: агент запущен в песочнице, реальных запусков — десятки, а метрики процесса нужно показать
на периоде с динамикой. Параметры взяты из реальных замеров живых прогонов (длительность и стоимость навыков,
число вызовов модели) и из интервью AS-IS. Каждая строка помечена is_synthetic=1, генерация воспроизводима (seed).

В историю заложены:
- выпуски версий промптов v1.0 → v1.1 → v1.2 с улучшением качества (меньше раундов, меньше правок лида, выше точность);
- сбой провайдера LLM 12.11.2026 10:00–13:00 МСК: основная модель отдаёт 5xx, часть запросов уходит на резерв,
  часть — в handoff человеку; на дашборде видно падение успешности и как найти причину по журналу;
- редкие ошибки GitHub (502 на чтении PR, 503 при создании карточки) — повторяющаяся ошибка в журнале.
"""

from __future__ import annotations

import csv
import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .config import ROOT

MSK = timedelta(hours=3)
START = datetime(2026, 10, 12, tzinfo=UTC)  # понедельник
OUTAGE = (datetime(2026, 11, 12, 7, 0, tzinfo=UTC), datetime(2026, 11, 12, 10, 0, tzinfo=UTC))  # 10:00–13:00 МСК
RELEASES = [  # (дата выпуска, версия, параметры качества)
    (datetime(2026, 10, 12, tzinfo=UTC), "v1.0", {"rounds": 1.9, "no_edit": 0.55, "fp": 0.42, "clean2": 0.62, "confirm_ac": 0.05}),
    (datetime(2026, 11, 2, tzinfo=UTC), "v1.1", {"rounds": 1.45, "no_edit": 0.67, "fp": 0.28, "clean2": 0.74, "confirm_ac": 0.18}),
    (datetime(2026, 11, 16, tzinfo=UTC), "v1.2", {"rounds": 1.15, "no_edit": 0.77, "fp": 0.18, "clean2": 0.84, "confirm_ac": 0.22}),
]
FAST, STRONG, FALLBACK = "anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5", "openai/gpt-5.6-luna"
SKILL_NAMES = {
    "A1": "Чтение и нормализация заявки",
    "A2": "Поиск похожих задач и модулей",
    "A3": "Проверка по Definition of Ready",
    "A4": "Классификация типа и срочности",
    "A5": "Оценка размера изменений",
    "A6": "Выбор маршрута квалификации",
    "A7": "Срочная эскалация инцидента",
    "A8": "Формулирование вопросов и проекта AC",
    "A9": "Публикация запроса уточнений",
    "A10": "Разбор ответа заказчика",
    "A11": "Проектирование декомпозиции",
    "A12": "Рекомендация исполнителя",
    "A13": "Создание карточек в трекере после подтверждения",
    "C3": "Проверка размера диффа",
    "D1": "Сборка контекста ревью",
    "D2": "Поиск логических ошибок и регрессий",
    "D3": "Проверка безопасности данных",
    "D4": "Проверка необратимости и тестов",
    "D5": "Сверка со scope и AC",
    "D6": "Разметка замечаний по стандарту",
    "D7": "Публикация замечаний в MR",
    "D8": "Создание карточки later",
    "D9": "Решение о готовности к человеческому ревью",
    "D10": "Формирование брифа для ревьюера",
    "E2": "Сверка исправлений с blocker прошлого цикла",
    "E3": "Контроль правила двух раундов",
}
PARALLEL = {"A3", "A4", "A5", "D2", "D3", "D4", "D5"}
LLM_SKILLS = {
    "A1": FAST,
    "A3": FAST,
    "A4": FAST,
    "A5": FAST,
    "A8": FAST,
    "A10": FAST,
    "A11": FAST,
    "D2": STRONG,
    "D3": STRONG,
    "D4": STRONG,
    "D5": STRONG,
    "E2": FAST,
    "D10": FAST,
}


def iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat(timespec="seconds")


def version_at(t: datetime) -> tuple[str, dict]:
    current = RELEASES[0]
    for r in RELEASES:
        if t >= r[0]:
            current = r
    return current[1], current[2]


def in_outage(t: datetime) -> bool:
    return OUTAGE[0] <= t < OUTAGE[1]


def work_time(t: datetime, rnd: random.Random) -> datetime:
    """Сдвигает время в рабочие часы 9:00–19:00 МСК, будни."""
    local = t + MSK
    while local.weekday() >= 5 or local.hour >= 19:
        local = (local + timedelta(days=1)).replace(hour=9, minute=rnd.randint(0, 50))
    if local.hour < 9:
        local = local.replace(hour=9, minute=rnd.randint(0, 50))
    return local - MSK


@dataclass
class Out:
    runs: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.o = Out()

    # ------------------------------------------------------------- примитивы
    def event(self, t: datetime, entity: str, kind: str, payload: dict | None = None) -> None:
        self.o.events.append(
            {"ts": iso(t), "entity_id": entity, "kind": kind, "payload": json.dumps(payload or {}, ensure_ascii=False), "is_synthetic": 1}
        )

    def run(
        self,
        t: datetime,
        scenario: str,
        entity: str,
        skills: list[str],
        outcome: str,
        *,
        status: str = "success",
        human: bool = False,
        error: tuple[str, str, str] | None = None,
        fail_at: str | None = None,
    ) -> datetime:
        """Записывает запуск и его шаги; возвращает время окончания."""
        run_id = "s" + uuid.UUID(int=self.r.getrandbits(128)).hex[:11]
        version, _ = version_at(t)
        cur = t
        cost = tin = tout = calls = 0
        outage = in_outage(t)
        group_start = group_end = None
        for sk in skills:
            if sk in PARALLEL:  # навыки одной параллельной группы стартуют одновременно, группа длится по самому долгому
                if group_start is None:
                    group_start = group_end = cur
                cur = group_start
            elif group_start is not None:
                cur, group_start = group_end, None
            model = LLM_SKILLS.get(sk)
            st_status, err, attempts = "success", None, 1
            if model:
                base = 2.6 if model == FAST else 9.5
                dur = max(0.4, self.r.gauss(base, base * 0.25))
                ti = int(self.r.gauss(1400 if model == FAST else 5900, 250))
                to = int(self.r.gauss(380 if model == FAST else 1450, 120))
                c = (ti * 0.10 + to * 0.50) / 1e6 if model == FAST else (ti * 2.0 + to * 10.0) / 1e6
                if outage and self.r.random() < 0.75:
                    model, attempts, st_status = FALLBACK, 4, "fallback"
                    dur += self.r.uniform(6, 14)
                    c = (ti * 0.2 + to * 1.2) / 1e6
                elif self.r.random() < 0.02:
                    attempts += 1
                    dur += self.r.uniform(1.5, 3)
                calls += attempts
            else:
                dur = {"A2": 0.6, "A12": 0.5, "A13": 1.3, "D1": 2.2, "D7": 4.5, "D8": 1.2}.get(sk, 0.01) * self.r.uniform(0.7, 1.4)
                ti = to = 0
                c = 0.0
                if sk in ("A2", "D6"):
                    c = 2e-6
            if fail_at == sk:
                st_status, err = "error", f"{error[0]}: {error[1]}" if error else "Error"
            self.o.steps.append(
                {
                    "run_id": run_id,
                    "skill_id": sk,
                    "skill_name": SKILL_NAMES[sk],
                    "started_at": iso(cur),
                    "duration_s": round(dur, 3),
                    "status": st_status,
                    "model": model,
                    "attempts": attempts,
                    "tokens_in": max(ti, 0),
                    "tokens_out": max(to, 0),
                    "cost_usd": round(c, 6),
                    "error": err,
                    "detail": None,
                    "is_synthetic": 1,
                }
            )
            cur += timedelta(seconds=dur)
            if group_start is not None:
                group_end = max(group_end, cur)
            cost += c
            tin += max(ti, 0)
            tout += max(to, 0)
            if fail_at == sk:
                break
        if group_start is not None:
            cur = group_end
        row = {
            "run_id": run_id,
            "trace_id": uuid.UUID(int=self.r.getrandbits(128)).hex,
            "scenario": scenario,
            "entity_id": entity,
            "started_at": iso(t),
            "finished_at": iso(cur),
            "duration_s": round((cur - t).total_seconds(), 3),
            "status": status,
            "outcome": outcome,
            "human_required": int(human),
            "llm_calls": calls,
            "tokens_in": tin,
            "tokens_out": tout,
            "cost_usd": round(cost, 6),
            "error_stage": None,
            "error_type": None,
            "error_message": None,
            "prompt_version": version,
            "is_synthetic": 1,
        }
        if error:
            row |= {"error_stage": fail_at, "error_type": error[0], "error_message": error[2]}
        self.o.runs.append(row)
        return cur

    # ------------------------------------------------------------- квалификация
    def intake(self, t: datetime, tid: str) -> None:
        _, q = version_at(t)
        r = self.r
        if r.random() < 0.05:
            self.run(t, "intake", None, ["A1"], "not_a_task")
            return
        if in_outage(t) and r.random() < 0.35:
            end = self.run(
                t,
                "intake",
                tid,
                ["A1"],
                "llm_unavailable_handoff",
                status="handoff",
                human=True,
                error=("LLMUnavailable", "503", "LLM недоступна или вернула невалидный ответ: Error code: 503 upstream unavailable"),
                fail_at="A1",
            )
            self.event(t, tid, "task_received")
            self.event(end, tid, "degraded_to_manual", {"error": "503"})
            return
        self.event(t, tid, "task_received")
        base = ["A1", "A2", "A3", "A4", "A5", "A6"]
        if r.random() < 0.04:  # инцидент
            end = self.run(t, "intake", tid, base + ["A12", "A7"], "hotfix_escalated", status="handoff", human=True)
            self.event(end, tid, "routed", {"route": "hotfix"})
            self.event(end, tid, "package_sent", {"kind": "hotfix"})
            if r.random() < 0.8:
                t2 = end + timedelta(minutes=r.uniform(3, 25))
                e2 = self.run(t2, "lead_decision", tid, ["A13"], "issue_created")
                self.event(e2, tid, "lead_approved", {"edits": 0})
                self.event(e2, tid, "issue_created", {"issues": 1})
            else:
                self.event(end + timedelta(minutes=15), tid, "hotfix_downgraded")
            return

        # число раундов уточнения: Пуассон вокруг среднего версии
        rounds = 0
        lam = q["rounds"]
        while r.random() < lam / (lam + 1) and rounds < 3:
            rounds += 1
        cur = t
        scenario = "intake"
        for i in range(rounds):
            confirm = r.random() < q["confirm_ac"]
            outcome = "ac_confirmation_requested" if confirm else "needs_info"
            end = self.run(cur, scenario, tid, base + ["A8", "A9"], outcome)
            self.event(end, tid, "routed", {"route": "confirm_ac" if confirm else "clarify", "round": i})
            self.event(end, tid, "clarification_requested", {"round": i + 1})
            if r.random() < 0.06:  # заказчик не вернулся
                self.event(end + timedelta(days=2), tid, "cancelled_by_customer")
                return
            delay = timedelta(hours=r.lognormvariate(1.6, 1.0))  # медиана ~5 ч: заказчик часто отвечает на следующий день
            cur = work_time(end + delay, r)
            scenario = "intake_answer"
            self.event(cur, tid, "ac_confirmed" if confirm else "customer_answered", {"round": i + 1})
        incomplete = rounds == 3 and r.random() < 0.5
        tail = ["A12", "A13"] if not incomplete else ["A12", "A13"]
        big = r.random() < 0.12
        skills = (base if scenario == "intake" else ["A10", "A2", "A3", "A4", "A5", "A6"]) + (["A11"] if big else []) + tail[:1]
        fallback_err = big and r.random() < 0.15
        end = self.run(
            cur,
            scenario,
            tid,
            skills,
            "escalated_incomplete" if incomplete else "sent_to_lead",
            status="handoff" if incomplete else "success",
            human=incomplete,
        )
        if fallback_err:
            self.o.steps[-2]["status"] = "fallback"
            self.o.steps[-2]["error"] = None
        self.event(end, tid, "routed", {"route": "escalate_incomplete" if incomplete else "package"})
        self.event(end, tid, "package_sent", {"kind": "incomplete" if incomplete else "normal", "est_lines": int(r.gauss(260, 120))})
        # решение лида
        t_lead = work_time(end + timedelta(minutes=r.lognormvariate(3.6, 0.9)), r)
        edits = 0
        while r.random() > q["no_edit"] and edits < 2:
            edits += 1
            e = self.run(t_lead, "lead_decision", tid, ["A13"], "package_edited")
            self.o.runs[-1]["llm_calls"] = 1
            self.o.runs[-1]["cost_usd"] = round(r.uniform(0.0008, 0.0016), 6)
            self.event(e, tid, "lead_edited")
            t_lead = e + timedelta(minutes=r.uniform(2, 15))
        if r.random() < 0.05:
            e = self.run(t_lead, "lead_decision", tid, [], "rejected_by_lead")
            self.event(e, tid, "lead_rejected")
            return
        self.event(t_lead, tid, "lead_approved", {"edits": edits})
        if r.random() < 0.015:
            e = self.run(
                t_lead,
                "lead_decision",
                tid,
                ["A13"],
                "tracker_error",
                status="error",
                error=("TrackerError", "GitHub 503", "GitHub 503: Service Unavailable"),
                fail_at="A13",
            )
            self.event(e, tid, "tracker_failed", {"error": "503"})
            t_lead = e + timedelta(minutes=r.uniform(3, 20))
        e = self.run(t_lead, "lead_decision", tid, ["A13"], "issue_created")
        self.event(e, tid, "issue_created", {"issues": 3 if big else 1})

    # ------------------------------------------------------------- предревью
    def review(self, t: datetime, rid: str) -> None:
        _, q = version_at(t)
        r = self.r
        self.event(t, rid, "review_started", {"size": int(r.gauss(170, 120))})
        if r.random() < 0.04:
            self.run(t, "review", rid, ["D1", "C3"], "size_confirmation_requested")
            self.event(t, rid, "split_requested")
            return
        if r.random() < 0.025:
            self.run(
                t,
                "review",
                rid,
                ["D1"],
                "tracker_error",
                status="error",
                error=("TrackerError", "GitHub 502", "Не удалось получить PR из GitHub: GitHub 502: Bad Gateway"),
                fail_at="D1",
            )
            t = t + timedelta(minutes=r.uniform(2, 10))
        if in_outage(t) and r.random() < 0.3:
            self.run(
                t,
                "review",
                rid,
                ["D1", "C3", "D2", "D3", "D4", "D5"],
                "llm_unavailable_handoff",
                status="handoff",
                human=True,
                error=("LLMUnavailable", "503", "LLM недоступна или вернула невалидный ответ: Error code: 503 upstream unavailable"),
                fail_at="D2",
            )
            return
        # план циклов: чисто с первого раза 42%; доля «чисто за ≤ 2 цикла» задаётся версией промптов
        if r.random() < 0.42:
            plan = [True]
        elif r.random() < (q["clean2"] - 0.42) / 0.58:
            plan = [False, True]
        else:
            plan = [False, False, r.random() < 0.5]
        cur = t
        for cycle, clean in enumerate(plan, 1):
            final = cycle == len(plan)
            skills = (
                ["D1"]
                + (["C3"] if cycle == 1 else [])
                + ["D2", "D3", "D4", "D5", "D6"]
                + (["E3", "E2"] if cycle > 1 else [])
                + ["D7", "D9"]
            )
            if clean:
                skills.append("D10")
            if cycle == 1:
                blockers = 0 if clean else r.choice([1, 1, 2, 2, 3, 4])
                nits, later = r.choice([0, 1, 1, 2, 3]), r.choice([0, 0, 0, 1, 1, 2])
            else:
                blockers = 0 if clean else r.choice([1, 1, 2])
                nits, later = 0, 0
            if final and not clean:
                outcome, status, human = "review_cycles_exceeded", "handoff", True
            else:
                outcome, status, human = ("clean" if clean else "blockers_found"), "success", False
            end = self.run(cur, "review" if cycle == 1 else "review_recheck", rid, skills, outcome, status=status, human=human)
            published = blockers + nits + later
            self.event(end, rid, "review_published", {"cycle": cycle, "blocker": blockers, "nit": nits, "later": later})
            for _ in range(published):
                if r.random() < q["fp"]:
                    self.event(
                        end + timedelta(minutes=r.uniform(2, 30)),
                        rid,
                        "false_positive",
                        {"label": r.choice(["blocker", "nit", "nit", "later"])},
                    )
            for _ in range(later):
                if r.random() < 0.6:
                    e = self.run(end + timedelta(minutes=r.uniform(1, 20)), "review_later", rid, ["D8"], "later_created")
                    self.event(e, rid, "later_created")
            if clean:
                self.event(end, rid, "ready_for_human", {"cycles": cycle})
                return
            if final:
                return
            cur = work_time(end + timedelta(minutes=r.lognormvariate(3.8, 0.8)), r)


def generate(weeks: int = 6, seed: int = 7, out_dir: Path | None = None) -> Path:
    g = Gen(seed)
    out_dir = out_dir or ROOT / "data" / "snapshot"
    out_dir.mkdir(parents=True, exist_ok=True)
    end = START + timedelta(weeks=weeks, days=4)
    n_task = n_rev = 0
    day = START
    while day < end:
        if day.weekday() < 5:
            week = (day - START).days // 7
            ramp = min(1.0, 0.55 + 0.12 * week)  # внедрение: поток растёт, пока команда переходит на агента
            for _ in range(g.r.choices([1, 2, 3, 4, 5], [2, 4, 4, 3, 1])[0] if g.r.random() < ramp else 1):
                n_task += 1
                t = day + timedelta(hours=g.r.uniform(6.0, 15.5))  # 9:00–18:30 МСК
                g.intake(t, f"TS-{n_task:04d}")
            for _ in range(g.r.choices([1, 2, 3, 4], [2, 4, 4, 2])[0]):
                n_rev += 1
                t = day + timedelta(hours=g.r.uniform(6.0, 15.5))
                g.review(t, f"RS-{n_rev:04d}")
            if OUTAGE[0].date() == day.date():  # в день сбоя обращений больше: повторные попытки пользователей
                for _ in range(5):
                    n_task += 1
                    g.intake(OUTAGE[0] + timedelta(minutes=g.r.uniform(0, 170)), f"TS-{n_task:04d}")
                for _ in range(3):
                    n_rev += 1
                    g.review(OUTAGE[0] + timedelta(minutes=g.r.uniform(0, 170)), f"RS-{n_rev:04d}")
        day += timedelta(days=1)
    for name, rows in (("runs", g.o.runs), ("steps", g.o.steps), ("events", g.o.events)):
        _write(out_dir / f"synthetic_{name}.csv", rows)
    print(
        f"Синтетика: {n_task} заявок, {n_rev} PR, {len(g.o.runs)} запусков, {len(g.o.steps)} шагов, {len(g.o.events)} событий → {out_dir}"
    )
    return out_dir


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
