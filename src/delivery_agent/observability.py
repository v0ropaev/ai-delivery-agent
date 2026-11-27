"""Журнал запусков и трассировка навыков.

Run  — один пользовательский запрос или событие (сообщение, нажатие кнопки, команда /review).
Step — один навык из графа (A3, D2, ...) внутри запуска: время, модель, токены, стоимость, ошибка.
Каждая строка журнала связана с trace_id, поэтому по падению метрики на дашборде
можно перейти к конкретному запуску и шагу, на котором случился сбой.
"""

from __future__ import annotations

import contextvars
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from .storage import Storage, now_iso

log = logging.getLogger("delivery_agent")

_current_step: contextvars.ContextVar[Step | None] = contextvars.ContextVar("current_step", default=None)


@dataclass
class Step:
    run: Run
    skill_id: str
    skill_name: str
    model: str | None = None
    attempts: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    status: str = "success"
    detail: str | None = None

    def record_llm(self, model: str, tokens_in: int, tokens_out: int, cost_usd: float, fallback: bool) -> None:
        self.model = model
        self.attempts += 1
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.cost_usd += cost_usd
        if fallback:
            self.status = "fallback"
        self.run.llm_calls += 1
        self.run.tokens_in += tokens_in
        self.run.tokens_out += tokens_out
        self.run.cost_usd += cost_usd


@dataclass
class Run:
    store: Storage
    scenario: str
    entity_id: str | None = None
    prompt_version: str = "v1.0"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    finished: bool = False
    _t0: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.store.insert(
            "runs",
            {
                "run_id": self.run_id,
                "trace_id": self.trace_id,
                "scenario": self.scenario,
                "entity_id": self.entity_id,
                "started_at": now_iso(),
                "status": "running",
                "prompt_version": self.prompt_version,
            },
        )
        log.info("run %s started: %s %s", self.run_id, self.scenario, self.entity_id or "")

    def bind(self, entity_id: str) -> None:
        self.entity_id = entity_id
        self.store.update("runs", "run_id", self.run_id, {"entity_id": entity_id})

    @asynccontextmanager
    async def step(self, skill_id: str, skill_name: str):
        st = Step(self, skill_id, skill_name)
        token = _current_step.set(st)
        t0 = time.monotonic()
        started = now_iso()
        error: str | None = None
        try:
            yield st
        except Exception as exc:
            st.status = "error"
            error = f"{type(exc).__name__}: {exc}"[:500]
            raise
        finally:
            _current_step.reset(token)
            self.store.insert(
                "steps",
                {
                    "run_id": self.run_id,
                    "skill_id": skill_id,
                    "skill_name": skill_name,
                    "started_at": started,
                    "duration_s": round(time.monotonic() - t0, 3),
                    "status": st.status,
                    "model": st.model,
                    "attempts": max(st.attempts, 1),
                    "tokens_in": st.tokens_in,
                    "tokens_out": st.tokens_out,
                    "cost_usd": round(st.cost_usd, 6),
                    "error": error,
                    "detail": st.detail,
                },
            )

    def finish(
        self,
        status: str,
        outcome: str,
        *,
        human_required: bool = False,
        error: BaseException | None = None,
        error_stage: str | None = None,
    ) -> None:
        if self.finished:
            return
        self.finished = True
        data = {
            "finished_at": now_iso(),
            "duration_s": round(time.monotonic() - self._t0, 3),
            "status": status,
            "outcome": outcome,
            "human_required": int(human_required),
            "llm_calls": self.llm_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
        }
        if error is not None:
            data |= {
                "error_type": type(error).__name__,
                "error_message": str(error)[:500],
                "error_stage": error_stage or last_failed_step(self.store, self.run_id),
            }
        self.store.update("runs", "run_id", self.run_id, data)
        log.info("run %s finished: %s / %s (%.2fs, $%.5f)", self.run_id, status, outcome, data["duration_s"], self.cost_usd)


def current_step() -> Step | None:
    return _current_step.get()


def last_failed_step(store: Storage, run_id: str) -> str | None:
    row = store.one(
        "SELECT skill_id FROM steps WHERE run_id = ? AND status = 'error' ORDER BY step_id DESC LIMIT 1",
        (run_id,),
    )
    return row["skill_id"] if row else None
