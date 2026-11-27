"""SQLite: состояние диалогов и задач (контрольные точки), журнал запусков и шагов, обратная связь.

Одна база на агента. Журнал (runs/steps) — источник данных для метрик ДЗ 3 и дашборда.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY,
    chat_id     INTEGER NOT NULL,
    name        TEXT,
    role        TEXT NOT NULL DEFAULT 'customer',
    updated_at  TEXT NOT NULL
);

-- Квалификация задачи: одна строка = одна заявка заказчика (Case ID процесса).
CREATE TABLE IF NOT EXISTS tasks (
    task_id         TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    customer_id     INTEGER NOT NULL,
    customer_chat   INTEGER NOT NULL,
    state           TEXT NOT NULL,
    raw_request     TEXT NOT NULL,
    card            TEXT NOT NULL,          -- JSON: нормализованная карточка
    analysis        TEXT,                   -- JSON: DoR, тип, оценка, маршрут
    package         TEXT,                   -- JSON: пакет квалификации для лида
    rounds          INTEGER NOT NULL DEFAULT 0,
    lead_edits      INTEGER NOT NULL DEFAULT 0,
    issue_urls      TEXT,                   -- JSON-список созданных issues
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    lead_asked_at   TEXT,
    lead_decided_at TEXT,
    closed_at       TEXT
);

-- Предревью MR: одна строка = один PR.
CREATE TABLE IF NOT EXISTS reviews (
    review_id     TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL,
    pr_url        TEXT NOT NULL,
    repo          TEXT NOT NULL,
    pr_number     INTEGER NOT NULL,
    head_sha      TEXT,
    dev_chat      INTEGER NOT NULL,
    state         TEXT NOT NULL,
    cycle         INTEGER NOT NULL DEFAULT 1,
    findings      TEXT,                     -- JSON: последние размеченные замечания
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    closed_at     TEXT
);

-- Журнал запусков: один пользовательский запрос/событие = одна строка.
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    trace_id       TEXT NOT NULL,
    scenario       TEXT NOT NULL,           -- intake | intake_answer | lead_decision | review | review_recheck | eval
    entity_id      TEXT,                    -- task_id / review_id
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    duration_s     REAL,
    status         TEXT NOT NULL,           -- running | success | error | handoff
    outcome        TEXT,                    -- что получилось: needs_info, sent_to_lead, issue_created, blockers_found, ...
    human_required INTEGER NOT NULL DEFAULT 0,
    llm_calls      INTEGER NOT NULL DEFAULT 0,
    tokens_in      INTEGER NOT NULL DEFAULT 0,
    tokens_out     INTEGER NOT NULL DEFAULT 0,
    cost_usd       REAL NOT NULL DEFAULT 0,
    error_stage    TEXT,
    error_type     TEXT,
    error_message  TEXT,
    prompt_version TEXT,
    is_synthetic   INTEGER NOT NULL DEFAULT 0
);

-- Шаги (навыки графа): трассировка внутри запуска.
CREATE TABLE IF NOT EXISTS steps (
    step_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    skill_id     TEXT NOT NULL,             -- ID навыка из графа: A3, D2, ...
    skill_name   TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    duration_s   REAL,
    status       TEXT NOT NULL,             -- success | error | fallback | skipped
    model        TEXT,
    attempts     INTEGER NOT NULL DEFAULT 1,
    tokens_in    INTEGER NOT NULL DEFAULT 0,
    tokens_out   INTEGER NOT NULL DEFAULT 0,
    cost_usd     REAL NOT NULL DEFAULT 0,
    error        TEXT,
    detail       TEXT,
    is_synthetic INTEGER NOT NULL DEFAULT 0
);

-- Бизнес-события процесса (для метрик процесса, не агента).
CREATE TABLE IF NOT EXISTS events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    kind         TEXT NOT NULL,
    payload      TEXT,
    is_synthetic INTEGER NOT NULL DEFAULT 0
);

-- Идемпотентность: повторное событие Telegram/кнопки не выполняет действие второй раз.
CREATE TABLE IF NOT EXISTS processed (
    key        TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

-- Ожидаемый свободный ответ в чате: правки лида к пакету, обоснование автора по blocker.
CREATE TABLE IF NOT EXISTS pending (
    chat_id    INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL,
    entity_id  TEXT NOT NULL,
    extra      TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);
CREATE INDEX IF NOT EXISTS idx_events_entity ON events(entity_id);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Storage:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    # --- базовые операции -------------------------------------------------
    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, params)

    def one(self, sql: str, params: tuple | dict = ()) -> dict | None:
        row = self.execute(sql, params).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        return [dict(r) for r in self.execute(sql, params).fetchall()]

    def insert(self, table: str, data: dict[str, Any]) -> None:
        cols = ", ".join(data)
        marks = ", ".join(f":{k}" for k in data)
        self.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", _encode(data))

    def update(self, table: str, key: str, key_value: Any, data: dict[str, Any]) -> None:
        sets = ", ".join(f"{k} = :{k}" for k in data)
        params = _encode(data) | {"__key": key_value}
        self.execute(f"UPDATE {table} SET {sets} WHERE {key} = :__key", params)

    # --- идемпотентность --------------------------------------------------
    def claim(self, key: str) -> bool:
        """True, если событие с этим ключом ещё не обрабатывалось (и помечает его)."""
        try:
            self.execute("INSERT INTO processed (key, created_at) VALUES (?, ?)", (key, now_iso()))
            return True
        except sqlite3.IntegrityError:
            return False

    # --- пользователи -----------------------------------------------------
    def upsert_user(self, user_id: int, chat_id: int, name: str | None) -> dict:
        row = self.one("SELECT * FROM users WHERE user_id = ?", (user_id,))
        if row:
            self.update("users", "user_id", user_id, {"chat_id": chat_id, "name": name, "updated_at": now_iso()})
            row.update(chat_id=chat_id, name=name)
            return row
        data = {"user_id": user_id, "chat_id": chat_id, "name": name, "role": "customer", "updated_at": now_iso()}
        self.insert("users", data)
        return data

    def set_role(self, user_id: int, role: str) -> None:
        self.update("users", "user_id", user_id, {"role": role, "updated_at": now_iso()})

    def chat_for_role(self, role: str) -> int | None:
        row = self.one("SELECT chat_id FROM users WHERE role = ? ORDER BY updated_at DESC LIMIT 1", (role,))
        return row["chat_id"] if row else None

    # --- ожидание свободного ответа -----------------------------------------
    def set_pending(self, chat_id: int, kind: str, entity_id: str, extra: str | None = None) -> None:
        self.execute(
            "INSERT OR REPLACE INTO pending (chat_id, kind, entity_id, extra, created_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, kind, entity_id, extra, now_iso()),
        )

    def pop_pending(self, chat_id: int) -> dict | None:
        row = self.one("SELECT * FROM pending WHERE chat_id = ?", (chat_id,))
        if row:
            self.execute("DELETE FROM pending WHERE chat_id = ?", (chat_id,))
        return row

    # --- события процесса -------------------------------------------------
    def event(self, entity_id: str, kind: str, payload: dict | None = None) -> None:
        self.insert(
            "events",
            {"ts": now_iso(), "entity_id": entity_id, "kind": kind, "payload": payload or {}},
        )

    # --- задачи -----------------------------------------------------------
    def get_task(self, task_id: str) -> dict | None:
        return _decode(self.one("SELECT * FROM tasks WHERE task_id = ?", (task_id,)))

    def open_task_for(self, customer_id: int) -> dict | None:
        """Незавершённая заявка заказчика, ожидающая его ответа (восстановление после прерывания)."""
        row = self.one(
            "SELECT * FROM tasks WHERE customer_id = ? AND state = 'awaiting_customer' ORDER BY updated_at DESC LIMIT 1",
            (customer_id,),
        )
        return _decode(row)

    def get_review(self, review_id: str) -> dict | None:
        return _decode(self.one("SELECT * FROM reviews WHERE review_id = ?", (review_id,)))


JSON_FIELDS = {"card", "analysis", "package", "issue_urls", "findings", "payload"}


def _encode(data: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in data.items():
        if k in JSON_FIELDS and v is not None and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        elif isinstance(v, bool):
            v = int(v)
        out[k] = v
    return out


def _decode(row: dict | None) -> dict | None:
    if row is None:
        return None
    for k in JSON_FIELDS & row.keys():
        if isinstance(row[k], str):
            row[k] = json.loads(row[k])
    return row
