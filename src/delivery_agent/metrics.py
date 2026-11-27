"""Метрики процесса и агента. Один модуль расчёта для дашборда и командной строки — значения воспроизводимы
по CSV-снимку журнала (data/snapshot). Определения, цели и правила — в docs/metrics.md.

Зависит только от pandas: импортируется дашбордом на Streamlit Cloud без остального агента.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

SNAPSHOT = Path(__file__).resolve().parents[2] / "data" / "snapshot"
USD_RUB = 95.0
ABORT_AFTER = pd.Timedelta(hours=1)  # запуск в статусе running дольше часа считается прерванным (ошибка «aborted»)
EVAL_SCENARIOS = ("eval_intake", "eval_review")
INTAKE_SCENARIOS = ("intake", "intake_answer", "lead_decision")
REVIEW_SCENARIOS = ("review", "review_recheck", "review_later")


@dataclass(frozen=True)
class MetricDef:
    key: str
    title: str
    unit: str
    target: float
    direction: str  # "down" — чем меньше, тем лучше; "up" — наоборот
    baseline: float | None  # AS-IS из ДЗ 1 (оценка эксперта), если есть
    group: str
    fmt: str = "{:.0f}"


METRICS = [
    MetricDef("lead_time_h", "Время квалификации, медиана", "ч", 24, "down", 48, "Результативность", "{:.1f}"),
    MetricDef("dor_ready", "Карточки, готовые к работе", "%", 95, "up", 60, "Результативность"),
    MetricDef("rounds", "Раундов уточнения на карточку", "шт.", 1.5, "down", None, "Эффективность", "{:.2f}"),
    MetricDef("lead_no_edit", "Пакеты, принятые лидом без правок", "%", 70, "up", None, "Качество"),
    MetricDef("precision", "Полезные замечания предревью", "%", 70, "up", 35, "Качество"),
    MetricDef("clean2", "PR без blocker за ≤ 2 цикла", "%", 80, "up", None, "Результативность"),
    MetricDef("success", "Успешные запуски агента (SLO)", "%", 95, "up", None, "Надёжность", "{:.1f}"),
    MetricDef("handoff", "Передачи человеку", "%", 15, "down", None, "Надёжность", "{:.1f}"),
    MetricDef("latency_p90", "Время ответа агента, p90", "с", 30, "down", None, "Эффективность", "{:.1f}"),
    MetricDef("cost_intake", "Стоимость карточки", "₽", 3, "down", None, "Эффективность", "{:.2f}"),
    MetricDef("cost_review", "Стоимость предревью PR", "₽", 25, "down", None, "Эффективность", "{:.1f}"),
]
BY_KEY = {m.key: m for m in METRICS}


# --------------------------------------------------------------------- данные


def load(snapshot: Path = SNAPSHOT, include_synthetic: bool = True) -> dict[str, pd.DataFrame]:
    frames = {}
    for name in ("runs", "steps", "events"):
        parts = []
        real = snapshot / f"{name}.csv"
        if real.exists():
            parts.append(pd.read_csv(real))
        syn = snapshot / f"synthetic_{name}.csv"
        if include_synthetic and syn.exists():
            parts.append(pd.read_csv(syn))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for col in ("started_at", "finished_at", "ts"):
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
        frames[name] = df
    runs = frames["runs"]
    if not runs.empty:
        # Пропуски: незавершённый запуск дольше часа — прерван (процесс упал между шагами), считаем ошибкой
        now = pd.Timestamp.now(tz="UTC")
        for col in ("error_type", "error_stage", "error_message", "outcome", "entity_id"):
            runs[col] = runs[col].astype("object")
        stale = (runs["status"] == "running") & (now - runs["started_at"] > ABORT_AFTER)
        runs.loc[stale, ["status", "error_type", "error_stage"]] = ["error", "Aborted", "unknown"]
        runs["cost_rub"] = runs["cost_usd"].fillna(0) * USD_RUB
        # Технический сбой: ошибка или передача человеку из-за ошибки (например, LLM недоступна).
        # Плановые передачи (инцидент, исчерпаны раунды/циклы) сбоем не считаются.
        runs["failed"] = (runs["status"] == "error") | runs["error_type"].notna()
    ev = frames["events"]
    if not ev.empty:
        ev["payload"] = ev["payload"].fillna("{}").map(json.loads)
    return frames


def period(frames: dict[str, pd.DataFrame], start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    out = {}
    for name, df in frames.items():
        col = "ts" if name == "events" else "started_at"
        out[name] = df[(df[col] >= start) & (df[col] < end)] if not df.empty else df
    return out


def ops_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Запуски эксплуатации: без прогонов оценочного набора."""
    return runs[~runs["scenario"].isin(EVAL_SCENARIOS)] if not runs.empty else runs


# --------------------------------------------------------------- метрики процесса


def task_table(events: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на заявку (Case ID): время получения, создания карточки, раунды, правки лида, вид пакета."""
    ev = events[events["entity_id"].str.startswith("T", na=False)]
    if ev.empty:
        return pd.DataFrame(columns=["entity_id", "received", "created", "rounds", "edits", "kind", "approved", "rejected", "lead_time_h"])
    g = ev.groupby("entity_id")
    first = lambda kind: ev[ev["kind"] == kind].groupby("entity_id")["ts"].min()  # noqa: E731
    count = lambda kind: ev[ev["kind"] == kind].groupby("entity_id").size()  # noqa: E731
    last_pkg = ev[ev["kind"] == "package_sent"].sort_values("ts").groupby("entity_id")["payload"].last().map(lambda p: p.get("kind"))
    t = pd.DataFrame({"received": first("task_received"), "created": first("issue_created")}, index=g.size().index)
    t["rounds"] = count("clarification_requested").reindex(t.index).fillna(0).astype(int)
    t["edits"] = count("lead_edited").reindex(t.index).fillna(0).astype(int)
    t["approved"] = t.index.isin(ev.loc[ev["kind"] == "lead_approved", "entity_id"])
    t["rejected"] = t.index.isin(ev.loc[ev["kind"] == "lead_rejected", "entity_id"])
    t["kind"] = last_pkg.reindex(t.index)
    t["lead_time_h"] = (t["created"] - t["received"]).dt.total_seconds() / 3600
    return t.reset_index(names="entity_id")


def review_table(events: pd.DataFrame) -> pd.DataFrame:
    ev = events[events["entity_id"].str.startswith("R", na=False)]
    if ev.empty:
        return pd.DataFrame(columns=["entity_id", "started", "cycles", "published", "false_pos", "ready", "exceeded"])
    pub = ev[ev["kind"] == "review_published"]
    published = pub.groupby("entity_id")["payload"].apply(
        lambda s: sum(p.get("blocker", 0) + p.get("nit", 0) + p.get("later", 0) for p in s)
    )
    cycles = pub.groupby("entity_id")["payload"].apply(lambda s: max((p.get("cycle", 1) for p in s), default=0))
    t = pd.DataFrame(
        {
            "started": ev[ev["kind"] == "review_started"].groupby("entity_id")["ts"].min(),
            "cycles": cycles,
            "published": published,
            "false_pos": ev[ev["kind"] == "false_positive"].groupby("entity_id").size(),
            "ready": ev[ev["kind"] == "ready_for_human"].groupby("entity_id")["ts"].min(),
        }
    )
    t["published"] = t["published"].fillna(0).astype(int)
    t["false_pos"] = t["false_pos"].fillna(0).astype(int)
    return t.reset_index(names="entity_id")


def compute(frames: dict[str, pd.DataFrame]) -> dict[str, float | None]:
    """Значения метрик за период (frames уже отфильтрованы по периоду)."""
    runs = ops_runs(frames["runs"])
    ev = frames["events"]
    tasks = task_table(ev) if not ev.empty else task_table(pd.DataFrame(columns=["entity_id", "kind", "ts", "payload"]))
    reviews = review_table(ev) if not ev.empty else review_table(pd.DataFrame(columns=["entity_id", "kind", "ts", "payload"]))
    created = tasks[tasks["created"].notna()]
    decided = tasks[tasks["approved"] | tasks["rejected"]]
    exceeded = set(runs.loc[runs["outcome"] == "review_cycles_exceeded", "entity_id"])
    done = reviews[reviews["ready"].notna() | reviews["entity_id"].isin(exceeded)]  # PR с завершённым предревью
    llm_runs = runs[runs["llm_calls"] > 0]
    n_cards = len(created)
    return {
        "lead_time_h": _q(created["lead_time_h"], 0.5),
        "lead_time_p90_h": _q(created["lead_time_h"], 0.9),
        # hotfix по регламенту создаётся без проверки DoR — в знаменатель не входит
        "dor_ready": _pct((created["kind"] == "normal").sum(), int((created["kind"] != "hotfix").sum())),
        "rounds": created["rounds"].mean() if n_cards else None,
        "lead_no_edit": _pct(((decided["edits"] == 0) & decided["approved"]).sum(), len(decided)),
        "precision": _pct(reviews["published"].sum() - reviews["false_pos"].sum(), reviews["published"].sum()),
        "clean2": _pct((done["ready"].notna() & (done["cycles"] <= 2)).sum(), len(done)),
        "success": _pct((~runs["failed"]).sum(), len(runs)),
        "handoff": _pct(runs["human_required"].sum(), len(runs)),
        "latency_p90": _q(llm_runs["duration_s"], 0.9),
        "latency_p50": _q(llm_runs["duration_s"], 0.5),
        "cost_intake": _ratio(runs.loc[runs["scenario"].isin(INTAKE_SCENARIOS), "cost_rub"].sum(), n_cards),
        "cost_review": _ratio(runs.loc[runs["scenario"].isin(REVIEW_SCENARIOS), "cost_rub"].sum(), len(done)),
        "n_runs": len(runs),
        "n_cards": n_cards,
        "n_tasks": len(tasks),
        "n_reviews": len(reviews),
        "n_errors": int(runs["failed"].sum()),
    }


def status_of(key: str, value: float | None) -> str:
    """ok / warn / bad относительно цели; warn — в пределах 10% от цели в худшую сторону."""
    if value is None or pd.isna(value):
        return "na"
    m = BY_KEY[key]
    if m.direction == "down":
        return "ok" if value <= m.target else "warn" if value <= m.target * 1.1 else "bad"
    return "ok" if value >= m.target else "warn" if value >= m.target * 0.9 else "bad"


def weekly(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Метрики по неделям (понедельник — начало недели) для графиков динамики."""
    runs = frames["runs"]
    if runs.empty:
        return pd.DataFrame()
    starts = pd.date_range(
        runs["started_at"].min().normalize() - pd.Timedelta(days=runs["started_at"].min().weekday()), runs["started_at"].max(), freq="7D"
    )
    rows = []
    for s in starts:
        e = s + pd.Timedelta(days=7)
        rows.append({"week": s} | compute(period(frames, s, e)))
    return pd.DataFrame(rows)


def daily_success(runs: pd.DataFrame) -> pd.DataFrame:
    r = ops_runs(runs)
    if r.empty:
        return pd.DataFrame(columns=["day", "runs", "errors", "success"])
    d = (
        r.assign(day=r["started_at"].dt.tz_convert("Europe/Moscow").dt.date)
        .groupby("day")
        .agg(runs=("run_id", "size"), errors=("failed", "sum"), handoffs=("human_required", "sum"))
    )
    d["success"] = 100 * (1 - d["errors"] / d["runs"])
    return d.reset_index()


def failures(runs: pd.DataFrame) -> pd.DataFrame:
    r = ops_runs(runs)
    f = r[r["failed"] | (r["human_required"] == 1)].copy()
    f["kind"] = f["failed"].map({True: "сбой", False: "плановая передача человеку"})
    return f.sort_values("started_at", ascending=False)


def repeated_errors(runs: pd.DataFrame, min_count: int = 2) -> pd.DataFrame:
    """Повторяющиеся ошибки: одинаковые этап + тип ошибки, встретившиеся несколько раз за период."""
    f = ops_runs(runs)
    f = f[f["error_type"].notna()]
    if f.empty:
        return pd.DataFrame(columns=["error_stage", "error_type", "count", "first", "last", "example"])
    g = f.groupby(["error_stage", "error_type"]).agg(
        count=("run_id", "size"), first=("started_at", "min"), last=("started_at", "max"), example=("error_message", "last")
    )
    return g[g["count"] >= min_count].sort_values("count", ascending=False).reset_index()


# ---------------------------------------------------------------- экспорт


def export_snapshot(out: str | Path = SNAPSHOT, db_path: str | Path | None = None) -> None:
    """Выгрузка реального журнала из SQLite в CSV. Свободный текст заявок и замечаний не выгружается."""
    from .config import get_settings

    db = sqlite3.connect(db_path or get_settings().db_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    queries = {
        "runs": "SELECT run_id, trace_id, scenario, entity_id, started_at, finished_at, duration_s, status, outcome, human_required, "
        "llm_calls, tokens_in, tokens_out, cost_usd, error_stage, error_type, error_message, prompt_version, is_synthetic FROM runs",
        "steps": "SELECT run_id, skill_id, skill_name, started_at, duration_s, status, model, attempts, tokens_in, tokens_out, cost_usd, "
        "error, NULL AS detail, is_synthetic FROM steps",
        "events": "SELECT ts, entity_id, kind, payload, is_synthetic FROM events",
    }
    for name, sql in queries.items():
        df = pd.read_sql_query(sql, db)
        if name == "events":  # из событий убираем текстовые поля (сводки правок, ошибки) — только метрические данные
            df["payload"] = df["payload"].map(
                lambda p: json.dumps(
                    {
                        k: v
                        for k, v in json.loads(p or "{}").items()
                        if not isinstance(v, str) or k in ("kind", "route", "label", "category")
                    },
                    ensure_ascii=False,
                )
            )
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} строк → {out / f'{name}.csv'}")


def print_report(snapshot: Path = SNAPSHOT, include_synthetic: bool = True) -> None:
    frames = load(snapshot, include_synthetic)
    vals = compute(frames)
    print(f"Запусков: {vals['n_runs']}, заявок: {vals['n_tasks']}, карточек: {vals['n_cards']}, PR: {vals['n_reviews']}")
    for m in METRICS:
        v = vals[m.key]
        shown = "—" if v is None or pd.isna(v) else m.fmt.format(v)
        print(f"{m.title:<40} {shown:>8} {m.unit:<3} цель {'≤' if m.direction == 'down' else '≥'} {m.target:g}  [{status_of(m.key, v)}]")


def _q(s: pd.Series, q: float) -> float | None:
    s = s.dropna()
    return float(s.quantile(q)) if len(s) else None


def _pct(num, den) -> float | None:
    return float(100 * num / den) if den else None


def _ratio(num, den) -> float | None:
    return float(num / den) if den else None
