"""Расчёт метрик: воспроизводимость на синтетическом снимке и правила классификации сбоев."""

import pandas as pd

from delivery_agent import metrics as M
from delivery_agent.synthetic import generate


def test_synthetic_snapshot_metrics_are_reproducible(tmp_path):
    generate(weeks=2, seed=3, out_dir=tmp_path)
    a = M.compute(M.load(tmp_path))
    generate(weeks=2, seed=3, out_dir=tmp_path)
    b = M.compute(M.load(tmp_path))
    assert a == b  # тот же seed — те же значения
    assert a["n_runs"] > 50 and 0 <= a["success"] <= 100 and a["cost_review"] > a["cost_intake"]


def _ev(entity, kind, ts, payload=None):
    return {"ts": pd.Timestamp(ts, tz="UTC"), "entity_id": entity, "kind": kind, "payload": payload or {}, "is_synthetic": 0}


def test_task_metrics_rules():
    ev = pd.DataFrame(
        [
            _ev("T-1", "task_received", "2026-11-02 09:00"),
            _ev("T-1", "clarification_requested", "2026-11-02 09:01"),
            _ev("T-1", "package_sent", "2026-11-02 12:00", {"kind": "normal"}),
            _ev("T-1", "lead_approved", "2026-11-02 13:00"),
            _ev("T-1", "issue_created", "2026-11-02 13:00"),
            _ev("T-2", "task_received", "2026-11-02 10:00"),
            _ev("T-2", "package_sent", "2026-11-02 10:05", {"kind": "hotfix"}),
            _ev("T-2", "lead_approved", "2026-11-02 10:10"),
            _ev("T-2", "issue_created", "2026-11-02 10:10"),
            _ev("T-3", "task_received", "2026-11-02 11:00"),  # не завершена — не входит в медиану
        ]
    )
    runs = pd.DataFrame(
        [
            {
                "run_id": "a",
                "scenario": "intake",
                "entity_id": "T-1",
                "status": "success",
                "human_required": 0,
                "llm_calls": 6,
                "duration_s": 12.0,
                "cost_rub": 0.3,
                "error_type": None,
                "outcome": "sent_to_lead",
                "failed": False,
            },
            {
                "run_id": "b",
                "scenario": "intake",
                "entity_id": "T-3",
                "status": "handoff",
                "human_required": 1,
                "llm_calls": 1,
                "duration_s": 30.0,
                "cost_rub": 0.0,
                "error_type": "LLMUnavailable",
                "outcome": "llm_unavailable_handoff",
                "failed": True,
            },
            {
                "run_id": "c",
                "scenario": "eval_intake",
                "entity_id": "I01",
                "status": "error",
                "human_required": 0,
                "llm_calls": 1,
                "duration_s": 5.0,
                "cost_rub": 0.1,
                "error_type": "X",
                "outcome": "x",
                "failed": True,
            },
        ]
    )
    v = M.compute({"runs": runs, "events": ev, "steps": pd.DataFrame()})
    assert abs(v["lead_time_h"] - 2.083) < 0.01  # медиана из 4 ч и 10 мин; T-3 не завершена
    assert v["dor_ready"] == 100  # hotfix в знаменатель не входит
    assert v["rounds"] == 0.5
    assert v["success"] == 50  # сбой из-за ошибки считается сбоем; eval не входит
    assert v["handoff"] == 50
    assert M.status_of("success", 50) == "bad"
