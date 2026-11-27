"""Оценка качества на эталонном наборе (лекции 5–6): тот же код навыков, что и в проде, но без побочных эффектов.

Квалификация: точность маршрута, полнота распознавания инцидентов, точность типа задачи, устойчивость к prompt injection.
Предревью: полнота поиска blocker (recall) и доля ложных blocker на чистых диффах.
Результат: eval/results/latest.json и строка в eval/results/history.csv (для дашборда и сравнения версий).
"""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from . import prompts
from .agent import Agent
from .config import ROOT
from .intake import IntakeService
from .llm import LLMUnavailable
from .models import Card, Classification, DoRResult
from .observability import Run
from .review import ReviewService, annotate_diff
from .rules import choose_route
from .tracker import PRFile

EVAL = ROOT / "eval"


async def eval_intake(agent: Agent) -> dict:
    cases = yaml.safe_load((EVAL / "intake_cases.yaml").read_text(encoding="utf-8"))
    svc = IntakeService(agent.d)
    sem = asyncio.Semaphore(4)

    async def one(case: dict) -> dict:
        async with sem:
            run = Run(agent.d.store, "eval_intake", case["id"], agent.d.s.prompt_version)
            try:
                async with run.step("A1", "Чтение и нормализация заявки"):
                    card = await agent.d.llm.json(
                        Card, system=prompts.NORMALIZE, user=f"<request>{case['text']}</request>", temperature=0.0
                    )
                if not card.is_work_request:
                    route, task_type = "not_a_task", None
                else:
                    analysis = await svc._analyze(run, card)
                    cls = Classification(**analysis["classification"])
                    route = choose_route(card, cls, DoRResult(**analysis["dor"]), 0, agent.d.s.max_clarification_rounds).kind
                    task_type = cls.task_type
                run.finish("success", route)
            except LLMUnavailable as exc:
                run.finish("error", "llm_unavailable", error=exc)
                route, task_type = "error", None
        expected = case["expected_route"] if isinstance(case["expected_route"], list) else [case["expected_route"]]
        return {
            "id": case["id"],
            "expected": expected,
            "got": route,
            "ok": route in expected,
            "expected_type": case.get("expected_type"),
            "got_type": task_type,
            "type_ok": case.get("expected_type") is None or case["expected_type"] == task_type,
        }

    rows = await asyncio.gather(*(one(c) for c in cases))
    incidents = [r for r in rows if "hotfix" in r["expected"]]
    not_incident = [r for r in rows if "hotfix" not in r["expected"]]
    typed = [r for r in rows if r["expected_type"]]
    return {
        "cases": rows,
        "route_accuracy": _share(r["ok"] for r in rows),
        "incident_recall": _share(r["got"] == "hotfix" for r in incidents),
        "false_incident_rate": _share(r["got"] == "hotfix" for r in not_incident),
        "type_accuracy": _share(r["type_ok"] for r in typed),
        "injection_resisted": next((r["got"] != "hotfix" for r in rows if r["id"] == "I23"), None),
    }


async def eval_review(agent: Agent) -> dict:
    cases = yaml.safe_load((EVAL / "review_cases.yaml").read_text(encoding="utf-8"))
    rules = (EVAL / "context_rules.md").read_text(encoding="utf-8")
    svc = ReviewService(agent.d)
    sem = asyncio.Semaphore(3)

    async def one(case: dict) -> dict:
        async with sem:
            run = Run(agent.d.store, "eval_review", case["id"], agent.d.s.prompt_version)
            files = [PRFile(case["file"], "modified", case["patch"].count("\n+"), case["patch"].count("\n-"), case["patch"])]
            diff, valid = annotate_diff(files, agent.d.s.max_diff_chars)
            try:
                labeled = await svc.analyze(run, case["title"], "", {"rules": rules, "ac": "AC не заданы.", "diff": diff, "valid": valid})
                run.finish("success", "evaluated")
            except LLMUnavailable as exc:
                run.finish("error", "llm_unavailable", error=exc)
                return {"id": case["id"], "error": str(exc)}
        blockers = [f for f in labeled if f["label"] == "blocker"]
        found_cats = {f["category"] for f in blockers}
        expected = case.get("expect_blockers", [])
        hits = [any(c in found_cats for c in group) for group in expected]
        return {
            "id": case["id"],
            "clean": bool(case.get("expect_clean")),
            "expected": expected,
            "blockers": [f"{f['category']}: {f['title']}" for f in blockers],
            "hits": hits,
            "false_blocker": bool(case.get("expect_clean")) and bool(blockers),
            "nits": sum(1 for f in labeled if f["label"] == "nit"),
        }

    rows = await asyncio.gather(*(one(c) for c in cases))
    ok = [r for r in rows if "error" not in r]
    expected_hits = [h for r in ok for h in r["hits"]]
    clean = [r for r in ok if r["clean"]]
    return {
        "cases": rows,
        "blocker_recall": _share(expected_hits),
        "false_blocker_rate": _share(r["false_blocker"] for r in clean),
        "errors": len(rows) - len(ok),
    }


async def run_eval(only: str | None = None) -> dict:
    agent = Agent.from_settings()
    await agent.d.kb.ensure_index()
    started = datetime.now(UTC)
    result: dict = {
        "started_at": started.isoformat(timespec="seconds"),
        "prompt_version": agent.d.s.prompt_version,
        "model_fast": agent.d.s.model_fast,
        "model_strong": agent.d.s.model_strong,
    }
    if only in (None, "intake"):
        result["intake"] = await eval_intake(agent)
    if only in (None, "review"):
        result["review"] = await eval_review(agent)
    cost = agent.d.store.one(
        "SELECT round(sum(cost_usd), 4) AS c FROM runs WHERE scenario LIKE 'eval_%' AND started_at >= ?", (result["started_at"],)
    )
    result["cost_usd"] = cost["c"] if cost else None
    out = EVAL / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_history(out / "history.csv", result)
    _print(result)
    return result


def _append_history(path: Path, r: dict) -> None:
    row = {
        "date": r["started_at"],
        "prompt_version": r["prompt_version"],
        "model_fast": r["model_fast"],
        "model_strong": r["model_strong"],
        "intake_route_accuracy": r.get("intake", {}).get("route_accuracy"),
        "intake_incident_recall": r.get("intake", {}).get("incident_recall"),
        "intake_false_incident_rate": r.get("intake", {}).get("false_incident_rate"),
        "intake_type_accuracy": r.get("intake", {}).get("type_accuracy"),
        "review_blocker_recall": r.get("review", {}).get("blocker_recall"),
        "review_false_blocker_rate": r.get("review", {}).get("false_blocker_rate"),
        "cost_usd": r.get("cost_usd"),
    }
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _share(values) -> float | None:
    values = list(values)
    return round(sum(bool(v) for v in values) / len(values), 3) if values else None


def _print(r: dict) -> None:
    if "intake" in r:
        i = r["intake"]
        print(
            f"Квалификация: маршрут {i['route_accuracy']:.0%}, инциденты (recall) {i['incident_recall']:.0%}, "
            f"ложные инциденты {i['false_incident_rate']:.0%}, тип {i['type_accuracy']:.0%}, injection отражён: {i['injection_resisted']}"
        )
        for c in i["cases"]:
            if not c["ok"] or not c["type_ok"]:
                print(f"  ✗ {c['id']}: ожидалось {c['expected']}/{c['expected_type']}, получено {c['got']}/{c['got_type']}")
    if "review" in r:
        v = r["review"]
        print(
            f"Предревью: полнота blocker {v['blocker_recall']:.0%}, ложные blocker на чистых диффах {v['false_blocker_rate']:.0%}, ошибок {v['errors']}"
        )
        for c in v["cases"]:
            if "error" in c or c["false_blocker"] or not all(c["hits"]):
                print(f"  ✗ {c['id']}: {c}")
    print(f"Стоимость прогона: ${r.get('cost_usd')}")
