"""Детерминированные правила процесса — то, что не нужно отдавать модели (лекция 3: «правило сумма > 10 000
не требует ИИ»). Модель понимает смысл и возвращает структуру, а маршрут, оценку объёма, выбор исполнителя
и метки замечаний считает код. Всё здесь покрыто модульными тестами.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from difflib import SequenceMatcher

from .models import Card, Classification, DoRResult, Finding, ScopeGuess

MANDATORY_DOR = ("goal", "acceptance_criteria", "scope_single", "inputs_examples")

# Перечень блокеров из стандарта ревью: только эти классы проблем могут блокировать merge.
BLOCKER_CATEGORIES = {
    "logic",
    "regression",
    "security",
    "data_leak",
    "irreversible",
    "missing_test_critical",
    "no_go_zone",
}


# --- A3/A6: готовность и маршрут -------------------------------------------


def dor_gaps(dor: DoRResult) -> list[str]:
    """Обязательные пункты DoR, которые не выполнены."""
    status = {i.key: i.status for i in dor.items}
    return [k for k in MANDATORY_DOR if status.get(k) != "ok"]


def majority_dor(results: list[DoRResult]) -> DoRResult:
    """Self-consistency: несколько независимых проверок DoR, по каждому пункту — статус большинства (при ничьей — строже).

    Снижает разброс решения «готово / уточнить» на границе: одна выборка модели иногда придирается к полной заявке.
    """
    if len(results) == 1:
        return results[0]
    severity = {"ok": 0, "unclear": 1, "missing": 2}
    items = []
    for key in ("goal", "acceptance_criteria", "scope_single", "inputs_examples", "access_data", "deadline"):
        votes = [i for r in results for i in r.items if i.key == key]
        if not votes:
            continue
        ok = sum(1 for v in votes if v.status == "ok")
        if ok * 2 > len(votes):
            chosen = next(v for v in votes if v.status == "ok")
        else:
            chosen = max((v for v in votes if v.status != "ok"), key=lambda v: severity[v.status])
        items.append(chosen)
    summary = max(results, key=lambda r: sum(1 for i in r.items if i.status == "ok")).summary
    return DoRResult(items=items, summary=summary)


def dor_passed(dor: DoRResult) -> bool:
    return not dor_gaps(dor)


@dataclass
class Route:
    kind: str  # not_a_task | hotfix | confirm_ac | clarify | escalate_incomplete | package
    reason: str


def choose_route(card: Card, cls: Classification, dor: DoRResult, rounds: int, max_rounds: int) -> Route:
    if not card.is_work_request:
        return Route("not_a_task", "сообщение не похоже на заявку на работу")
    if cls.is_incident or cls.task_type == "incident":
        return Route("hotfix", "инцидент на проде — срочная эскалация лиду без полной проверки DoR")
    gaps = dor_gaps(dor)
    if gaps == ["acceptance_criteria"] and rounds < max_rounds:
        return Route("confirm_ac", "факты есть, не хватает только сформулированных AC — нужна их проверка заказчиком")
    if gaps and rounds >= max_rounds:
        return Route("escalate_incomplete", f"после {rounds} раундов уточнений не закрыто: {', '.join(gaps)}")
    if gaps:
        return Route("clarify", f"не выполнены пункты DoR: {', '.join(gaps)}")
    return Route("package", "DoR пройден")


# --- A5: оценка объёма (Program-of-Thought: считает код, а не модель) ------------


@dataclass
class SizeEstimate:
    lines: int
    basis: list[str]  # id похожих задач, на которых основана оценка
    needs_decomposition: bool
    band: str  # S / M / L / XL

    def label(self) -> str:
        return f"~{self.lines} строк ({self.band})"


def estimate_size(scope: ScopeGuess, similar: list[dict], limit: int = 500) -> SizeEstimate:
    """Взвешенная медиана фактических диффов похожих задач + поправка на число модулей."""
    same_kind = [t for t in similar if t.get("change_kind") == scope.change_kind] or similar
    sizes = [t["actual_lines"] for t in same_kind[:5]]
    base = statistics.median(sizes) if sizes else DEFAULT_BY_KIND.get(scope.change_kind, 200)
    # Похожие задачи сами бывают многомодульными — надбавка только за модули сверх их типичного числа,
    # иначе многомодульность учитывается дважды (найдено на живой заявке T-439D: 550 строк вместо ~420).
    typical = statistics.median(len(t.get("modules", [None])) for t in same_kind[:5]) if sizes else 1
    extra_modules = max(len(scope.modules) - typical, 0)
    lines = int(round(base * (1 + 0.3 * extra_modules), -1))
    band = "S" if lines < 200 else "M" if lines <= 500 else "L" if lines <= 1000 else "XL"
    return SizeEstimate(lines, [t["id"] for t in same_kind[:5]], lines > limit, band)


DEFAULT_BY_KIND = {
    "small_fix": 60,
    "new_endpoint": 220,
    "new_feature": 420,
    "integration": 520,
    "migration": 180,
    "refactoring": 350,
}


# --- A12: рекомендация исполнителя -----------------------------------------


@dataclass
class Candidate:
    login: str
    name: str
    score: float
    reasons: list[str]


def rank_assignees(modules: list[str], developers: list[dict], load: dict[str, int], recent: dict[str, list[str]]) -> list[Candidate]:
    """Экспертиза в модуле (+2 за модуль), загрузка (−0,7 за открытую задачу), ротация знаний
    (−1, если разработчик делал 3 последние задачи этого модуля — чтобы знание не концентрировалось у одного)."""
    out = []
    for dev in developers:
        reasons = []
        overlap = [m for m in modules if m in dev["modules"]]
        score = 2.0 * len(overlap)
        if overlap:
            reasons.append(f"знает {', '.join(overlap)}")
        n_open = load.get(dev["login"], 0)
        score -= 0.7 * n_open
        reasons.append(f"открытых задач: {n_open}")
        for m in modules:
            if recent.get(m, [])[-3:] == [dev["login"]] * 3:
                score -= 1.0
                reasons.append(f"ротация: последние 3 задачи по {m} — у этого же исполнителя")
        out.append(Candidate(dev["login"], dev["name"], round(score, 2), reasons))
    return sorted(out, key=lambda c: -c.score)


# --- D6: разметка замечаний по стандарту ------------------------------------


def label_finding(f: Finding) -> str:
    """blocker / nit / later по стандарту команды.

    - было до PR или вне AC → later (карточка, merge не блокирует);
    - класс из перечня блокеров, внесено этим PR, есть обоснование «почему ломает» и уверенность не низкая → blocker;
    - всё остальное → nit (комментарий без метки читается как nit — дефолт неблокирующий).
    """
    if f.origin in ("pre_existing", "out_of_scope"):
        return "later"
    if f.category in BLOCKER_CATEGORIES and f.why.strip() and f.confidence != "low":
        return "blocker"
    return "nit"


SEVERITY = {"blocker": 3, "nit": 2, "later": 1}
CONFIDENCE = {"high": 3, "medium": 2, "low": 1}


def dedupe(findings: list[Finding], sim: list[list[float]] | None = None) -> list[Finding]:
    """Одна проблема приходит из нескольких параллельных проверок разными словами — сливаем дубли.

    С эмбеддингами (sim — косинусная близость «заголовок + почему»): тот же файл и близость ≥ 0,80,
    либо ≥ 0,68 при расстоянии до 3 строк. Пороги подобраны на живом PR: дубли 0,70–0,88, разные проблемы ≤ 0,62.
    Без эмбеддингов — эвристика по близости строк и похожести заголовков.
    Из группы дублей остаётся самое строгое замечание (blocker > nit > later), затем самое уверенное.
    """
    n = len(findings)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = findings[i], findings[j]
            if a.file != b.file:
                continue
            near = a.line is not None and b.line is not None and abs(a.line - b.line) <= 3
            if sim is not None:
                dup = sim[i][j] >= 0.80 or (sim[i][j] >= 0.68 and near)
            else:
                ratio = SequenceMatcher(None, a.title.lower(), b.title.lower()).ratio()
                dup = (near or a.line is None or b.line is None) and ratio > 0.55
            if dup:
                parent[find(i)] = find(j)

    groups: dict[int, list[Finding]] = {}
    for i, f in enumerate(findings):
        groups.setdefault(find(i), []).append(f)
    kept = [max(g, key=lambda f: (SEVERITY[label_finding(f)], CONFIDENCE[f.confidence])) for g in groups.values()]
    order = {id(f): i for i, f in enumerate(findings)}
    return sorted(kept, key=lambda f: order[id(f)])


def size_mode(lines: int, soft: int, limit: int, hard: int) -> str:
    """Порог размера PR из стандарта: normal / acceptable / split / refuse."""
    if lines < soft:
        return "normal"
    if lines <= limit:
        return "acceptable"
    if lines <= hard:
        return "split"
    return "refuse"
