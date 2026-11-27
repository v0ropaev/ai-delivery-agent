from delivery_agent.models import Card, Classification, DoRResult, Finding, ScopeGuess
from delivery_agent.rules import (
    choose_route,
    dedupe,
    dor_gaps,
    estimate_size,
    label_finding,
    majority_dor,
    rank_assignees,
    size_mode,
)

from .conftest import CARD_FULL, CLS_FEATURE, CLS_INCIDENT, dor

DEVS = [
    {"login": "anna", "name": "Анна", "modules": ["billing", "reports"]},
    {"login": "boris", "name": "Борис", "modules": ["auth", "integrations"]},
    {"login": "dina", "name": "Дина", "modules": ["orders", "reports", "auth"]},
]


def finding(**kw) -> Finding:
    base = dict(file="app/x.py", line=10, title="t", why="ломает расчёт", category="logic", origin="introduced", confidence="high")
    return Finding(**(base | kw))


def test_dor_gaps_only_mandatory():
    r = DoRResult(**dor(False))
    assert dor_gaps(r) == ["goal", "acceptance_criteria", "inputs_examples"]
    assert dor_gaps(DoRResult(**dor(True))) == []


def test_route_priorities():
    card = Card(**CARD_FULL)
    ok, bad = DoRResult(**dor(True)), DoRResult(**dor(False))
    feature, incident = Classification(**CLS_FEATURE), Classification(**CLS_INCIDENT)
    assert choose_route(card, incident, bad, 0, 3).kind == "hotfix"  # инцидент важнее неполной постановки
    assert choose_route(card, feature, bad, 0, 3).kind == "clarify"
    assert choose_route(card, feature, bad, 3, 3).kind == "escalate_incomplete"
    assert choose_route(card, feature, ok, 1, 3).kind == "package"
    only_ac = DoRResult(**dor(True))
    only_ac.items[1].status = "missing"
    assert choose_route(card, feature, only_ac, 1, 3).kind == "confirm_ac"
    assert choose_route(card, feature, only_ac, 3, 3).kind == "escalate_incomplete"
    assert choose_route(Card(**CARD_FULL | {"is_work_request": False}), feature, ok, 0, 3).kind == "not_a_task"


def test_estimate_size_uses_same_kind_median_and_extra_modules():
    similar = [
        {"id": "A", "change_kind": "new_feature", "actual_lines": 300},
        {"id": "B", "change_kind": "new_feature", "actual_lines": 400},
        {"id": "C", "change_kind": "small_fix", "actual_lines": 40},
    ]
    one = estimate_size(ScopeGuess(modules=["reports"], change_kind="new_feature", rationale=""), similar)
    assert one.lines == 350 and one.band == "M" and not one.needs_decomposition and one.basis == ["A", "B"]
    two = estimate_size(ScopeGuess(modules=["reports", "billing"], change_kind="new_feature", rationale=""), similar)
    assert two.lines == 460  # 350 * 1.3: похожие задачи одномодульные, один модуль сверх типичного
    three = estimate_size(ScopeGuess(modules=["reports", "billing", "db"], change_kind="new_feature", rationale=""), similar)
    assert three.needs_decomposition and three.band == "L"  # 350 * 1.6 = 560


def test_estimate_size_does_not_double_count_multimodule_history():
    similar = [
        {"id": "T-101", "change_kind": "new_feature", "actual_lines": 340, "modules": ["reports", "billing"]},
        {"id": "T-111", "change_kind": "new_feature", "actual_lines": 480, "modules": ["billing", "reports"]},
        {"id": "T-117", "change_kind": "new_feature", "actual_lines": 310, "modules": ["reports", "billing"]},
        {"id": "T-131", "change_kind": "new_feature", "actual_lines": 260, "modules": ["reports", "orders"]},
    ]
    est = estimate_size(ScopeGuess(modules=["billing", "reports", "auth"], change_kind="new_feature", rationale=""), similar)
    assert est.lines == 420 and not est.needs_decomposition  # было 550 и лишняя декомпозиция


def test_estimate_size_default_without_history():
    est = estimate_size(ScopeGuess(modules=["db"], change_kind="migration", rationale=""), [])
    assert est.lines == 180 and est.basis == []


def test_rank_assignees_expertise_load_rotation():
    ranked = rank_assignees(["billing"], DEVS, load={}, recent={})
    assert ranked[0].login == "anna"
    ranked = rank_assignees(["billing"], DEVS, load={"anna": 4}, recent={})
    assert ranked[0].login != "anna"  # перегружена
    ranked = rank_assignees(["reports"], DEVS, load={}, recent={"reports": ["dina", "dina", "dina"]})
    assert ranked[0].login == "anna"  # ротация знаний: последние три задачи по модулю у Дины


def test_label_finding_follows_standard():
    assert label_finding(finding()) == "blocker"
    assert label_finding(finding(category="style")) == "nit"
    assert label_finding(finding(why="  ")) == "nit"  # blocker без обоснования — это nit
    assert label_finding(finding(confidence="low")) == "nit"
    assert label_finding(finding(origin="pre_existing")) == "later"
    assert label_finding(finding(origin="out_of_scope", category="security")) == "later"
    assert label_finding(finding(category="missing_test_critical")) == "blocker"
    assert label_finding(finding(category="test")) == "nit"


def test_dedupe_keeps_most_confident():
    a = finding(title="SQL-инъекция в фильтре", confidence="medium", category="security")
    b = finding(title="SQL инъекция в фильтре отчёта", line=11, confidence="high", category="security")
    c = finding(title="Нет теста на новый фильтр", line=40)
    out = dedupe([a, b, c])
    assert len(out) == 2 and any(f.confidence == "high" and f.category == "security" for f in out)


def test_semantic_dedupe_merges_paraphrases_and_keeps_strictest():
    a = finding(title="Проверка прав после выборки", line=24, category="security")
    b = finding(title="Post-retrieval фильтрация", line=24, category="no_go_zone", confidence="medium")
    c = finding(title="Деньги через float", line=31, category="other")  # nit
    d = finding(title="float для денежной суммы", line=31, category="no_go_zone")  # blocker
    e = finding(title="Сумма без округления", line=39, category="logic")
    sim = [
        [1, 0.88, 0.2, 0.2, 0.3],
        [0.88, 1, 0.2, 0.2, 0.3],
        [0.2, 0.2, 1, 0.70, 0.62],
        [0.2, 0.2, 0.70, 1, 0.55],
        [0.3, 0.3, 0.62, 0.55, 1],
    ]
    out = dedupe([a, b, c, d, e], sim)
    assert [f.title for f in out] == ["Проверка прав после выборки", "float для денежной суммы", "Сумма без округления"]


def test_size_mode_thresholds():
    assert size_mode(150, 200, 500, 1000) == "normal"
    assert size_mode(500, 200, 500, 1000) == "acceptable"
    assert size_mode(501, 200, 500, 1000) == "split"
    assert size_mode(1500, 200, 500, 1000) == "refuse"


def test_majority_dor_votes_per_item():
    strict = DoRResult(**dor(False))
    lenient = DoRResult(**dor(True))
    assert dor_gaps(majority_dor([lenient, lenient, strict])) == []
    assert dor_gaps(majority_dor([lenient, strict, strict])) == ["goal", "acceptance_criteria", "inputs_examples"]
    assert majority_dor([lenient]) is lenient
