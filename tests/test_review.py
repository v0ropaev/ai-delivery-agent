"""Сквозные сценарии предревью."""

from delivery_agent.review import annotate_diff
from delivery_agent.tracker import PRFile, PullRequest

PATCH = """@@ -10,3 +10,5 @@ def total(items):
     s = 0
-    for i in items: s += i.price
+    for i in items:
+        s += i.price * i.qty
+    log.info("user email %s", user.email)
     return s"""

URL = "https://github.com/v0ropaev/ai-delivery-sandbox/pull/7"


def pr(sha="aaa", additions=4, deletions=1, body="Closes #1"):
    return PullRequest(7, "Учёт количества в сумме", body, "dev", sha, "main", additions, deletions, 1, URL)


def setup_pr(tracker, **kw):
    tracker.issues.append(
        {"number": 1, "title": "Сумма заказа", "body": "## Критерии приёмки\n- сумма учитывает количество", "labels": [], "url": "u"}
    )
    tracker.pulls[7] = pr(**kw)
    tracker.files[7] = [PRFile("app/orders.py", "modified", 4, 1, PATCH)]


BLOCKER = {
    "file": "app/orders.py",
    "line": 13,
    "title": "Email пользователя в логах",
    "why": "Персональные данные попадают в журнал",
    "category": "data_leak",
    "origin": "introduced",
    "suggested_fix": "логировать id",
    "confidence": "high",
}
LATER = BLOCKER | {"line": 10, "title": "Нет обработки пустого списка", "category": "logic", "origin": "pre_existing"}
BRIEF = {"summary": "Сумма считает количество.", "risk_zones": ["расчёт суммы"], "ac_coverage": ["AC1 покрыт"]}


def checks(llm, *findings_per_call):
    llm.set("CheckResult", *[{"findings": f} for f in findings_per_call])


def test_annotate_diff_numbers_new_lines():
    text, valid = annotate_diff([PRFile("a.py", "modified", 3, 1, PATCH)], 10_000)
    assert "   13 +    log.info" in text
    assert valid["a.py"] == {10, 11, 12, 13, 14}


async def test_clean_pr_gets_brief_for_reviewer(chat, llm, tracker, agent):
    setup_pr(tracker)
    checks(llm, [])
    llm.set("ReviewBrief", BRIEF)
    await chat.say(f"/review {URL}")
    assert "Blocker нет" in chat.text() and "Готово к ревью" in chat.text()
    assert tracker.reviews[0]["comments"] == [] and "Бриф для ревьюера" in tracker.comments[0][1]
    assert agent.d.store.one("SELECT state FROM reviews")["state"] == "ready_for_human"
    assert {"D1", "C3", "D2", "D3", "D4", "D5", "D6", "D7", "D9", "D10"} <= {
        r["skill_id"] for r in agent.d.store.all("SELECT skill_id FROM steps")
    }


async def test_blocker_then_fix_then_clean(chat, llm, tracker, agent):
    setup_pr(tracker)
    checks(llm, [BLOCKER], [], [], [], [], [], [], [])  # цикл 1: D2..D5, цикл 2: D2..D5
    llm.set("RecheckResult", {"statuses": [{"index": 1, "status": "fixed", "evidence": "лог удалён"}]})
    llm.set("ReviewBrief", BRIEF)
    await chat.say(f"/review {URL}")
    assert "<b>blocker</b>" in chat.text()
    c = tracker.reviews[0]["comments"][0]
    assert c["line"] == 13 and c["body"].startswith("**blocker:**")
    await chat.press("rv_re:")
    assert "нет новых коммитов" in chat.text()
    tracker.pulls[7] = pr(sha="bbb")
    chat.last = [o for o in chat.last]  # кнопки прежнего сообщения остаются у пользователя
    review = agent.d.store.one("SELECT review_id FROM reviews")
    out = await agent.review.recheck(agent.d.store.get_review(review["review_id"]))
    text = "\n".join(o.text for o in out)
    assert "Исправлено с прошлого цикла: 1 из 1" in text and "Blocker нет" in text
    assert "Сверка blocker прошлого цикла" in tracker.reviews[1]["body"]


async def test_second_cycle_drops_new_nits_and_blockers_outside_changed_files(chat, llm, tracker, agent):
    setup_pr(tracker)
    nit = BLOCKER | {"title": "Переименовать переменную", "category": "style"}
    other_file = BLOCKER | {"file": "app/other.py", "title": "Старая проблема в другом файле"}
    checks(llm, [BLOCKER], [], [], [], [BLOCKER, nit, other_file], [], [], [])
    llm.set("RecheckResult", {"statuses": [{"index": 1, "status": "still_present", "evidence": "лог на месте"}]})
    await chat.say(f"/review {URL}")
    tracker.pulls[7] = pr(sha="bbb")
    tracker.changed = {"app/orders.py"}
    review = agent.d.store.one("SELECT review_id FROM reviews")
    out = await agent.review.recheck(agent.d.store.get_review(review["review_id"]))
    text = "\n".join(o.text for o in out)
    assert "Переименовать" not in text and "Старая проблема" not in text and "Email пользователя" in text
    assert "правилу двух раундов" in tracker.reviews[1]["body"] and "отброшено: 2" in tracker.reviews[1]["body"]
    assert agent.d.store.one("SELECT detail FROM steps WHERE skill_id = 'E3'")["detail"].startswith("оставлено 1")


async def test_later_finding_creates_issue_on_confirm(chat, llm, tracker):
    setup_pr(tracker)
    checks(llm, [LATER])
    llm.set("ReviewBrief", BRIEF)
    await chat.say(f"/review {URL}")
    assert "Замечания later" in chat.text()
    await chat.press("later:")
    assert tracker.issues[-1]["title"].startswith("later:") and "later" in tracker.issues[-1]["labels"]


async def test_hallucinated_line_is_not_attached(chat, llm, tracker):
    setup_pr(tracker)
    checks(llm, [BLOCKER | {"line": 999}])
    await chat.say(f"/review {URL}")
    assert tracker.reviews[0]["comments"] == []
    assert "Замечания без привязки к строке" in tracker.reviews[0]["body"]


async def test_false_positive_feedback_is_logged(chat, llm, tracker, agent):
    setup_pr(tracker)
    checks(llm, [BLOCKER])
    await chat.say(f"/review {URL}")
    await chat.press("fp:")
    assert agent.d.store.one("SELECT kind FROM events WHERE kind = 'false_positive'")


async def test_size_gates(chat, llm, tracker, agent):
    setup_pr(tracker, additions=1400, deletions=10)
    await chat.say(f"/review {URL}")
    assert "больше 1000" in chat.text()
    assert agent.d.store.one("SELECT human_required FROM runs")["human_required"] == 1

    tracker.pulls[7] = pr(additions=580, deletions=20)
    agent.d.store.execute("DELETE FROM reviews")
    await chat.say(f"/review {URL}")
    assert "больше 500" in chat.text()
    checks(llm, [])
    llm.set("ReviewBrief", BRIEF)
    await chat.press("rv_go:")
    assert "Blocker нет" in chat.text()


async def test_foreign_repo_and_bad_url_rejected(chat):
    await chat.say("/review https://github.com/someone/else/pull/1")
    assert "только с репозиторием" in chat.text()
    await chat.say("/review not-a-link")
    assert "не ссылка" in chat.text()


async def test_review_cycles_limit_hands_off(chat, llm, tracker, agent):
    agent.d.s.max_review_cycles = 1
    setup_pr(tracker)
    checks(llm, [BLOCKER])
    await chat.say(f"/review {URL}")
    assert "Нужен человек" in chat.text()
    assert agent.d.store.one("SELECT outcome FROM runs")["outcome"] == "review_cycles_exceeded"
