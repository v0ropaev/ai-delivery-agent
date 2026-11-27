"""Сквозные сценарии квалификации задачи (Given / When / Then в именах тестов)."""

from delivery_agent.llm import LLMUnavailable

from .conftest import (
    CARD_FULL,
    CARD_NOT_TASK,
    CARD_VAGUE,
    CLARIFY,
    CLS_FEATURE,
    CLS_INCIDENT,
    DECOMP,
    SCOPE_BIG,
    SCOPE_SMALL,
    dor,
)


def ready(llm):
    llm.set("Card", CARD_FULL)
    llm.set("DoRResult", dor(True))
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)


async def test_complete_request_goes_to_lead_and_issue_is_created(chat, llm, tracker, agent):
    ready(llm)
    await chat.say("Нужна выгрузка оплат за день в XLSX ...")
    assert "передана тимлиду" in chat.text() and "Пакет квалификации" in chat.text()
    await chat.press("lead_ok:")
    assert "заведена" in chat.text()
    assert len(tracker.issues) == 1
    labels = tracker.issues[0]["labels"]
    assert "source:agent" in labels and "type:feature" in labels and any(lb.startswith("dev:") for lb in labels)
    task = agent.d.store.one("SELECT * FROM tasks")
    assert task["state"] == "created" and task["lead_decided_at"]
    runs = agent.d.store.all("SELECT scenario, status, outcome FROM runs ORDER BY started_at")
    assert [r["outcome"] for r in runs] == ["sent_to_lead", "issue_created"]
    skills = {r["skill_id"] for r in agent.d.store.all("SELECT skill_id FROM steps")}
    assert {"A1", "A2", "A3", "A4", "A5", "A6", "A12", "A13"} <= skills


async def test_vague_request_gets_questions_then_answer_completes_it(chat, llm, tracker, agent):
    llm.set("Card", CARD_VAGUE, CARD_FULL)  # 1-й вызов — нормализация, 2-й — слияние ответа
    llm.set("DoRResult", dor(False), dor(True))
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set("Clarification", CLARIFY)
    await chat.say("Сделайте отчёт по оплатам")
    assert "Вопросы" in chat.text() and "Раунд уточнений 1 из 3" in chat.text()
    assert agent.d.store.one("SELECT state FROM tasks")["state"] == "awaiting_customer"
    await chat.say("За день, XLSX, поля: счёт, клиент, сумма, статус")
    assert "передана тимлиду" in chat.text()
    events = [e["kind"] for e in agent.d.store.all("SELECT kind FROM events ORDER BY event_id")]
    assert events.count("clarification_requested") == 1 and "customer_answered" in events


async def test_customer_accepts_draft_ac_by_button(chat, llm):
    llm.set("Card", CARD_VAGUE, CARD_FULL)
    llm.set("DoRResult", dor(False), dor(True))
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set("Clarification", CLARIFY)
    await chat.say("Сделайте отчёт по оплатам")
    await chat.press("ac_ok:")
    assert "передана тимлиду" in chat.text()
    assert llm.count("Card") == 1  # подтверждение кнопкой не требует слияния ответа моделью


async def test_confirmed_ac_are_not_reopened_by_model(chat, llm, agent):
    """Заказчик подтвердил AC — даже если модель на повторной проверке сочтёт их размытыми, пункт закрыт."""
    only_ac = dor(True)
    only_ac["items"][1]["status"] = "unclear"
    llm.set("Card", CARD_FULL | {"acceptance_criteria": []})
    llm.set("DoRResult", only_ac)  # модель упорно считает AC размытыми
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set("DraftAC", {"draft_ac": ["Дано: x. Когда: y. Тогда: z"], "message": "Сформулировал критерии."})
    await chat.say("Выгрузка оплат")
    await chat.press("ac_ok:")
    assert "передана тимлиду" in chat.text()
    task = agent.d.store.one("SELECT card FROM tasks")
    assert "Дано: x" in task["card"]


async def test_three_rounds_without_answer_escalate_to_lead(chat, llm, agent):
    llm.set("Card", CARD_VAGUE)
    llm.set("DoRResult", dor(False))
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set("Clarification", CLARIFY)
    await chat.say("Сделайте отчёт")
    for _ in range(3):
        await chat.say("не знаю")
    assert "решение примет человек" in chat.text()
    run = agent.d.store.one("SELECT status, outcome, human_required FROM runs ORDER BY started_at DESC LIMIT 1")
    assert run["status"] == "handoff" and run["outcome"] == "escalated_incomplete" and run["human_required"] == 1


async def test_incident_is_escalated_and_hotfix_created(chat, llm, tracker):
    ready(llm)
    llm.set("Classification", CLS_INCIDENT)
    await chat.say("Прод лежит, клиенты не могут оформить заказ!")
    assert "Инцидент" in chat.text()
    await chat.press("hf_ok:")
    assert "hotfix" in tracker.issues[0]["labels"]


async def test_lead_downgrades_hotfix_to_regular_flow(chat, llm):
    ready(llm)
    llm.set("Classification", CLS_INCIDENT)
    await chat.say("Срочно! Отчёт падает")
    await chat.press("hf_no:")
    assert "Пакет квалификации" in chat.text()


async def test_big_task_is_decomposed_into_linked_issues(chat, llm, tracker):
    ready(llm)
    llm.set("ScopeGuess", SCOPE_BIG)
    llm.set("Decomposition", DECOMP)
    await chat.say("Обмен оплатами с 1С")
    assert "Декомпозиция" in chat.text()
    await chat.press("lead_ok:")
    assert len(tracker.issues) == 3
    assert "## Подзадачи" in tracker.issues[0]["body"] and "Часть задачи #1" in tracker.issues[1]["body"]


async def test_lead_edits_package(chat, llm):
    ready(llm)
    llm.set(
        "PackageEdit",
        {
            "title": CARD_FULL["title"],
            "goal": CARD_FULL["goal"],
            "description": CARD_FULL["description"],
            "acceptance_criteria": CARD_FULL["acceptance_criteria"] + ["Дано: CSV. Тогда: тоже работает"],
            "assignee": "boris",
            "task_type": "feature",
            "change_summary": "исполнитель Борис, добавлен AC про CSV",
        },
    )
    await chat.say("Выгрузка оплат")
    await chat.press("lead_edit:")
    await chat.say("исполнитель Борис, добавь AC про CSV")
    assert "Правки применены" in chat.text() and "Борис Елисеев" in chat.text()


async def test_not_a_task_gets_help(chat, llm, agent):
    llm.set("Card", CARD_NOT_TASK)
    await chat.say("Привет!")
    assert "Опишите задачу" in chat.text()
    assert agent.d.store.one("SELECT count(*) AS n FROM tasks")["n"] == 0


async def test_llm_unavailable_degrades_to_manual_handoff(chat, llm, agent):
    llm.set("Card", LLMUnavailable("503"))
    await chat.say("Нужна выгрузка")
    assert "временно недоступен" in chat.text() and "Ручная квалификация" in chat.text()
    task = agent.d.store.one("SELECT state FROM tasks")
    run = agent.d.store.one("SELECT status, human_required, error_type FROM runs")
    assert task["state"] == "manual" and run["status"] == "handoff" and run["human_required"] == 1
    assert run["error_type"] == "LLMUnavailable"


async def test_tracker_failure_keeps_approval_and_retry_creates_once(chat, llm, tracker, agent):
    ready(llm)
    tracker.fail_create = 1
    await chat.say("Выгрузка оплат")
    await chat.press("lead_ok:")
    assert "трекер недоступен" in chat.text()
    assert agent.d.store.one("SELECT state FROM tasks")["state"] == "approved"
    err = agent.d.store.one("SELECT status, error_stage FROM runs WHERE outcome = 'tracker_error'")
    assert err["error_stage"] == "A13"
    await chat.press("lead_ok:")
    assert len(tracker.issues) == 1 and "заведена" in chat.text()


async def test_duplicate_event_is_ignored(agent, llm):
    from delivery_agent.agent import Incoming

    ready(llm)
    msg = Incoming(1, 1, "Т", "text", "Выгрузка оплат", "dup:1")
    assert await agent.handle(msg)
    assert await agent.handle(msg) == []
    assert agent.d.store.one("SELECT count(*) AS n FROM tasks")["n"] == 1


async def test_only_author_can_answer_buttons(agent, llm):
    from .conftest import Chat

    ready(llm)
    llm.set("DoRResult", dor(False))
    llm.set("Clarification", CLARIFY)
    author, stranger = Chat(agent, 1, 1), Chat(agent, 2, 2)
    await author.say("Отчёт")
    stranger.last = author.last
    await stranger.press("ac_ok:")
    assert "только автору" in stranger.text()


async def test_voice_and_long_messages_are_handled(chat, agent):
    from delivery_agent.agent import Incoming

    out = await agent.handle(Incoming(1, 1, "Т", "voice", "", "v:1"))
    assert "Голосовые" in out[0].text
    await chat.say("x" * 5000)
    assert "слишком длинное" in chat.text()


async def test_only_ac_missing_agent_drafts_ac_and_customer_confirms(chat, llm):
    only_ac = dor(True)
    only_ac["items"][1]["status"] = "missing"  # acceptance_criteria
    llm.set("Card", CARD_FULL | {"acceptance_criteria": []}, CARD_FULL)
    llm.set("DoRResult", only_ac, dor(True))
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set(
        "DraftAC",
        {"draft_ac": ["Дано: оплаты за день. Когда: выгрузка. Тогда: CSV со всеми оплатами"], "message": "Сформулировал критерии."},
    )
    await chat.say("Выгрузка оплат за день в CSV, поля такие-то, пример строки такой-то")
    assert "Критерии приёмки по вашему описанию" in chat.text() and "Вопросы" not in chat.text()
    assert llm.count("Clarification") == 0
    await chat.press("ac_ok:")
    assert "передана тимлиду" in chat.text()


async def test_after_ac_confirmed_remaining_gap_asks_only_questions_and_offers_escalation(chat, llm, agent):
    """Живой случай T-6CFA: AC подтверждены, но нет примеров — не предлагать AC снова, дать выход «тимлиду как есть»."""
    gaps_ac_inputs = dor(True)
    gaps_ac_inputs["items"][1]["status"] = "missing"
    gaps_ac_inputs["items"][3]["status"] = "missing"
    only_inputs = dor(True)
    only_inputs["items"][3]["status"] = "unclear"
    llm.set("Card", CARD_VAGUE)
    llm.set("DoRResult", gaps_ac_inputs, only_inputs)
    llm.set("Classification", CLS_FEATURE)
    llm.set("ScopeGuess", SCOPE_SMALL)
    llm.set("Clarification", CLARIFY)
    await chat.say("Отчёт по оплатам")
    await chat.press("ac_ok:")
    assert "Критерии приёмки приняты" in chat.text()
    labels = [b.text for o in chat.last for row in o.buttons for b in row]
    assert "Принять предложенные AC" not in labels and "Передать тимлиду как есть" in labels
    await chat.press("to_lead:")
    assert "передана тимлиду с открытыми вопросами" in chat.text() and "Пакет с открытыми вопросами" in chat.text()
    run = agent.d.store.one("SELECT outcome, human_required FROM runs ORDER BY started_at DESC LIMIT 1")
    assert run["outcome"] == "escalated_by_customer" and run["human_required"] == 1
