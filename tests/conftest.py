from __future__ import annotations

import pytest

from delivery_agent.agent import Agent, Incoming
from delivery_agent.config import ROOT
from delivery_agent.deps import Deps
from delivery_agent.kb import KnowledgeBase
from delivery_agent.storage import Storage

from .fakes import FakeLLM, FakeTracker, make_settings

# --- типовые ответы модели ---------------------------------------------------

CARD_FULL = {
    "is_work_request": True,
    "title": "Выгрузка реестра оплат за день в XLSX",
    "goal": "Бухгалтерия сверяет оплаты с банком без ручного копирования",
    "description": "Нужна выгрузка оплат за выбранный день: номер счёта, клиент, сумма, статус",
    "acceptance_criteria": [
        "Дано: есть оплаты за день. Когда: бухгалтер нажимает Выгрузить. Тогда: скачивается XLSX со всеми оплатами дня",
        "Дано: оплат нет. Когда: выгрузка. Тогда: файл с заголовками и без строк",
    ],
    "inputs_examples": "Счёт 2024-115, ООО Ромашка, 12 000,00, оплачен",
    "deadline": "",
    "open_points": [],
}
CARD_VAGUE = CARD_FULL | {
    "title": "Сделать отчёт по оплатам",
    "goal": "",
    "acceptance_criteria": [],
    "inputs_examples": "",
    "open_points": ["какой период", "какой формат"],
}
CARD_NOT_TASK = CARD_FULL | {"is_work_request": False, "title": "Приветствие"}


def dor(ok: bool) -> dict:
    status = "ok" if ok else "missing"
    keys = ["goal", "acceptance_criteria", "scope_single", "inputs_examples", "access_data", "deadline"]
    return {
        "items": [
            {"key": k, "status": status if k in ("goal", "acceptance_criteria", "inputs_examples") else "ok", "evidence": "-"} for k in keys
        ],
        "summary": "все обязательные пункты выполнены" if ok else "нет цели, AC и примеров",
    }


CLS_FEATURE = {"task_type": "feature", "urgency": "normal", "is_incident": False, "rationale": "новая выгрузка"}
CLS_INCIDENT = {"task_type": "incident", "urgency": "critical", "is_incident": True, "rationale": "прод лежит"}
SCOPE_SMALL = {"modules": ["reports", "billing"], "change_kind": "small_fix", "rationale": "фильтр"}
SCOPE_BIG = {"modules": ["integrations", "billing", "db", "orders", "reports"], "change_kind": "integration", "rationale": "обмен с 1С"}
CLARIFY = {
    "questions": ["За какой период нужна выгрузка: день, неделя или произвольный?", "Формат: XLSX или CSV?"],
    "draft_ac": ["Дано: оплаты за день. Когда: выгрузка. Тогда: XLSX со всеми оплатами (предположение)"],
    "message": "Чтобы взять задачу в работу, уточните, пожалуйста, несколько деталей.",
}
DECOMP = {
    "subtasks": [
        {
            "title": "Модель и миграция оплат 1С",
            "description": "таблица",
            "acceptance_criteria": ["миграция с down"],
            "modules": ["db"],
            "est_lines": 180,
        },
        {
            "title": "Загрузчик оплат из 1С",
            "description": "клиент",
            "acceptance_criteria": ["оплаты загружаются раз в час"],
            "modules": ["integrations"],
            "est_lines": 320,
        },
    ],
    "rationale": "сначала данные, потом интеграция",
}


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def tracker() -> FakeTracker:
    return FakeTracker()


@pytest.fixture
def agent(llm: FakeLLM, tracker: FakeTracker) -> Agent:
    s = make_settings()
    deps = Deps(s=s, store=Storage(":memory:"), llm=llm, kb=KnowledgeBase(ROOT / "data" / "kb", None), tracker=tracker)
    return Agent(deps)


class Chat:
    """Помощник: отправить текст / нажать кнопку от имени пользователя и получить ответы."""

    def __init__(self, agent: Agent, user_id: int = 1, chat_id: int = 1):
        self.agent, self.user_id, self.chat_id, self.n = agent, user_id, chat_id, 0
        self.last = []

    async def say(self, text: str):
        self.n += 1
        kind = "command" if text.startswith("/") else "text"
        self.last = await self.agent.handle(Incoming(self.user_id, self.chat_id, "Тест", kind, text, f"t:{self.user_id}:{self.n}"))
        return self.last

    async def press(self, data_prefix: str):
        data = next(b.data for o in self.last for row in o.buttons for b in row if b.data.startswith(data_prefix))
        self.n += 1
        self.last = await self.agent.handle(Incoming(self.user_id, self.chat_id, "Тест", "callback", data, f"cb:{self.user_id}:{self.n}"))
        return self.last

    def text(self) -> str:
        return "\n---\n".join(o.text for o in self.last)


@pytest.fixture
def chat(agent: Agent) -> Chat:
    return Chat(agent)
