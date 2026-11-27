"""Схемы структурированного вывода навыков и общие типы.

Каждый когнитивный навык возвращает одну из этих схем — код проверяет её (pydantic),
а решения о маршруте и метках принимает детерминированно (см. rules.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

# --- Квалификация задачи (SG1) ---------------------------------------------

DoRKey = Literal["goal", "acceptance_criteria", "scope_single", "inputs_examples", "access_data", "deadline"]


class Card(BaseModel):
    """A1. Нормализованная карточка задачи."""

    is_work_request: bool = Field(description="false, если сообщение не является заявкой на работу (приветствие, вопрос не по теме)")
    title: str = Field(description="Короткое название задачи в деловом стиле, до 80 символов")
    goal: str = Field(description="Зачем это нужно бизнесу; пусто, если не сказано")
    description: str = Field(description="Что нужно сделать, своими словами, без домыслов")
    acceptance_criteria: list[str] = Field(default_factory=list, description="Только критерии, явно сказанные заказчиком")
    inputs_examples: str = Field(default="", description="Примеры входных и выходных данных, если заказчик их дал")
    deadline: str = Field(default="", description="Срок, если назван")
    open_points: list[str] = Field(default_factory=list, description="Что осталось неясным")


class DoRItem(BaseModel):
    key: DoRKey
    status: Literal["ok", "missing", "unclear"]
    evidence: str = Field(description="Цитата или объяснение, почему такой статус")


class DoRResult(BaseModel):
    """A3. Проверка по Definition of Ready."""

    items: list[DoRItem]
    summary: str


class Classification(BaseModel):
    """A4. Тип и срочность."""

    task_type: Literal["bug", "feature", "refactoring", "incident"]
    urgency: Literal["low", "normal", "high", "critical"]
    is_incident: bool = Field(description="true только если сейчас сломан прод и страдают пользователи")
    rationale: str


class ScopeGuess(BaseModel):
    """A5 (часть, требующая понимания смысла). Сам расчёт объёма делает код по истории задач."""

    modules: list[str] = Field(description="Затронутые модули из списка допустимых")
    change_kind: Literal["small_fix", "new_endpoint", "new_feature", "integration", "migration", "refactoring"]
    rationale: str


class Clarification(BaseModel):
    """A8. Вопросы заказчику и проект AC."""

    questions: list[str] = Field(min_length=1, max_length=3, description="Закрытые конкретные вопросы по пробелам DoR")
    draft_ac: list[str] = Field(min_length=1, max_length=7, description="Проект проверяемых AC в форме Дано/Когда/Тогда")
    message: str = Field(description="Короткое вежливое вступление к вопросам, деловой стиль, без смайликов")


class DraftAC(BaseModel):
    """A8 (вариант): все факты есть, не хватает только сформулированных AC — агент формулирует, заказчик подтверждает."""

    draft_ac: list[str] = Field(min_length=1, max_length=7, description="AC в форме Дано/Когда/Тогда строго по фактам из карточки")
    message: str = Field(description="Одно предложение: критерии сформулированы по описанию заказчика, нужно подтверждение")


class Subtask(BaseModel):
    title: str
    description: str
    acceptance_criteria: list[str]
    modules: list[str]
    est_lines: int = Field(ge=10, le=2000)


class Decomposition(BaseModel):
    """A11. Декомпозиция на независимо мержимые части."""

    subtasks: list[Subtask] = Field(min_length=2, max_length=5)
    rationale: str


class PackageEdit(BaseModel):
    """A13. Правки лида к пакету."""

    title: str
    goal: str
    description: str
    acceptance_criteria: list[str]
    assignee: str = Field(description="login исполнителя из списка команды")
    task_type: Literal["bug", "feature", "refactoring", "incident"]
    change_summary: str = Field(description="Что именно изменено по просьбе лида, одним предложением")


# --- Предревью MR (SG4) ----------------------------------------------------

Category = Literal[
    "logic",
    "regression",
    "security",
    "data_leak",
    "irreversible",
    "missing_test_critical",
    "no_go_zone",
    "scope",
    "test",
    "style",
    "refactoring",
    "other",
]


class Finding(BaseModel):
    file: str
    line: int | None = Field(default=None, description="Номер строки в НОВОЙ версии файла из диффа")
    title: str
    why: str = Field(description="Одно предложение: почему это ломает или в чём проблема")
    category: Category
    origin: Literal["introduced", "pre_existing", "out_of_scope"] = Field(
        description="introduced — внесено этим PR; pre_existing — было до PR; out_of_scope — вне AC задачи"
    )
    suggested_fix: str = ""
    confidence: Literal["high", "medium", "low"] = "medium"


class CheckResult(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class ReviewBrief(BaseModel):
    """D10. Бриф для ревьюера."""

    summary: str = Field(description="Суть изменений в 2–3 предложениях")
    risk_zones: list[str] = Field(description="Где ревьюеру смотреть внимательнее")
    ac_coverage: list[str] = Field(description="По каждому AC: покрыт ли изменениями и тестами")


class FixStatus(BaseModel):
    index: int
    status: Literal["fixed", "still_present"]
    evidence: str


class RecheckResult(BaseModel):
    """E2. Сверка исправлений с blocker предыдущего цикла."""

    statuses: list[FixStatus]


# --- Исходящие сообщения ---------------------------------------------------


@dataclass
class Button:
    text: str
    data: str


@dataclass
class Outgoing:
    chat_id: int
    text: str
    buttons: list[list[Button]] = field(default_factory=list)
