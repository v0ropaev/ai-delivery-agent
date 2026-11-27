"""Общие зависимости сервисов (среда исполнения агента: модель, контекст, инструменты, состояние)."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

from .config import Settings
from .kb import KnowledgeBase
from .llm import LLMClient
from .storage import Storage
from .tracker import GitHubTracker


@dataclass
class Deps:
    s: Settings
    store: Storage
    llm: LLMClient
    kb: KnowledgeBase
    tracker: GitHubTracker

    def lead_chat(self, fallback: int) -> int:
        return self.s.lead_chat_id or self.store.chat_for_role("lead") or fallback

    def reviewer_chat(self, fallback: int) -> int:
        return self.s.reviewer_chat_id or self.store.chat_for_role("reviewer") or fallback

    def addressed(self, role_title: str, chat_id: int, author_chat: int, text: str) -> str:
        """В демо все роли в одном чате — подписываем, кому адресовано сообщение."""
        if chat_id == author_chat:
            return f"<i>Для роли «{role_title}»</i>\n{text}"
        return text


def esc(text: object) -> str:
    return escape(str(text or ""), quote=False)


def numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {esc(x)}" for i, x in enumerate(items, 1)) or "—"
