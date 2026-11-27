"""Фейки LLM и трекера для интеграционных тестов без сети."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from delivery_agent.config import Settings
from delivery_agent.llm import LLMUnavailable
from delivery_agent.observability import current_step
from delivery_agent.tracker import PRFile, PullRequest, TrackerError


class FakeLLM:
    """Возвращает заранее заданные ответы по имени схемы. Ответ — объект, dict, callable(user) или исключение."""

    def __init__(self, responses: dict[str, Any] | None = None):
        self.responses: dict[str, list[Any]] = defaultdict(list)
        self.calls: list[tuple[str, str]] = []
        for k, v in (responses or {}).items():
            self.set(k, v)

    def set(self, schema_name: str, *values: Any) -> None:
        self.responses[schema_name] = list(values)

    async def json(self, schema: type[BaseModel], *, system: str, user: str, model: str | None = None, **_: Any):
        self.calls.append((schema.__name__, user))
        queue = self.responses.get(schema.__name__)
        if not queue:
            raise AssertionError(f"нет ответа для схемы {schema.__name__}")
        value = queue[0] if len(queue) == 1 else queue.pop(0)
        if isinstance(value, Exception):
            raise value
        if callable(value) and not isinstance(value, BaseModel):
            value = value(user)
        st = current_step()
        if st:
            st.record_llm(model or "fake-model", 100, 50, 0.0001, fallback=False)
        return value if isinstance(value, BaseModel) else schema.model_validate(value)

    async def embed(self, texts: list[str]):
        raise LLMUnavailable("в тестах эмбеддинги отключены")

    def count(self, schema_name: str) -> int:
        return sum(1 for n, _ in self.calls if n == schema_name)


class FakeTracker:
    def __init__(self):
        self.issues: list[dict] = []
        self.pulls: dict[int, PullRequest] = {}
        self.files: dict[int, list[PRFile]] = {}
        self.repo_files: dict[str, str] = {"CLAUDE.md": "No-go: секреты только из окружения."}
        self.reviews: list[dict] = []
        self.comments: list[tuple[int, str]] = []
        self.fail_create: int = 0  # сколько ближайших create_issue упадут
        self.load: dict[str, int] = {}
        self.changed: set[str] | None = None

    async def open_load(self) -> dict[str, int]:
        return dict(self.load)

    async def create_issue(self, title: str, body: str, labels: list[str], marker: str) -> str:
        for it in self.issues:
            if marker in it["body"]:
                return it["url"]
        if self.fail_create:
            self.fail_create -= 1
            raise TrackerError("GitHub 503: unavailable", 503)
        n = len(self.issues) + 1
        url = f"https://github.com/v0ropaev/ai-delivery-sandbox/issues/{n}"
        self.issues.append({"number": n, "title": title, "body": f"{body}\n<!-- {marker} -->", "labels": labels, "url": url})
        return url

    async def update_issue_body(self, url: str, body: str) -> None:
        for it in self.issues:
            if it["url"] == url:
                it["body"] = body

    async def get_pull(self, number: int) -> PullRequest:
        if number not in self.pulls:
            raise TrackerError("GitHub 404: Not Found", 404)
        return self.pulls[number]

    async def get_pull_files(self, number: int) -> list[PRFile]:
        return self.files[number]

    async def changed_between(self, base_sha: str, head_sha: str) -> set[str]:
        return set(self.changed) if self.changed is not None else {f.path for fs in self.files.values() for f in fs}

    async def get_file(self, path: str, ref: str | None = None) -> str | None:
        return self.repo_files.get(path)

    async def get_issue(self, number: int) -> dict | None:
        for it in self.issues:
            if it["number"] == number:
                return it
        return None

    async def post_review(self, number: int, commit_id: str, body: str, comments: list[dict]) -> str:
        self.reviews.append({"number": number, "commit": commit_id, "body": body, "comments": comments})
        return f"https://github.com/v0ropaev/ai-delivery-sandbox/pull/{number}#review-{len(self.reviews)}"

    async def comment(self, number: int, body: str) -> str:
        self.comments.append((number, body))
        return f"https://github.com/v0ropaev/ai-delivery-sandbox/pull/{number}#c{len(self.comments)}"


def make_settings(**kw) -> Settings:
    base = dict(
        openrouter_api_key="x",
        github_token="x",
        github_repo="v0ropaev/ai-delivery-sandbox",
        telegram_bot_token="",
        lead_chat_id=None,
        reviewer_chat_id=None,
        demo_mode=True,
        db_path=":memory:",
        dor_votes=1,
    )
    return Settings(_env_file=None, **(base | kw))


Responder = Callable[[str], Any]
