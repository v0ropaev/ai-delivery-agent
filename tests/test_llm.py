"""LLM-клиент: повтор при 429, исправление по ошибке схемы, резервная модель, отказ — без сети."""

from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, RateLimitError

from delivery_agent import llm as llm_mod
from delivery_agent.llm import LLMClient, LLMUnavailable, _extract_json
from delivery_agent.models import Classification
from delivery_agent.observability import Run
from delivery_agent.storage import Storage

from .fakes import make_settings

GOOD = '{"task_type": "bug", "urgency": "normal", "is_incident": false, "rationale": "r"}'


def resp(content: str, cost: float = 0.001):
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=cost)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage)


def status_error(code: int):
    req = httpx.Request("POST", "https://x")
    return APIStatusError("err", response=httpx.Response(code, request=req), body=None)


def rate_limit():
    req = httpx.Request("POST", "https://x")
    return RateLimitError("rate", response=httpx.Response(429, request=req), body=None)


class ScriptedCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.models = []

    async def create(self, *, model, **kw):
        self.models.append(model)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client_with(script):
    comp = ScriptedCompletions(script)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    return LLMClient(make_settings(model_fast="m-main", model_fallback="m-fallback"), client=fake), comp


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def _s(_):
        return None

    monkeypatch.setattr(llm_mod.asyncio, "sleep", _s)


async def run_in_step(client, store):
    run = Run(store, "test")
    async with run.step("A4", "x") as st:
        result = await client.json(Classification, system="s", user="u")
    return result, st


async def test_valid_json_and_cost_recorded():
    store = Storage(":memory:")
    client, comp = client_with([resp(GOOD, cost=0.002)])
    r, st = await run_in_step(client, store)
    assert r.task_type == "bug" and st.cost_usd == 0.002 and st.status == "success"
    assert store.one("SELECT cost_usd, model FROM steps")["model"] == "m-main"


async def test_retry_on_rate_limit():
    client, comp = client_with([rate_limit(), resp(GOOD)])
    r, st = await run_in_step(client, Storage(":memory:"))
    assert r.urgency == "normal" and comp.models == ["m-main", "m-main"] and st.attempts == 2


async def test_repair_after_schema_error():
    client, comp = client_with([resp('{"task_type": "unknown"}'), resp(GOOD)])
    r, _ = await run_in_step(client, Storage(":memory:"))
    assert r.task_type == "bug" and comp.models == ["m-main", "m-main"]


async def test_fallback_model_on_client_error():
    client, comp = client_with([status_error(400), resp(GOOD)])
    r, st = await run_in_step(client, Storage(":memory:"))
    assert comp.models == ["m-main", "m-fallback"] and st.status == "fallback"


async def test_unavailable_after_everything_fails():
    client, _ = client_with([status_error(503)] * 3 + [status_error(503)] * 3)
    with pytest.raises(LLMUnavailable):
        await run_in_step(client, Storage(":memory:"))


def test_extract_json_from_fence_and_prose():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Вот ответ: {"a": 2} — готово') == {"a": 2}
    with pytest.raises(ValueError):
        _extract_json("нет json")
