"""LLM-клиент: структурированный вывод, проверка схемы, повторы, резервная модель, учёт стоимости.

Принцип из лекций 3 и 5: модель возвращает структуру, код проверяет её по схеме.
- Временный сбой (429, 5xx, таймаут) — повтор с экспоненциальной паузой и случайным разбросом.
- Невалидный JSON или нарушение схемы — одна попытка «исправь по ошибке» (repair), затем резервная модель.
- Ошибка доступа/запроса (4xx) — сразу резервная модель, повторять бессмысленно.
- Все попытки исчерпаны — LLMUnavailable; вызывающий код переходит в ограниченный режим (handoff человеку).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from typing import TypeVar

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from .config import Settings
from .observability import current_step

log = logging.getLogger("delivery_agent.llm")
T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    """Ни основная, ни резервная модель не дали валидного ответа."""


class LLMClient:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None):
        self.s = settings
        self.client = client or AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=0,  # повторы делаем сами, чтобы видеть их в журнале
        )

    async def json(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4000,
    ) -> T:
        primary = model or self.s.model_fast
        models = [primary] + ([self.s.model_fallback] if self.s.model_fallback != primary else [])
        schema_json = schema.model_json_schema()
        system_full = (
            f"{system}\n\nВерни ТОЛЬКО JSON-объект, соответствующий JSON Schema ниже, без пояснений и без markdown.\n"
            f"JSON Schema:\n{json.dumps(schema_json, ensure_ascii=False)}"
        )
        last_error: Exception | None = None

        for model_idx, m in enumerate(models):
            messages = [{"role": "system", "content": system_full}, {"role": "user", "content": user}]
            repaired = False
            attempt = 0
            while attempt < self.s.llm_max_retries:
                attempt += 1
                try:
                    resp = await self.client.chat.completions.create(
                        model=m,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {"name": schema.__name__, "schema": schema_json},
                        },
                        extra_body={"usage": {"include": True}},
                    )
                except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                    last_error = exc
                    await self._backoff(attempt, m, exc)
                    continue
                except APIStatusError as exc:
                    last_error = exc
                    if exc.status_code >= 500:
                        await self._backoff(attempt, m, exc)
                        continue
                    log.warning("LLM %s: неповторяемая ошибка %s, переход к резервной модели", m, exc.status_code)
                    break

                self._record(resp, m, fallback=model_idx > 0)
                content = (resp.choices[0].message.content or "") if resp.choices else ""
                try:
                    return schema.model_validate(_extract_json(content))
                except (ValueError, ValidationError) as exc:
                    last_error = exc
                    if repaired:
                        log.warning("LLM %s: ответ снова не прошёл схему, переход к резервной модели", m)
                        break
                    repaired = True
                    messages += [
                        {"role": "assistant", "content": content[:8000]},
                        {
                            "role": "user",
                            "content": f"Ответ не прошёл проверку схемы. Исправь и верни только валидный JSON.\nОшибка: {str(exc)[:1500]}",
                        },
                    ]
        raise LLMUnavailable(f"LLM недоступна или вернула невалидный ответ: {last_error}")

    async def embed(self, texts: list[str]) -> np.ndarray:
        for attempt in range(1, self.s.llm_max_retries + 1):
            try:
                resp = await self.client.embeddings.create(model=self.s.model_embed, input=texts)
                self._record(resp, self.s.model_embed, fallback=False)
                return np.array([d.embedding for d in resp.data], dtype=np.float32)
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                await self._backoff(attempt, self.s.model_embed, exc)
            except APIStatusError as exc:
                if exc.status_code >= 500:
                    await self._backoff(attempt, self.s.model_embed, exc)
                else:
                    raise LLMUnavailable(f"embeddings: {exc}") from exc
        raise LLMUnavailable("embeddings недоступны")

    async def _backoff(self, attempt: int, model: str, exc: Exception) -> None:
        delay = min(20.0, 1.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.5)
        log.warning("LLM %s: %s, попытка %d, пауза %.1fs", model, type(exc).__name__, attempt, delay)
        st = current_step()
        if st:
            st.attempts += 1
        await asyncio.sleep(delay)

    @staticmethod
    def _record(resp, model: str, fallback: bool) -> None:
        usage = getattr(resp, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        cost = getattr(usage, "cost", None)
        if cost is None and usage is not None and getattr(usage, "model_extra", None):
            cost = usage.model_extra.get("cost")
        st = current_step()
        if st:
            st.record_llm(model, tokens_in, tokens_out, float(cost or 0.0), fallback)


def _extract_json(content: str) -> dict:
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("в ответе нет JSON-объекта")
        text = text[start : end + 1]
    return json.loads(text)
