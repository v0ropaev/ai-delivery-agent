"""База знаний и гибридный поиск (RAG).

Источники: история задач команды (размер диффа, модули, AC), Definition of Ready, стандарт ревью,
состав команды. Поиск гибридный (лекция 4): BM25 по словам + косинусная близость эмбеддингов,
результаты сливаются через Reciprocal Rank Fusion. Если эмбеддинги недоступны — работает только BM25
(контролируемое ограничение функций, а не отказ).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .llm import LLMClient, LLMUnavailable

log = logging.getLogger("delivery_agent.kb")
_WORD = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")


def tokenize(text: str) -> list[str]:
    # Грубый стемминг для русского: обрезаем длинные слова до 6 символов («выгрузка/выгрузку» → «выгруз»).
    return [w[:6] if len(w) > 6 else w for w in (m.lower() for m in _WORD.findall(text)) if len(w) > 1]


@dataclass
class Doc:
    doc_id: str
    kind: str  # task | dor | standard
    text: str
    meta: dict = field(default_factory=dict)


class KnowledgeBase:
    def __init__(self, kb_dir: Path, llm: LLMClient | None = None):
        self.dir = Path(kb_dir)
        self.llm = llm
        self.team: dict = yaml.safe_load((self.dir / "team.yaml").read_text(encoding="utf-8"))
        self.dor_text = (self.dir / "dor.md").read_text(encoding="utf-8")
        self.standard_text = (self.dir / "review_standard.md").read_text(encoding="utf-8")
        self.tasks: list[dict] = yaml.safe_load((self.dir / "past_tasks.yaml").read_text(encoding="utf-8"))
        self.docs = self._build_docs()
        self._tokens = [tokenize(d.text) for d in self.docs]
        self._df = Counter(t for toks in self._tokens for t in set(toks))
        self._avgdl = sum(map(len, self._tokens)) / max(len(self._tokens), 1)
        self._emb: np.ndarray | None = None

    # --- справочные данные ------------------------------------------------
    @property
    def modules(self) -> dict[str, str]:
        return self.team["modules"]

    @property
    def developers(self) -> list[dict]:
        return self.team["developers"]

    def developer(self, login: str) -> dict | None:
        return next((d for d in self.developers if d["login"] == login), None)

    # --- индекс ------------------------------------------------------------
    def _build_docs(self) -> list[Doc]:
        docs = [
            Doc(
                f"task:{t['id']}",
                "task",
                f"{t['title']}. {t['description']} Модули: {', '.join(t['modules'])}. Тип: {t['type']}.",
                t,
            )
            for t in self.tasks
        ]
        for i, part in enumerate(_sections(self.standard_text)):
            docs.append(Doc(f"standard:{i}", "standard", part))
        for i, part in enumerate(_sections(self.dor_text)):
            docs.append(Doc(f"dor:{i}", "dor", part))
        return docs

    async def ensure_index(self) -> bool:
        """Строит (или читает из кэша) эмбеддинги документов. False — работаем только на BM25."""
        if self._emb is not None:
            return True
        if self.llm is None:
            return False
        digest = hashlib.sha256("\n".join(d.text for d in self.docs).encode()).hexdigest()[:16]
        cache = self.dir.parent / f"kb_index_{digest}.npy"
        if cache.exists():
            self._emb = np.load(cache)
            return True
        try:
            emb = await self.llm.embed([d.text for d in self.docs])
        except LLMUnavailable as exc:
            log.warning("эмбеддинги недоступны, поиск только по BM25: %s", exc)
            return False
        self._emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        np.save(cache, self._emb)
        return True

    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q = tokenize(query)
        n = len(self.docs)
        scores = np.zeros(n)
        for i, toks in enumerate(self._tokens):
            tf = Counter(toks)
            dl = len(toks)
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                scores[i] += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * dl / self._avgdl))
        return scores

    async def search(self, query: str, kind: str | None = None, k: int = 5) -> list[tuple[Doc, float]]:
        idx = [i for i, d in enumerate(self.docs) if kind is None or d.kind == kind]
        bm = self._bm25(query)
        rankings = [sorted(idx, key=lambda i: -bm[i])]
        if await self.ensure_index() and self.llm is not None:
            try:
                qv = (await self.llm.embed([query]))[0]
                qv = qv / np.linalg.norm(qv)
                cos = self._emb @ qv
                rankings.append(sorted(idx, key=lambda i: -cos[i]))
            except LLMUnavailable as exc:
                log.warning("эмбеддинг запроса недоступен: %s", exc)
        fused: dict[int, float] = {}
        for ranking in rankings:  # Reciprocal Rank Fusion
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(self.docs[i], round(fused[i], 5)) for i in top]


def _sections(md: str) -> list[str]:
    parts = re.split(r"\n(?=## )", md)
    return [p.strip() for p in parts if p.strip()]
