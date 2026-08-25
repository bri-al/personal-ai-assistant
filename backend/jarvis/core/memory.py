from __future__ import annotations

import logging
import math
import struct
from typing import Any

from jarvis.config import Settings
from jarvis.core.errors import ToolError
from jarvis.core.llm import LLMClient
from jarvis.core.security import contains_obvious_secret
from jarvis.db.repositories import MemoryRepository

logger = logging.getLogger("jarvis.memory")

SENSITIVE_HINT = (
    "This looks like a secret/credential. Storing secrets is blocked by policy."
)


class MemoryService:
    def __init__(self, repo: MemoryRepository, llm: LLMClient | None, settings: Settings):
        self.repo = repo
        self.llm = llm
        self.settings = settings

    def remember(self, content: str, kind: str = "LONG", source: str = "user", force: bool = False) -> int:
        content = content.strip()
        if not content:
            raise ToolError("Nothing to remember.", tool="memory", kind="invalid_params")
        if not force and contains_obvious_secret(content):
            raise ToolError(SENSITIVE_HINT, tool="memory", kind="permission")
        memory_id = self.repo.remember(content, kind=kind, source=source)
        logger.info("memory stored id=%d kind=%s chars=%d", memory_id, kind, len(content))
        return memory_id

    def recall(self, query: str, limit: int = 5) -> list[dict]:
        results = []
        if self.settings.semantic_memory_enabled and self.llm is not None:
            try:
                results = self._semantic_search(query, limit)
            except Exception as exc:
                logger.warning("semantic search failed, falling back to keyword: %s", exc)
        if not results:
            results = self.repo.search(query, limit=limit)
        return results

    def _cosine(self, a: bytes, b: bytes) -> float:
        va = struct.unpack(f"{len(a)//4}f", a)
        vb = struct.unpack(f"{len(b)//4}f", b)
        dot = sum(x * y for x, y in zip(va, vb))
        na = math.sqrt(sum(x * x for x in va))
        nb = math.sqrt(sum(x * x for x in vb))
        return dot / (na * nb) if na and nb else 0.0

    def _semantic_search(self, query: str, limit: int) -> list[dict]:
        assert self.llm is not None
        vectors = sync_embed(self.llm, [query])
        if not vectors:
            return []
        query_vector = vectors[0]
        candidates = self.repo.list_active(with_embeddings=True)
        scored = []
        for row in candidates:
            emb = row.pop("embedding")
            score = self._cosine(emb, struct.pack(f"{len(query_vector)}f", *query_vector))
            scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [row for _, row in scored[:limit]]
        if top:
            return top
        return self.repo.recent(limit=limit)

    async def embed_and_attach(self, memory_id: int, content: str) -> bool:
        if not (self.settings.semantic_memory_enabled and self.llm is not None):
            return False
        from jarvis.core.retry import run_with_retries

        async def _call():
            return await self.llm.embed([content])

        try:
            vectors = await run_with_retries(_call, tool_name="memory.embed", max_attempts=2, base_delay_s=1.0)
        except Exception as exc:
            logger.warning("embedding unavailable; memory stored without vector: %s", exc)
            return False
        if vectors:
            packed = struct.pack(f"{len(vectors[0])}f", *vectors[0])
            self.repo.set_embedding(memory_id, packed)
            return True
        return False


def sync_embed(llm: LLMClient, texts: list[str]) -> list[list[float]]:
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(llm.embed(texts))
    finally:
        loop.close()
