from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from jarvis.core.errors import ToolError

logger = logging.getLogger("jarvis.retry")

T = TypeVar("T")


async def run_with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    tool_name: str,
    max_attempts: int,
    base_delay_s: float,
    on_retry: Callable[[int, ToolError], None] | None = None,
) -> T:
    last_error: ToolError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except ToolError as exc:
            last_error = exc
            if not exc.retryable or attempt == max_attempts:
                raise
            delay = base_delay_s * (2 ** (attempt - 1)) + random.uniform(0, 0.4)
            logger.warning(
                "tool=%s attempt=%d/%d failed kind=%s: %s -- retrying in %.1fs",
                tool_name,
                attempt,
                max_attempts,
                exc.kind,
                exc.message,
                delay,
            )
            if on_retry is not None:
                on_retry(attempt, exc)
            await asyncio.sleep(delay)
    raise last_error  # pragma: no cover - unreachable
