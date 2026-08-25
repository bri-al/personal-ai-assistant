import asyncio

import pytest

from jarvis.core.errors import ToolError
from jarvis.core.retry import run_with_retries


class Flaky:
    def __init__(self, failures_before_success: int):
        self.failures_before_success = failures_before_success
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        if self.calls <= self.failures_before_success:
            raise ToolError("transient network blip", tool="demo", kind="network")
        return f"ok-after-{self.calls}"


class Permanent:
    def __init__(self):
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        raise ToolError("bad input", tool="demo", kind="invalid_params")


def test_transient_failure_recovers_within_limit():
    flaky = Flaky(failures_before_success=2)
    retries_seen: list[int] = []

    def on_retry(attempt, error):
        retries_seen.append(attempt)

    result = asyncio.run(
        run_with_retries(
            flaky, tool_name="demo", max_attempts=3, base_delay_s=0.01, on_retry=on_retry
        )
    )
    assert result == "ok-after-3"
    assert flaky.calls == 3
    assert retries_seen == [1, 2]


def test_permanent_errors_are_never_retried():
    permanent = Permanent()
    with pytest.raises(ToolError) as excinfo:
        asyncio.run(
            run_with_retries(permanent, tool_name="demo", max_attempts=3, base_delay_s=0.01)
        )
    assert excinfo.value.retryable is False
    assert permanent.calls == 1


def test_exhausted_attempts_raise_last_error():
    flaky = Flaky(failures_before_success=99)
    with pytest.raises(ToolError):
        asyncio.run(run_with_retries(flaky, tool_name="demo", max_attempts=4, base_delay_s=0.01))
    assert flaky.calls == 4
