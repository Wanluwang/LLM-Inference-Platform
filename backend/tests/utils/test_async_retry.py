import asyncio

import pytest

from src.utils.helpers import async_retry


def run_async(coro):
    return asyncio.run(coro)


async def fake_sleep(seconds):
    """Skip real sleeping during tests."""
    pass


def test_success_on_first_attempt(monkeypatch):
    monkeypatch.setattr(
        "src.utils.helpers.asyncio.sleep",
        fake_sleep,
    )

    call_count = 0

    @async_retry(max_attempts=3)
    async def mock_request():
        nonlocal call_count
        call_count += 1
        return "success"

    result = run_async(mock_request())

    assert result == "success"
    assert call_count == 1


def test_retry_then_success(monkeypatch):
    monkeypatch.setattr(
        "src.utils.helpers.asyncio.sleep",
        fake_sleep,
    )

    call_count = 0

    @async_retry(max_attempts=3)
    async def mock_request():
        nonlocal call_count
        call_count += 1

        if call_count < 3:
            raise TimeoutError("temporary failure")

        return "success"

    result = run_async(mock_request())

    assert result == "success"
    assert call_count == 3


def test_retry_exhausted_raises_last_exception(monkeypatch):
    monkeypatch.setattr(
        "src.utils.helpers.asyncio.sleep",
        fake_sleep,
    )

    call_count = 0
    exceptions = []

    @async_retry(max_attempts=3)
    async def mock_request():
        nonlocal call_count
        call_count += 1

        exc = TimeoutError(f"failure {call_count}")
        exceptions.append(exc)
        raise exc

    with pytest.raises(TimeoutError) as exc_info:
        run_async(mock_request())

    assert call_count == 3

    # The last exception should be propagated.
    assert exc_info.value is exceptions[-1]
    assert str(exc_info.value) == "failure 3"


def test_non_retryable_exception_propagates_immediately(monkeypatch):
    monkeypatch.setattr(
        "src.utils.helpers.asyncio.sleep",
        fake_sleep,
    )

    call_count = 0

    @async_retry(max_attempts=3)
    async def mock_request():
        nonlocal call_count
        call_count += 1
        raise ValueError("invalid request")

    with pytest.raises(ValueError, match="invalid request"):
        run_async(mock_request())

    # ValueError is not in the retryable exception list.
    assert call_count == 1