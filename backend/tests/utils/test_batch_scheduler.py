
from types import SimpleNamespace
import asyncio
import pytest

from core.serving.batch_scheduler import BatchScheduler


@pytest.mark.asyncio
async def test_single_request():
    # 1. Create a scheduler
    scheduler = BatchScheduler(
        max_batch_size=1,
        max_wait_ms=100,
    )

    # 2. Define a mock process function
    async def process_fn(requests):
        return [
            SimpleNamespace(request_id=request.request_id)
            for request in requests
        ]

    # 3. Start the scheduler
    scheduler.start(process_fn)

    try:
        # 4. Create a request
        request = SimpleNamespace(
            request_id="request-1",
            priority=0,
        )

        # 5. Submit the request and wait for response
        response = await scheduler.enqueue(request)

        # 6. Verify the response
        assert response.request_id == "request-1"

    finally:
        # 7. Stop the scheduler
        await scheduler.stop()


@pytest.mark.asyncio
async def test_batch_size_trigger():
    scheduler = BatchScheduler(
        max_batch_size=3,
        max_wait_ms=1000,
    )

    processed_batches = []

    async def process_fn(requests):
        processed_batches.append(requests)

        return [
            SimpleNamespace(request_id=request.request_id)
            for request in requests
        ]

    scheduler.start(process_fn)

    try:
        requests = [
            SimpleNamespace(
                request_id=f"request-{i}",
                priority=0,
            )
            for i in range(3)
        ]

        responses = await asyncio.gather(
            *(scheduler.enqueue(request) for request in requests)
        )

        assert len(responses) == 3

        # process_fn should be called exactly once
        assert len(processed_batches) == 1

        # The batch should contain all three requests
        assert len(processed_batches[0]) == 3

    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_priority_order():
    scheduler = BatchScheduler(max_batch_size=2, max_wait_ms=1000)
    processed_batches = []

    async def process_fn(requests):
        processed_batches.append(requests)
        return [
            SimpleNamespace(request_id=request.request_id)
            for request in requests
        ]

    scheduler.start(process_fn)

    try:
        requests = [
            SimpleNamespace(request_id="low", priority=1),
            SimpleNamespace(request_id="high", priority=10),
            SimpleNamespace(request_id="medium", priority=5),
        ]

        responses = await asyncio.gather(
            *(scheduler.enqueue(request) for request in requests)
        )

        assert len(responses) == 3

        first_batch = processed_batches[0]

        assert len(first_batch) == 2
        assert [request.request_id for request in first_batch] == [
            "high",
            "medium",
        ]

    finally:
        await scheduler.stop()
        
        
@pytest.mark.asyncio
async def test_timeout_trigger():
    scheduler = BatchScheduler(
        max_batch_size=3,
        max_wait_ms=100,
    )
    processed_batches = []

    async def process_fn(requests):
        processed_batches.append(requests)
        return [
            SimpleNamespace(request_id=request.request_id)
            for request in requests
        ]

    scheduler.start(process_fn)

    try:
        request = SimpleNamespace(
            request_id="request-1",
            priority=0,
        )

        response = await scheduler.enqueue(request)

        assert response.request_id == "request-1"
        assert len(processed_batches) == 1
        assert len(processed_batches[0]) == 1

    finally:
        await scheduler.stop()