from api.app import get_state


def test_get_state_returns_dict():
    state = get_state()

    assert isinstance(state, dict)


def test_get_state_returns_shared_state():
    state1 = get_state()
    state2 = get_state()

    assert state1 is state2
    
import pytest

import api.app as app_module


from fastapi.testclient import TestClient


def test_create_app_registers_routes():
    app = app_module.create_app()

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
    
def test_global_exception_handler_returns_json():
    from fastapi import APIRouter

    test_router = APIRouter()

    @test_router.get("/test-error")
    async def raise_error():
        raise ValueError("Something went wrong")

    app = app_module.create_app()
    app.include_router(test_router)

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as client:
        response = client.get("/test-error")

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Server Error"
    
def test_cold_start_and_app_share_traffic_analyzer():
    app = app_module.create_app()

    with TestClient(app):
        state = app_module.get_state()

        assert (
            state["traffic_analyzer"]
            is state["cold_start"].traffic_analyzer
        )
        
from core.serving.batch_scheduler import BatchScheduler


def test_create_completion_uses_batch_scheduler(monkeypatch):
    # Track whether BatchScheduler.enqueue() is called
    enqueue_calls = []

    original_enqueue = BatchScheduler.enqueue

    async def spy_enqueue(self, completion_request):
        enqueue_calls.append(completion_request)
        return await original_enqueue(self, completion_request)

    monkeypatch.setattr(
        BatchScheduler,
        "enqueue",
        spy_enqueue,
    )

    app = app_module.create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={
                "model": "llama-3",
                "prompt": "Hello, how are you?",
                "max_tokens": 32,
            },
        )

    # 1. HTTP request succeeded
    assert response.status_code == 200, response.text

    body = response.json()

    # 2. Completion response
    assert body["text"]
    assert body["request_id"] == enqueue_calls[0].request_id
    assert body["latency_ms"] >= 0

    # 3. Token usage exists
    assert "usage" in body
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["total_tokens"] > 0

    # 4. Verify request went through BatchScheduler
    assert len(enqueue_calls) == 1
    assert enqueue_calls[0].prompt == "Hello, how are you?"
    
from concurrent.futures import ThreadPoolExecutor


def test_concurrent_completions_through_batch_scheduler(monkeypatch):
    enqueue_calls = []
    original_enqueue = BatchScheduler.enqueue

    async def spy_enqueue(self, completion_request):
        enqueue_calls.append(completion_request)
        return await original_enqueue(self, completion_request)

    monkeypatch.setattr(
        BatchScheduler,
        "enqueue",
        spy_enqueue,
    )

    app = app_module.create_app()

    requests = [
        {"model": "llama-3", "prompt": f"Test prompt {i}", "max_tokens": 32}
        for i in range(4)
    ]

    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    client.post,
                    "/v1/completions",
                    json=request_data,
                )
                for request_data in requests
            ]

            responses = [future.result() for future in futures]
    for i, response in enumerate(responses):
        print(f"\nRequest {i}:")
        print("Status:", response.status_code)
        print("Body:", response.text)
    # 1. All requests succeeded
    assert all(
        response.status_code == 200
        for response in responses
    ), [
        {
            "status_code": response.status_code,
            "body": response.text,
        }
        for response in responses
    ]

    # 2. All requests returned valid completion responses
    bodies = [response.json() for response in responses]

    assert all(body["text"] for body in bodies)
    assert all(body["request_id"] for body in bodies)
    assert all(body["usage"]["total_tokens"] > 0 for body in bodies)

    # 3. All requests went through BatchScheduler
    assert len(enqueue_calls) == 4

    # 4. Every request has a unique request_id
    request_ids = [body["request_id"] for body in bodies]
    assert len(set(request_ids)) == 4

    # 5. Scheduler received all four requests
    scheduled_prompts = {req.prompt for req in enqueue_calls}
    assert scheduled_prompts == {
        "Test prompt 0",
        "Test prompt 1",
        "Test prompt 2",
        "Test prompt 3",
    }