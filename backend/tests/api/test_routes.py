from fastapi.testclient import TestClient
from api.app import create_app


def test_health():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_health_live():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_health_ready():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}

def test_list_models():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200

    body = response.json()

    assert body["object"] == "list"
    assert body["data"] == []
    
def test_load_model():
    app = create_app()

    with TestClient(app) as client:
        response = client.post("/v1/models/llama-3/load")

        assert response.status_code == 200

        body = response.json()

        assert body["id"] == "llama-3"
        assert body["object"] == "model"
        assert body["status"] == "READY"

        # Verify GET /v1/models also sees the model
        list_response = client.get("/v1/models")

        assert list_response.status_code == 200

        model_ids = {
            model["id"]
            for model in list_response.json()["data"]
        }

        assert "llama-3" in model_ids
        
def test_unload_model():
    app = create_app()

    with TestClient(app) as client:
        # Load model first
        load_response = client.post(
            "/v1/models/llama-3/load"
        )
        assert load_response.status_code == 200

        # Unload model
        response = client.delete(
            "/v1/models/llama-3"
        )

        assert response.status_code == 200

        body = response.json()

        assert body["id"] == "llama-3"
        assert body["status"] == "unloaded"

        # Verify model is gone
        list_response = client.get("/v1/models")

        model_ids = {
            model["id"]
            for model in list_response.json()["data"]
        }

        assert "llama-3" not in model_ids
        
def test_completion_stream():
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/completions/stream",
            json={
                "model": "llama-3",
                "prompt": "Hello",
                "max_tokens": 32,
                "stream": True,
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "text/event-stream"
    )

    assert "data:" in response.text
    assert "[DONE]" in response.text
    
def test_chat_completion():
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain RAG.",
                    }
                ],
                "max_tokens": 100,
            },
        )

    assert response.status_code == 200

    body = response.json()

    assert body["text"]
    assert body["request_id"]
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["completion_tokens"] > 0
    
def test_chat_completion_stream():
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions/stream",
            json={
                "model": "llama-3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain RAG.",
                    }
                ],
                "max_tokens": 100,
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "data:" in response.text
    assert "[DONE]" in response.text
    
def test_get_metrics():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

    body = response.text

    assert "llm_request_total" in body
    assert "llm_request_duration_seconds" in body
    assert "llm_tokens_generated_total" in body
    assert "llm_gpu_utilization_percent" in body
    
def test_get_routing_stats():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/routing/stats")

    assert response.status_code == 200

    body = response.json()

    assert "strategy" in body
    assert "total_models" in body
    assert "total_active_requests" in body
    assert "models" in body
    
def test_get_batch_stats():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/batch/stats")

    assert response.status_code == 200

    body = response.json()

    assert "queue_size" in body
    assert "max_batch_size" in body
    assert "effective_max_wait_ms" in body
    assert "adaptive" in body

    assert "batches_processed" in body
    assert "requests_processed" in body
    assert "requests_failed" in body

    assert "average_batch_size" in body
    assert "average_wait_time_ms" in body
    assert "average_processing_time_ms" in body

    assert "recent_batches" in body
    
def test_get_kv_cache_stats():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/kv-cache/stats")

    assert response.status_code == 200

    body = response.json()

    assert "cache_size" in body
    assert "max_memory_mb" in body
    assert "memory_used_mb" in body
    assert "memory_utilization" in body
    assert "block_size" in body

    assert "total_lookups" in body
    assert "cache_hits" in body
    assert "hit_rate" in body

    assert "total_tokens" in body
    assert "tokens_saved" in body
    assert "tokens_saved_ratio" in body
    
def test_get_cold_start_pool():
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/cold-start/pool")

    assert response.status_code == 200

    body = response.json()

    assert "total_models" in body
    assert "max_models" in body
    assert "loading_strategy" in body
    assert "eviction_policy" in body
    assert "models" in body

    assert isinstance(body["models"], list)
    
def test_prefetch_model():
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/cold-start/prefetch/llama-3"
        )

    assert response.status_code == 200

    body = response.json()

    assert body["model_id"] == "llama-3"
    assert body["status"] == "ready"
    assert body["access_count"] == 0
    
def test_prefetch_existing_model():
    app = create_app()

    with TestClient(app) as client:
        first = client.post(
            "/v1/cold-start/prefetch/llama-3"
        )
        second = client.post(
            "/v1/cold-start/prefetch/llama-3"
        )

    assert first.status_code == 200
    assert second.status_code == 200

    assert second.json()["model_id"] == "llama-3"
    assert second.json()["access_count"] == 1
    
def test_unload_cold_start_model():
    app = create_app()

    with TestClient(app) as client:
        prefetch_response = client.post(
            "/v1/cold-start/prefetch/llama-3"
        )
        assert prefetch_response.status_code == 200

        response = client.delete(
            "/v1/cold-start/pool/llama-3"
        )

    assert response.status_code == 200
    assert response.json()["model_id"] == "llama-3"
    assert response.json()["status"] == "unloaded"
    
def test_unload_model_not_in_warm_pool():
    app = create_app()

    with TestClient(app) as client:
        response = client.delete(
            "/v1/cold-start/pool/unknown-model"
        )

    assert response.status_code == 404
    
def test_get_cold_start_status():
    app = create_app()

    with TestClient(app) as client:
        response = client.get(
            "/v1/cold-start/status"
        )

    assert response.status_code == 200

    body = response.json()

    assert "running" in body
    assert "loading_strategy" in body
    assert "eviction_policy" in body
    assert "max_models" in body
    assert "ttl_seconds" in body
    assert "prediction_interval" in body
    assert "initial_models" in body
    assert "predictive_task_running" in body

    assert body["loading_strategy"] == "on_demand"
    assert body["predictive_task_running"] is False