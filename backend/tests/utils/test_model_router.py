from core.routing.router import EndpointState
import pytest


def test_endpoint_state_records_latency_and_calculates_average():
    state = EndpointState()

    state.record_latency(10)
    state.record_latency(20)
    state.record_latency(30)

    assert state.latencies == [10, 20, 30]
    assert state.avg_latency == 20
    
def test_endpoint_state_calculates_p95_latency():
    state = EndpointState()

    for latency in range(1, 101):
        state.record_latency(latency)

    assert state.p95_latency == 95
    
def test_endpoint_state_keeps_only_last_1000_latencies():
    state = EndpointState()

    for latency in range(1, 1002):
        state.record_latency(latency)

    assert len(state.latencies) == 1000
    assert state.latencies[0] == 2
    assert state.latencies[-1] == 1001

def test_endpoint_state_empty_latencies():
    state = EndpointState()

    assert state.latencies == []
    assert state.avg_latency == 0.0
    assert state.p95_latency == 0.0
    
from core.routing.router import RouteDecision


def test_route_decision_fields():
    decision = RouteDecision(
        model_id="llama-3",
        endpoint="http://localhost:8001",
        strategy="latency_aware",
        score=0.95,
    )

    assert decision.model_id == "llama-3"
    assert decision.endpoint == "http://localhost:8001"
    assert decision.strategy == "latency_aware"
    assert decision.score == 0.95
    
from core.routing.router import ModelRouter


def test_register_endpoint():
    router = ModelRouter(strategy="round_robin")

    router.register_endpoint(
        model_id="llama-3",
        endpoint="http://localhost:8001",
        cost_per_1k=0.5,
        quality_score=0.9,
    )

    assert "llama-3" in router.endpoints

    endpoint = router.endpoints["llama-3"]

    assert endpoint["endpoint"] == "http://localhost:8001"
    assert endpoint["cost_per_1k"] == 0.5
    assert endpoint["quality_score"] == 0.9
    assert isinstance(endpoint["state"], EndpointState)
    
def test_round_robin_routing_order():
    router = ModelRouter(strategy="round_robin")

    router.register_endpoint(
        "llama-3", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "qwen-3", "http://localhost:8002", 0.2, 0.85
    )
    router.register_endpoint(
        "mistral", "http://localhost:8003", 0.1, 0.8
    )

    decisions = [
        router.route(None)
        for _ in range(6)
    ]

    assert [d.model_id for d in decisions] == [
        "llama-3",
        "qwen-3",
        "mistral",
        "llama-3",
        "qwen-3",
        "mistral",
    ]
    
def test_route_raises_when_no_endpoints_registered():
    router = ModelRouter(strategy="round_robin")

    with pytest.raises(ValueError, match="No endpoints registered"):
        router.route(None)
        
        
def test_latency_aware_selects_endpoint_with_lowest_p95():
    router = ModelRouter(strategy="latency_aware")

    router.register_endpoint(
        "llama-3", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "qwen-3", "http://localhost:8002", 0.2, 0.85
    )
    router.register_endpoint(
        "mistral", "http://localhost:8003", 0.1, 0.8
    )

    router.endpoints["llama-3"]["state"].latencies = [80, 90, 100]
    router.endpoints["qwen-3"]["state"].latencies = [20, 30, 40]
    router.endpoints["mistral"]["state"].latencies = [50, 60, 70]

    decision = router.route(None)

    assert decision.model_id == "qwen-3"
    assert decision.endpoint == "http://localhost:8002"
    assert decision.strategy == "latency_aware"
    
def test_latency_aware_ignores_endpoints_without_latency_history():
    router = ModelRouter(strategy="latency_aware")

    router.register_endpoint(
        "llama-3", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "qwen-3", "http://localhost:8002", 0.2, 0.85
    )

    # llama-3 has measured latency
    router.endpoints["llama-3"]["state"].latencies = [20, 30, 40]

    # qwen-3 has no latency history

    decision = router.route(None)

    assert decision.model_id == "llama-3"
    
def test_latency_aware_raises_when_no_latency_history():
    router = ModelRouter(strategy="latency_aware")

    router.register_endpoint(
        "llama-3", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "qwen-3", "http://localhost:8002", 0.2, 0.85
    )

    with pytest.raises(ValueError, match="No endpoints have latency history"):
        router.route(None)
        
def test_cost_optimized_selects_cheapest_endpoint():
    router = ModelRouter(strategy="cost_optimized")

    router.register_endpoint(
        "llama-3", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "qwen-3", "http://localhost:8002", 0.2, 0.85
    )
    router.register_endpoint(
        "mistral", "http://localhost:8003", 0.1, 0.8
    )

    decision = router.route(None)

    assert decision.model_id == "mistral"
    assert decision.endpoint == "http://localhost:8003"
    assert decision.strategy == "cost_optimized"
    
def test_adaptive_penalizes_endpoint_with_higher_load():
    router = ModelRouter(strategy="adaptive")

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )
    router.register_endpoint(
        "model-b", "http://localhost:8002", 0.2, 0.8
    )

    # Give both endpoints identical latency history
    router.endpoints["model-a"]["state"].latencies = [50]
    router.endpoints["model-b"]["state"].latencies = [50]

    # Same base score, but different load
    router.endpoints["model-a"]["active_requests"] = 10
    router.endpoints["model-b"]["active_requests"] = 0

    decision = router.route(None)

    assert decision.model_id == "model-b"
    
def test_adaptive_selects_endpoint_with_highest_score():
    router = ModelRouter(strategy="adaptive")

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.5, 0.9
    )
    router.register_endpoint(
        "model-b", "http://localhost:8002", 0.2, 0.8
    )
    router.register_endpoint(
        "model-c", "http://localhost:8003", 0.1, 0.6
    )

    router.endpoints["model-a"]["state"].latencies = [100]
    router.endpoints["model-b"]["state"].latencies = [50]
    router.endpoints["model-c"]["state"].latencies = [200]

    decision = router.route(None)

    assert decision.model_id == "model-b"
    assert decision.strategy == "adaptive"
    assert decision.score is not None
    
def test_start_request_increments_active_requests():
    router = ModelRouter()

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )

    router.start_request("model-a")

    assert router.endpoints["model-a"]["active_requests"] == 1
    
def test_start_request_increments_multiple_times():
    router = ModelRouter()

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )

    router.start_request("model-a")
    router.start_request("model-a")
    router.start_request("model-a")

    assert router.endpoints["model-a"]["active_requests"] == 3
    
def test_start_request_raises_for_unknown_model():
    router = ModelRouter()

    with pytest.raises(ValueError, match="Unknown model"):
        router.start_request("unknown-model")
        
def test_finish_request_decrements_active_requests():
    router = ModelRouter()

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )

    router.start_request("model-a")
    router.start_request("model-a")

    router.finish_request("model-a", latency_ms=120)

    assert router.endpoints["model-a"]["active_requests"] == 1
    
def test_finish_request_records_latency():
    router = ModelRouter()

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )

    router.start_request("model-a")
    router.finish_request("model-a", latency_ms=120)

    state = router.endpoints["model-a"]["state"]

    assert state.latencies == [120]
    assert state.avg_latency == 120
    
def test_finish_request_raises_when_no_active_requests():
    router = ModelRouter()

    router.register_endpoint(
        "model-a", "http://localhost:8001", 0.2, 0.8
    )

    with pytest.raises(ValueError, match="No active requests"):
        router.finish_request("model-a", latency_ms=120)