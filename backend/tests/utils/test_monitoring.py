from monitoring.metrics import MetricsCollector
import pytest

def test_metrics_collector_initializes_all_metrics():
    collector = MetricsCollector()

    assert collector.request_total is not None
    assert collector.request_duration is not None
    assert collector.tokens_generated is not None
    assert collector.gpu_utilization is not None
    assert collector.kv_cache_hit_rate is not None
    assert collector.active_requests is not None
    assert collector.cost_per_request is not None

def test_record_request_increments_counter():
    collector = MetricsCollector()

    collector.record_request(model="llama-3", status="success")
    collector.record_request(model="llama-3", status="success")
    collector.record_request(model="llama-3", status="error")

    success_count = collector.request_total.labels(
        model="llama-3",
        status="success",
    )._value.get()

    error_count = collector.request_total.labels(
        model="llama-3",
        status="error",
    )._value.get()

    assert success_count == 2
    assert error_count == 1
    
def test_record_request_duration():
    collector = MetricsCollector()

    collector.record_request_duration(
        model="llama-3",
        engine="vllm",
        duration=0.08,
    )

    metric = collector.request_duration.labels(
        model="llama-3",
        engine="vllm",
    )

    assert metric._sum.get() == pytest.approx(0.08)
    samples = {
        sample.name: sample.value
        for metric_family in collector.request_duration.collect()
        for sample in metric_family.samples
    }

    assert samples["llm_request_duration_seconds_count"] == 1
    
def test_record_tokens_generated():
    collector = MetricsCollector()

    collector.record_tokens(100)
    collector.record_tokens(50)
    collector.record_tokens(200)

    assert collector.tokens_generated._value.get() == 350
    
def test_set_gpu_utilization():
    collector = MetricsCollector()

    collector.set_gpu_utilization(35.0)
    assert collector.gpu_utilization._value.get() == 35.0

    collector.set_gpu_utilization(80.0)
    assert collector.gpu_utilization._value.get() == 80.0

    collector.set_gpu_utilization(20.0)
    assert collector.gpu_utilization._value.get() == 20.0
    
def test_set_kv_cache_hit_rate():
    collector = MetricsCollector()

    collector.set_kv_cache_hit_rate(0.75)
    assert collector.kv_cache_hit_rate._value.get() == pytest.approx(0.75)

    collector.set_kv_cache_hit_rate(0.9)
    assert collector.kv_cache_hit_rate._value.get() == pytest.approx(0.9)
    
def test_set_active_requests():
    collector = MetricsCollector()

    collector.set_active_requests(model="llama-3", count=3)
    collector.set_active_requests(model="qwen-3", count=5)

    assert collector.active_requests.labels(
        model="llama-3"
    )._value.get() == 3

    assert collector.active_requests.labels(
        model="qwen-3"
    )._value.get() == 5

    collector.set_active_requests(model="llama-3", count=1)

    assert collector.active_requests.labels(
        model="llama-3"
    )._value.get() == 1
    
def test_record_cost():
    collector = MetricsCollector()

    collector.record_cost(0.002)
    collector.record_cost(0.004)
    collector.record_cost(0.003)

    samples = {
        sample.name: sample.value
        for metric_family in collector.cost_per_request.collect()
        for sample in metric_family.samples
    }

    assert samples["llm_cost_per_request_usd_count"] == 3
    assert samples["llm_cost_per_request_usd_sum"] == pytest.approx(0.009)
    
def test_record_error():
    collector = MetricsCollector()

    collector.record_error(model="llama-3")
    collector.record_error(model="llama-3")
    collector.record_error(model="qwen-3")

    llama_errors = collector.request_total.labels(
        model="llama-3", status="error"
    )._value.get()

    qwen_errors = collector.request_total.labels(
        model="qwen-3", status="error"
    )._value.get()

    assert llama_errors == 2
    assert qwen_errors == 1
    
import urllib.request


def test_start_server_exposes_metrics():
    collector = MetricsCollector()

    collector.record_request(model="llama-3", status="success")

    server, thread = collector.start_server(port=0)

    try:
        url = f"http://127.0.0.1:{server.server_port}/metrics"

        with urllib.request.urlopen(url) as response:
            body = response.read().decode("utf-8")

        assert response.status == 200
        assert "llm_request_total" in body
        assert 'model="llama-3"' in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
    