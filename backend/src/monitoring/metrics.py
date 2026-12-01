from prometheus_client import Counter, Histogram, Gauge, Summary
from prometheus_client import CollectorRegistry
from prometheus_client import start_http_server
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

class MetricsCollector:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.request_total = Counter(
            "llm_request_total",
            "Total requests",
            ["model", "status"],
            registry=self.registry,
        )

        self.request_duration = Histogram(
            "llm_request_duration_seconds",
            "Request duration",
            ["model", "engine"],
            buckets=[0.01, 0.05, 0.1, 0.5, 1, 5],
            registry=self.registry,
        )

        self.tokens_generated = Counter(
            "llm_tokens_generated_total",
            "Tokens",
            registry=self.registry,
        )

        self.gpu_utilization = Gauge(
            "llm_gpu_utilization_percent",
            "GPU %",
            registry=self.registry,
        )

        self.kv_cache_hit_rate = Gauge(
            "llm_kv_cache_hit_rate",
            "KV-Cache hit rate",
            registry=self.registry,
        )

        self.active_requests = Gauge(
            "llm_active_requests",
            "Active",
            ["model"],
            registry=self.registry,
        )

        self.cost_per_request = Summary(
            "llm_cost_per_request_usd",
            "Cost USD",
            registry=self.registry,
        )
        
    def record_request(self, model: str, status: str):
        self.request_total.labels(
            model=model,
            status=status,
        ).inc()
        
    def record_request_duration(
        self,
        model: str,
        engine: str,
        duration: float,
    ):
        self.request_duration.labels(
            model=model,
            engine=engine,
        ).observe(duration)
        
    def record_tokens(self, count: int):
        self.tokens_generated.inc(count)
        
    def set_gpu_utilization(self, percent: float):
        self.gpu_utilization.set(percent)
        
    def set_kv_cache_hit_rate(self, hit_rate: float):
        self.kv_cache_hit_rate.set(hit_rate)
        
    def set_active_requests(self, model: str, count: int):
        self.active_requests.labels(model=model).set(count)
        
    def record_cost(self, cost_usd: float):
        self.cost_per_request.observe(cost_usd)
        
    def record_error(self, model: str):
        self.record_request(model=model, status="error")
        
    def start_server(self, port: int = 8000):
        return start_http_server(
            port=port,
            registry=self.registry,
        )
    def export_metrics(self) -> bytes:
        return generate_latest(self.registry)