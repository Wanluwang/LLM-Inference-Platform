from dataclasses import dataclass, field
import math

@dataclass
class EndpointState:
    latencies: list[float] = field(default_factory=list)

    @property
    def avg_latency(self) -> float:
        if not self.latencies:
            return 0.0

        return sum(self.latencies) / len(self.latencies)

    def record_latency(self, ms: float) -> None:
        self.latencies.append(ms)

        if len(self.latencies) > 1000:
            self.latencies.pop(0)
        
    @property
    def p95_latency(self) -> float:
        if not self.latencies:
            return 0.0

        sorted_latencies = sorted(self.latencies)
        index = math.ceil(0.95 * len(sorted_latencies)) - 1

        return sorted_latencies[index]
    
@dataclass
class RouteDecision:
    model_id: str
    endpoint: str
    strategy: str
    score: float | None = None
    

class ModelRouter:
    def __init__(self, strategy: str = "round_robin"):
        self.strategy = strategy
        self.endpoints: dict[str, dict] = {}
        self._round_robin_index = 0

    def register_endpoint(
        self,
        model_id: str,
        endpoint: str,
        cost_per_1k: float,
        quality_score: float,
    ) -> None:
        self.endpoints[model_id] = {
            "endpoint": endpoint,
            "cost_per_1k": cost_per_1k,
            "quality_score": quality_score,
            "state": EndpointState(),
            "active_requests": 0,
        }
        
    def route(self, request) -> RouteDecision:
        if not self.endpoints:
            raise ValueError("No endpoints registered")

        if self.strategy == "round_robin":
            return self._route_round_robin()
        
        if self.strategy == "latency_aware":
            return self._route_latency_aware()
        
        if self.strategy == "cost_optimized":
            return self._route_cost_optimized()
        if self.strategy == "adaptive":
            return self._route_adaptive()

        raise ValueError(f"Unsupported routing strategy: {self.strategy}")
    
    def _route_round_robin(self) -> RouteDecision:
        model_ids = list(self.endpoints.keys())

        model_id = model_ids[
            self._round_robin_index % len(model_ids)
        ]

        self._round_robin_index += 1

        endpoint_info = self.endpoints[model_id]

        return RouteDecision(
            model_id=model_id,
            endpoint=endpoint_info["endpoint"],
            strategy="round_robin",
            score=None,
        )
        
    def _route_latency_aware(self) -> RouteDecision:
        available_models = {
            model_id: info
            for model_id, info in self.endpoints.items()
            if info["state"].latencies
        }

        if not available_models:
            raise ValueError("No endpoints have latency history")

        model_id = min(
            available_models,
            key=lambda model_id: available_models[model_id]["state"].p95_latency,
        )

        endpoint_info = available_models[model_id]

        return RouteDecision(
            model_id=model_id,
            endpoint=endpoint_info["endpoint"],
            strategy="latency_aware",
            score=None,
        )
        
    def _route_cost_optimized(self) -> RouteDecision:
        model_id = min(
            self.endpoints,
            key=lambda model_id: self.endpoints[model_id]["cost_per_1k"],
        )

        endpoint_info = self.endpoints[model_id]

        return RouteDecision(
            model_id=model_id,
            endpoint=endpoint_info["endpoint"],
            strategy="cost_optimized",
            score=None,
        )
        
    def _route_adaptive(self) -> RouteDecision:
        max_latency = max(
            info["state"].p95_latency
            for info in self.endpoints.values()
        )
        min_latency = min(
            info["state"].p95_latency
            for info in self.endpoints.values()
        )

        max_cost = max(
            info["cost_per_1k"]
            for info in self.endpoints.values()
        )
        min_cost = min(
            info["cost_per_1k"]
            for info in self.endpoints.values()
        )

        max_active_requests = max(
            info["active_requests"]
            for info in self.endpoints.values()
        )

        scores = {}

        for model_id, info in self.endpoints.items():
            latency = info["state"].p95_latency
            cost = info["cost_per_1k"]
            quality = info["quality_score"]
            active_requests = info["active_requests"]

            # Normalize latency: lower latency -> higher score
            if max_latency == min_latency:
                latency_score = 1.0
            else:
                latency_score = (
                    (max_latency - latency)
                    / (max_latency - min_latency)
                )

            # Normalize cost: lower cost -> higher score
            if max_cost == min_cost:
                cost_score = 1.0
            else:
                cost_score = (
                    (max_cost - cost)
                    / (max_cost - min_cost)
                )

            # Normalize load penalty
            load_penalty = (
                0.2 * active_requests / max(1, max_active_requests)
            )

            # Adaptive score
            score = (
                0.4 * latency_score
                + 0.3 * cost_score
                + 0.3 * quality
                - load_penalty
            )

            scores[model_id] = score

        model_id = max(scores, key=scores.get)
        endpoint_info = self.endpoints[model_id]

        return RouteDecision(
            model_id=model_id,
            endpoint=endpoint_info["endpoint"],
            strategy="adaptive",
            score=scores[model_id],
        )
        
    def start_request(self, model_id: str) -> None:
        if model_id not in self.endpoints:
            raise ValueError(f"Unknown model: {model_id}")

        self.endpoints[model_id]["active_requests"] += 1
        
    def finish_request(self, model_id: str, latency_ms: float) -> None:
        if model_id not in self.endpoints:
            raise ValueError(f"Unknown model: {model_id}")

        endpoint_info = self.endpoints[model_id]

        if endpoint_info["active_requests"] <= 0:
            raise ValueError(f"No active requests for model: {model_id}")

        endpoint_info["active_requests"] -= 1
        endpoint_info["state"].record_latency(latency_ms)
    
    def get_stats(self) -> dict:
        models = {}

        for model_id, info in self.endpoints.items():
            state = info["state"]

            models[model_id] = {
                "endpoint": info["endpoint"],
                "active_requests": info["active_requests"],
                "cost_per_1k": info["cost_per_1k"],
                "quality_score": info["quality_score"],
                "p95_latency": state.p95_latency,
            }

        return {
            "strategy": self.strategy,
            "total_models": len(self.endpoints),
            "total_active_requests": sum(
                info["active_requests"]
                for info in self.endpoints.values()
            ),
            "models": models,
        }