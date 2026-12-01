
from dataclasses import dataclass, field
import time
@dataclass
class TrafficSignal:
    model_id: str
    predicted_qps: float
    confidence: float
    source: str
    timestamp: float = field(default_factory=time.time)

class TrafficAnalyzer:
    def __init__(self, alpha: float = 0.3):
        self._alpha = alpha
        self._ema_qps: dict[str, float] = {}
        self._last_ts: dict[str, float] = {}
    
    def record_request(self, model_id: str) -> None:
        now = time.time()
        last = self._last_ts.get(model_id, now)
        elapsed = max(now - last, 1.0)
        instant_qps = 1.0 / elapsed
        prev = self._ema_qps.get(model_id, instant_qps)
        self._ema_qps[model_id] = (1 - self._alpha) * prev + self._alpha * instant_qps
        self._last_ts[model_id] = now
    
    def predict_next(self, top_k: int = 2) -> list[TrafficSignal]:
        sorted_models = sorted(self._ema_qps.items(), key=lambda x: -x[1])
        return [
            TrafficSignal(
                model_id=m,
                predicted_qps=qps,
                confidence=min(qps / 10.0, 1.0),
                source="historical",
            )
            for m, qps in sorted_models[:top_k]
        ]