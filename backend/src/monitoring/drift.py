from collections import deque
import statistics

class DriftDetector:
    def __init__(
        self,
        window_size: int = 1000,
        z_threshold: float = 3.0,
    ):
        self.window_size = window_size
        self.z_threshold = z_threshold

        self.windows = {
            "latency_ms": deque(maxlen=window_size),
            "prompt_tokens": deque(maxlen=window_size),
            "completion_tokens": deque(maxlen=window_size),
        }
        
    def observe_request(
        self,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
    ):
        self.windows["latency_ms"].append(latency_ms)
        self.windows["prompt_tokens"].append(prompt_tokens)
        self.windows["completion_tokens"].append(completion_tokens)
        
    def calculate_z_score(self, metric: str, current: float) -> float:
        values = self.windows[metric]

        if len(values) < 2:
            return 0.0

        mean = statistics.mean(values)
        std = statistics.pstdev(values)

        if std == 0:
            return 0.0

        return (current - mean) / std
    
    def _calculate_metric_stats(self, metric: str) -> dict:
        values = self.windows[metric]

        if len(values) < 2:
            return {
                "current": values[-1] if values else None,
                "mean": None,
                "std": None,
                "z_score": None,
                "is_drift": False,
            }

        historical_values = list(values)[:-1]
        current = values[-1]

        mean = statistics.mean(historical_values)
        std = statistics.pstdev(historical_values)

        z_score = (
            (current - mean) / std
            if std > 0
            else 0.0
        )

        return {
            "current": current,
            "mean": mean,
            "std": std,
            "z_score": z_score,
            "is_drift": abs(z_score) > self.z_threshold,
        }
    
    def check_drift(self) -> dict:
        return {
            metric: self._calculate_metric_stats(metric)["is_drift"]
            for metric in self.windows
        }
    
    def get_report(self) -> dict:
        return {
            metric: self._calculate_metric_stats(metric)
            for metric in self.windows
        }