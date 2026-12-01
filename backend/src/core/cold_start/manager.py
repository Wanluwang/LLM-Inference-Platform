import time
from typing import Literal
from dataclasses import dataclass, field
from core.cold_start.traffic_analyzer import TrafficAnalyzer
from abc import ABC, abstractmethod
import asyncio

@dataclass
class WarmPoolEntry:
    model_id: str

    loaded_at: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)
    access_count: int = 0

    def touch(self) -> None:
        self.last_accessed = time.monotonic()
        self.access_count += 1

class EvictionPolicy(ABC):

    @abstractmethod
    def select_victim(
        self,
        warm_pool: dict[str, WarmPoolEntry],
    ) -> str:
        pass
    
class LRUPolicy(EvictionPolicy):

    def select_victim(
        self,
        warm_pool: dict[str, WarmPoolEntry],
    ) -> str:
        return min(
            warm_pool,
            key=lambda model_id: warm_pool[model_id].last_accessed,
        )
class LFUPolicy(EvictionPolicy):

    def select_victim(
        self,
        warm_pool: dict[str, WarmPoolEntry],
    ) -> str:
        return min(
            warm_pool,
            key=lambda model_id: warm_pool[model_id].access_count,
        )

class TTLPolicy(EvictionPolicy):
    def __init__(self, ttl_seconds: float):
        self.ttl_seconds = ttl_seconds

    def select_victim(
        self,
        warm_pool: dict[str, WarmPoolEntry],
    ) -> str:
        if not warm_pool:
            raise ValueError("warm pool is empty")
        now = time.monotonic()

        expired_models = {
            model_id: entry
            for model_id, entry in warm_pool.items()
            if now - entry.last_accessed >= self.ttl_seconds
        }

        if expired_models:
            return max(
                expired_models,
                key=lambda model_id: (
                    now - expired_models[model_id].last_accessed
                ),
            )

        # No expired models: fall back to LRU
        return min(
            warm_pool,
            key=lambda model_id: warm_pool[model_id].last_accessed,
        )
@dataclass
class ColdStartConfig:
    max_models: int = 2

    loading_strategy: Literal[
        "on_demand",
        "eager",
        "predictive",
    ] = "on_demand"

    eviction_policy: Literal[
        "LRU",
        "LFU",
        "TTL",
    ] = "LRU"

    ttl_seconds: float = 300.0
    prediction_interval: float = 1.0

    initial_models: list[str] = field(default_factory=list)
    
class ColdStartManager:
    def __init__(
        self,
        config: ColdStartConfig,
        engine,
    ):
        self.config = config
        self.engine = engine

        self._warm_pool: dict[str, WarmPoolEntry] = {}

        self.eviction_policy = self._create_eviction_policy()
        self.traffic_analyzer = TrafficAnalyzer()
        self._running = False
        self._task = None
        self._pool_lock = asyncio.Lock()

    def _create_eviction_policy(self) -> EvictionPolicy:
        if self.config.eviction_policy == "LRU":
            return LRUPolicy()

        if self.config.eviction_policy == "LFU":
            return LFUPolicy()

        if self.config.eviction_policy == "TTL":
            return TTLPolicy(self.config.ttl_seconds)

        raise ValueError(
            f"Unsupported eviction policy: {self.config.eviction_policy}"
        )

    async def ensure_model_ready(
        self,
        model_id: str,
    ) -> WarmPoolEntry:
            # 2. Pool-wide lock: protect pool capacity and mutations
            async with self._pool_lock:

                # Warm Hit
                if model_id in self._warm_pool:
                    entry = self._warm_pool[model_id]
                    entry.touch()
                    return entry

                # Pool is full -> evict a model
                if len(self._warm_pool) >= self.config.max_models:
                    await self._evict_model()

                # Load model
                await self.engine.load_model(model_id)

                # Add model to warm pool
                entry = WarmPoolEntry(model_id=model_id)
                self._warm_pool[model_id] = entry

                return entry
    
    async def prefetch(self, model_id: str):
        return await self.ensure_model_ready(model_id)

    async def _evict_model(self) -> str:
        victim_id = self.eviction_policy.select_victim(
            self._warm_pool
        )

        await self.engine.unload_model(victim_id)
        del self._warm_pool[victim_id]

        return victim_id
    
    async def start(self) -> None:
        if self._running:
            return

        self._running = True

        if self.config.loading_strategy == "on_demand":
            return
        # Eager: preload all configured models
        if self.config.loading_strategy == "eager":
            for model_id in self.config.initial_models:
                await self.prefetch(model_id)
            return
        # Predictive
        if self.config.loading_strategy == "predictive":
            self._task = asyncio.create_task(
                self._predictive_loop()
            )
            
    async def _predictive_loop(self) -> None:
        while self._running:
            signals = self.traffic_analyzer.predict_next(top_k=self.config.max_models)

            for signal in signals:
                model_id = signal.model_id

                if model_id in self._warm_pool:
                    continue

                await self.prefetch(model_id)

            await asyncio.sleep(self.config.prediction_interval)
            
    async def stop(self) -> None:
        self._running = False

        if self._task is not None:
            self._task.cancel()

            try:
                await self._task
            except asyncio.CancelledError:
                pass

            self._task = None
            
    async def unload_model(self, model_id: str) -> bool:
        async with self._pool_lock:

            entry = self._warm_pool.get(model_id)

            if entry is None:
                return False

            await self.engine.unload_model(model_id)

            del self._warm_pool[model_id]

            return True
    
    def get_pool_stats(self) -> dict:
        now = time.monotonic()

        models = []

        for model_id, entry in self._warm_pool.items():
            models.append({
                "model_id": model_id,
                "loaded_at": entry.loaded_at,
                "last_accessed": entry.last_accessed,
                "access_count": entry.access_count,
                "idle_seconds": round(
                    now - entry.last_accessed,
                    2,
                ),
                "warm_duration_seconds": round(
                    now - entry.loaded_at,
                    2,
                ),
            })

        return {
            "total_models": len(self._warm_pool),
            "max_models": self.config.max_models,
            "loading_strategy": self.config.loading_strategy,
            "eviction_policy": self.config.eviction_policy,
            "models": models,
        }
        
    def get_status(self) -> dict:
        return {
            "running": self._running,
            "loading_strategy": self.config.loading_strategy,
            "eviction_policy": self.config.eviction_policy,
            "max_models": self.config.max_models,
            "ttl_seconds": self.config.ttl_seconds,
            "prediction_interval": self.config.prediction_interval,
            "initial_models": self.config.initial_models,
            "predictive_task_running": (
                self._task is not None
                and not self._task.done()
            ),
        }