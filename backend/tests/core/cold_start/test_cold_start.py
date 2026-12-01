import time

from core.cold_start.manager import WarmPoolEntry, ColdStartConfig, ColdStartManager, TTLPolicy
from core.cold_start.traffic_analyzer import TrafficSignal
from core.serving.mock_engine import MockEngine
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from utils.types import ModelStatus

def test_warm_pool_entry_touch():
    entry = WarmPoolEntry(model_id="llama-3")

    old_last_accessed = entry.last_accessed
    old_access_count = entry.access_count

    time.sleep(0.01)

    entry.touch()

    assert entry.last_accessed > old_last_accessed
    assert entry.access_count == old_access_count + 1


@pytest.mark.asyncio
async def test_ensure_model_ready_warm_hit():
    config = ColdStartConfig(max_models=2)
    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    entry = WarmPoolEntry(model_id="llama-3")
    manager._warm_pool["llama-3"] = entry

    old_last_accessed = entry.last_accessed
    old_access_count = entry.access_count

    result = await manager.ensure_model_ready("llama-3")

    assert result is entry
    assert entry.last_accessed >= old_last_accessed
    assert entry.access_count == old_access_count + 1


def test_ttl_policy_evicts_most_idle_expired_model():
    policy = TTLPolicy(ttl_seconds=60)

    now = time.monotonic()

    entry_a = WarmPoolEntry(model_id="model-a")
    entry_b = WarmPoolEntry(model_id="model-b")
    entry_c = WarmPoolEntry(model_id="model-c")

    # Simulate last access times
    entry_a.last_accessed = now - 10
    entry_b.last_accessed = now - 120
    entry_c.last_accessed = now - 80

    warm_pool = {
        "model-a": entry_a,
        "model-b": entry_b,
        "model-c": entry_c,
    }

    victim = policy.select_victim(warm_pool)

    assert victim == "model-b"
    
def test_ttl_policy_falls_back_to_lru_when_none_expired():
    policy = TTLPolicy(ttl_seconds=60)

    now = time.monotonic()

    entry_a = WarmPoolEntry(model_id="model-a")
    entry_b = WarmPoolEntry(model_id="model-b")
    entry_c = WarmPoolEntry(model_id="model-c")

    entry_a.last_accessed = now - 10
    entry_b.last_accessed = now - 30
    entry_c.last_accessed = now - 20

    warm_pool = {
        "model-a": entry_a,
        "model-b": entry_b,
        "model-c": entry_c,
    }

    victim = policy.select_victim(warm_pool)

    assert victim == "model-b"
    
@pytest.mark.asyncio
async def test_ensure_model_ready_cold_miss():
    config = ColdStartConfig(max_models=2)
    engine = MockEngine()
    engine.load_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    result = await manager.ensure_model_ready("llama-3")

    # Engine should load the model
    engine.load_model.assert_awaited_once_with("llama-3")

    # Model should be added to the warm pool
    assert "llama-3" in manager._warm_pool

    # Returned entry should be the same object stored in the pool
    assert result is manager._warm_pool["llama-3"]

    # Newly loaded model starts with zero accesses
    assert result.access_count == 0
    
@pytest.mark.asyncio
async def test_ensure_model_ready_evicts_lru_when_pool_full():
    config = ColdStartConfig(
        max_models=2,
        eviction_policy="LRU",
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()
    engine.unload_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    # Prepare two models in warm pool
    entry_a = WarmPoolEntry(model_id="model-A")
    entry_b = WarmPoolEntry(model_id="model-B")

    # Model-A was accessed earlier
    entry_a.last_accessed = 100.0
    entry_b.last_accessed = 200.0

    manager._warm_pool["model-A"] = entry_a
    manager._warm_pool["model-B"] = entry_b

    # Request a third model
    result = await manager.ensure_model_ready("model-C")

    # LRU should evict model-A
    engine.unload_model.assert_awaited_once_with("model-A")

    # New model should be loaded
    engine.load_model.assert_awaited_once_with("model-C")

    # Pool should contain B and C
    assert "model-A" not in manager._warm_pool
    assert "model-B" in manager._warm_pool
    assert "model-C" in manager._warm_pool

    assert result is manager._warm_pool["model-C"]
    
@pytest.mark.asyncio
async def test_ensure_model_ready_eviction_lfu():
    config = ColdStartConfig(
        max_models=2,
        eviction_policy="LFU",
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()
    engine.unload_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    # Fill the warm pool
    model_a = WarmPoolEntry(model_id="llama-3")
    model_b = WarmPoolEntry(model_id="qwen-3")

    manager._warm_pool["llama-3"] = model_a
    manager._warm_pool["qwen-3"] = model_b

    # Set access frequencies
    model_a.access_count = 2
    model_b.access_count = 10

    # Request a new model
    result = await manager.ensure_model_ready("mistral")

    # LFU should evict llama-3 (lowest access_count)
    engine.unload_model.assert_awaited_once_with("llama-3")

    assert "llama-3" not in manager._warm_pool
    assert "qwen-3" in manager._warm_pool
    assert "mistral" in manager._warm_pool

    engine.load_model.assert_awaited_once_with("mistral")

    assert result is manager._warm_pool["mistral"]
    assert len(manager._warm_pool) == 2
    
@pytest.mark.asyncio
async def test_ensure_model_ready_eviction_ttl():
    config = ColdStartConfig(
        max_models=2,
        eviction_policy="TTL",
        ttl_seconds=60,
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()
    engine.unload_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    model_a = WarmPoolEntry(model_id="llama-3")
    model_b = WarmPoolEntry(model_id="qwen-3")

    now = time.monotonic()

    # llama-3: expired (idle for 120 seconds)
    model_a.last_accessed = now - 120

    # qwen-3: not expired (idle for 20 seconds)
    model_b.last_accessed = now - 20

    manager._warm_pool["llama-3"] = model_a
    manager._warm_pool["qwen-3"] = model_b

    result = await manager.ensure_model_ready("mistral")

    # TTL should evict the expired model
    engine.unload_model.assert_awaited_once_with("llama-3")

    assert "llama-3" not in manager._warm_pool
    assert "qwen-3" in manager._warm_pool
    assert "mistral" in manager._warm_pool

    engine.load_model.assert_awaited_once_with("mistral")

    assert result is manager._warm_pool["mistral"]
    assert len(manager._warm_pool) == 2
    
@pytest.mark.asyncio
async def test_start_on_demand():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="on_demand",
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    await manager.start()

    engine.load_model.assert_not_awaited()

    assert manager._running is True
    assert manager._task is None
    
@pytest.mark.asyncio
async def test_start_eager():
    config = ColdStartConfig(
        max_models=3,
        loading_strategy="eager",
        initial_models=["llama-3", "qwen-3"],
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()
    engine.unload_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    await manager.start()

    # Both models should be loaded during startup
    assert engine.load_model.await_count == 2

    # Both models should be in warm pool
    assert "llama-3" in manager._warm_pool
    assert "qwen-3" in manager._warm_pool

    assert len(manager._warm_pool) == 2
    assert manager._running is True
    
@pytest.mark.asyncio
async def test_start_eager_respects_max_models():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="eager",
        eviction_policy="LRU",
        initial_models=["llama-3", "qwen-3", "mistral"],
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()
    engine.unload_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    await manager.start()

    assert engine.load_model.await_count == 3
    assert engine.unload_model.await_count == 1

    assert len(manager._warm_pool) == 2
    assert "mistral" in manager._warm_pool
    
@pytest.mark.asyncio
async def test_start_predictive_creates_background_task():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="predictive",
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_predictive_loop():
        started.set()
        await release.wait()

    manager._predictive_loop = mock_predictive_loop

    await manager.start()

    assert manager._running is True
    assert manager._task is not None
    assert not manager._task.done()

    await started.wait()

    # Clean up the background task
    release.set()
    await manager._task
    
@pytest.mark.asyncio
async def test_predictive_loop_prefetches_predicted_models():
    config = ColdStartConfig(
        max_models=3,
        loading_strategy="predictive",
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    manager._warm_pool["llama-3"] = WarmPoolEntry(
        model_id="llama-3"
    )

    manager.traffic_analyzer.predict_next = MagicMock(
        return_value=[
            TrafficSignal(
                model_id="llama-3",
                predicted_qps=10.0,
                confidence=0.9,
                source="historical",
            ),
            TrafficSignal(
                model_id="qwen-3",
                predicted_qps=8.0,
                confidence=0.8,
                source="historical",
            ),
        ]
    )

    manager.prefetch = AsyncMock()

    # Stop the loop after the first iteration
    manager._running = True

    async def stop_after_iteration(*args, **kwargs):
        manager._running = False

    with patch(
        "asyncio.sleep",
        side_effect=stop_after_iteration,
    ):
        await manager._predictive_loop()

    manager.prefetch.assert_awaited_once_with("qwen-3")
    
@pytest.mark.asyncio
async def test_predictive_loop_uses_configured_interval():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="predictive",
        prediction_interval=5.0,
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    manager.traffic_analyzer.predict_next = MagicMock(
        return_value=[]
    )

    manager._running = True

    sleep_mock = AsyncMock(
        side_effect=lambda _: setattr(manager, "_running", False)
    )

    with patch("asyncio.sleep", sleep_mock):
        await manager._predictive_loop()

    sleep_mock.assert_awaited_once_with(5.0)
    
@pytest.mark.asyncio
async def test_predictive_loop_does_not_prefetch_warm_model_repeatedly():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="predictive",
        prediction_interval=1.0,
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    signal = TrafficSignal(
        model_id="qwen-3",
        predicted_qps=8.0,
        confidence=0.8,
        source="historical",
    )

    manager.traffic_analyzer.predict_next = MagicMock(
        return_value=[signal]
    )

    async def mock_prefetch(model_id):
        manager._warm_pool[model_id] = WarmPoolEntry(
            model_id=model_id
        )

    manager.prefetch = AsyncMock(side_effect=mock_prefetch)

    manager._running = True
    sleep_count = 0

    async def mock_sleep(interval):
        nonlocal sleep_count
        sleep_count += 1

        if sleep_count == 2:
            manager._running = False

    with patch("asyncio.sleep", side_effect=mock_sleep):
        await manager._predictive_loop()

    manager.prefetch.assert_awaited_once_with("qwen-3")
    assert sleep_count == 2
    assert "qwen-3" in manager._warm_pool
    
@pytest.mark.asyncio
async def test_stop_predictive_loop():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="predictive",
        prediction_interval=10.0,
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    manager.traffic_analyzer.predict_next = MagicMock(return_value=[])

    await manager.start()

    assert manager._running is True
    assert manager._task is not None
    assert not manager._task.done()

    await manager.stop()

    assert manager._running is False
    assert manager._task is None
    
@pytest.mark.asyncio
async def test_stop_is_idempotent():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="predictive",
        prediction_interval=10.0,
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    manager.traffic_analyzer.predict_next = MagicMock(return_value=[])

    await manager.start()
    await manager.stop()

    # Calling stop again should not raise
    await manager.stop()

    assert manager._running is False
    assert manager._task is None
    
@pytest.mark.asyncio
async def test_stop_on_demand():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="on_demand",
    )

    engine = MockEngine()
    manager = ColdStartManager(config, engine)

    await manager.start()

    assert manager._running is True
    assert manager._task is None

    await manager.stop()

    assert manager._running is False
    assert manager._task is None
    
@pytest.mark.asyncio
async def test_stop_eager():
    config = ColdStartConfig(
        max_models=2,
        loading_strategy="eager",
        initial_models=["llama-3", "qwen-3"],
    )

    engine = MockEngine()
    engine.load_model = AsyncMock()

    manager = ColdStartManager(config, engine)

    await manager.start()

    assert manager._running is True
    assert manager._task is None
    assert len(manager._warm_pool) == 2

    await manager.stop()

    assert manager._running is False
    assert manager._task is None

    # stop should not unload models
    assert len(manager._warm_pool) == 2
    
@pytest.mark.asyncio
async def test_predictive_task_stops():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
        ),
        engine=MockEngine(),
    )

    await manager.start()

    assert manager._running is True
    assert manager._task is not None
    assert manager._task.done() is False

    await manager.stop()

    assert manager._running is False
    assert manager._task is None

@pytest.mark.asyncio
async def test_start_is_idempotent():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
        ),
        engine=MockEngine(),
    )

    await manager.start()
    first_task = manager._task

    await manager.start()

    assert manager._task is first_task

    await manager.stop()
    
@pytest.mark.asyncio
async def test_stop_is_idempotent():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
        ),
        engine=MockEngine(),
    )

    await manager.start()

    await manager.stop()
    await manager.stop()

    assert manager._running is False
    assert manager._task is None
    
@pytest.mark.asyncio
async def test_eager_loading():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="eager",
            initial_models=["llama-3", "qwen-3"],
            max_models=2,
        ),
        engine=MockEngine(),
    )

    await manager.start()

    assert manager._running is True
    assert "llama-3" in manager._warm_pool
    assert "qwen-3" in manager._warm_pool
    assert len(manager._warm_pool) == 2

    await manager.stop()
    
@pytest.mark.asyncio
async def test_eager_loading_respects_max_models():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="eager",
            initial_models=[
                "llama-3",
                "qwen-3",
                "mistral",
            ],
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=MockEngine(),
    )

    await manager.start()

    assert len(manager._warm_pool) == 2
    assert "llama-3" not in manager._warm_pool
    assert "qwen-3" in manager._warm_pool
    assert "mistral" in manager._warm_pool

    await manager.stop()
    
from dataclasses import dataclass

@dataclass
class MockSignal:
    model_id: str
@pytest.mark.asyncio
async def test_predictive_loading_does_not_thrash():
    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=MockEngine(),
    )

    manager.traffic_analyzer.predict_next = lambda: [
        MockSignal("llama-3"),
        MockSignal("qwen-3"),
        MockSignal("mistral"),
    ]

    await manager.start()

    await asyncio.sleep(0.15)

    await manager.stop()

    # Warm Pool should never exceed capacity
    assert len(manager._warm_pool) <= 2
    
class TrackingMockEngine(MockEngine):
    def __init__(self):
        super().__init__()
        self.load_calls = []
        self.unload_calls = []

    async def load_model(self, model_id):
        self.load_calls.append(model_id)
        return await super().load_model(model_id)

    async def unload_model(self, model_id):
        self.unload_calls.append(model_id)
        return await super().unload_model(model_id)
    
class FailOnceMockEngine(TrackingMockEngine):
    def __init__(self):
        super().__init__()
        self.fail_next = True

    async def load_model(self, model_id: str):
        if self.fail_next:
            self.fail_next = False
            self.load_calls.append(model_id)
            raise RuntimeError("Simulated loading failure")

        return await super().load_model(model_id)
    
@pytest.mark.asyncio
async def test_predictive_loading_does_not_thrash():
    engine = TrackingMockEngine()

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=engine,
    )

    manager.traffic_analyzer.predict_next = lambda top_k=2: [
        MockSignal("llama-3"),
        MockSignal("qwen-3"),
        MockSignal("mistral"),
    ][:top_k]

    predictions = manager.traffic_analyzer.predict_next(top_k=2)

    print(
        "predictions:",
        [signal.model_id for signal in predictions],
    )

    await manager.start()
    await asyncio.sleep(10)
    await manager.stop()

    print("load_calls:", engine.load_calls)
    print("unload_calls:", engine.unload_calls)
    print("warm_pool:", list(manager._warm_pool))

    assert len(manager._warm_pool) <= 2

    assert len(engine.load_calls) == len(set(engine.load_calls))
    
@pytest.mark.asyncio
async def test_predictive_loading_adapts_to_new_predictions():
    engine = TrackingMockEngine()

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="predictive",
            prediction_interval=0.05,
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=engine,
    )

    prediction_calls = 0

    def mock_predict_next(top_k=2):
        nonlocal prediction_calls
        prediction_calls += 1

        if prediction_calls == 1:
            predictions = [
                MockSignal("llama-3"),
                MockSignal("qwen-3"),
            ]
        else:
            predictions = [
                MockSignal("qwen-3"),
                MockSignal("mistral"),
            ]

        return predictions[:top_k]

    manager.traffic_analyzer.predict_next = mock_predict_next

    await manager.start()
    await asyncio.sleep(10)
    await manager.stop()

    print("load_calls:", engine.load_calls)
    print("unload_calls:", engine.unload_calls)
    print("warm_pool:", list(manager._warm_pool))

    assert "qwen-3" in manager._warm_pool
    assert "mistral" in manager._warm_pool
    assert "llama-3" not in manager._warm_pool

    assert engine.load_calls.count("llama-3") == 1
    assert engine.load_calls.count("qwen-3") == 1
    assert engine.load_calls.count("mistral") == 1
    
@pytest.mark.asyncio
async def test_concurrent_model_loading_respects_max_pool_size():
    engine = TrackingMockEngine()

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="on_demand",
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=engine,
    )

    # 先加载一个模型，pool 还剩一个位置
    await manager.ensure_model_ready("llama-3")

    # 两个不同模型同时请求加载
    await asyncio.gather(
        manager.ensure_model_ready("qwen-3"),
        manager.ensure_model_ready("mistral"),
    )

    print("load_calls:", engine.load_calls)
    print("unload_calls:", engine.unload_calls)
    print("warm_pool:", list(manager._warm_pool))

    assert len(manager._warm_pool) <= manager.config.max_models
    
@pytest.mark.asyncio
async def test_concurrent_load_and_unload_same_model():
    engine = TrackingMockEngine()

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="on_demand",
            max_models=2,
        ),
        engine=engine,
    )

    await asyncio.gather(
        manager.ensure_model_ready("llama-3"),
        manager.unload_model("llama-3"),
    )

    pool_contains_model = "llama-3" in manager._warm_pool
    engine_contains_model = "llama-3" in engine._models

    print("warm_pool:", list(manager._warm_pool))
    print("engine_models:", list(engine._models))
    print("load_calls:", engine.load_calls)
    print("unload_calls:", engine.unload_calls)

    assert pool_contains_model == engine_contains_model
    
@pytest.mark.asyncio
async def test_cold_start_retries_after_loading_failure():
    engine = FailOnceMockEngine()

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="on_demand",
            max_models=2,
        ),
        engine=engine,
    )

    # First attempt: loading fails
    with pytest.raises(RuntimeError, match="Simulated loading failure"):
        await manager.ensure_model_ready("llama-3")

    # Failed model must not enter either registry
    assert "llama-3" not in manager._warm_pool
    assert "llama-3" not in engine._models

    # Second attempt: loading succeeds
    entry = await manager.ensure_model_ready("llama-3")

    assert entry.model_id == "llama-3"
    assert "llama-3" in manager._warm_pool
    assert "llama-3" in engine._models
    assert engine._models["llama-3"].status == ModelStatus.READY

    assert engine.load_calls.count("llama-3") == 2
    
class FailSpecificModelEngine(TrackingMockEngine):
    def __init__(self, fail_model_id: str):
        super().__init__()
        self.fail_model_id = fail_model_id

    async def load_model(self, model_id: str):
        if model_id == self.fail_model_id:
            self.load_calls.append(model_id)
            raise RuntimeError("Simulated loading failure")

        return await super().load_model(model_id)
    
@pytest.mark.asyncio
async def test_eviction_then_loading_failure_keeps_registry_consistent():
    engine = FailSpecificModelEngine("mistral")

    manager = ColdStartManager(
        config=ColdStartConfig(
            loading_strategy="on_demand",
            max_models=2,
            eviction_policy="LRU",
        ),
        engine=engine,
    )

    # Fill the warm pool
    await manager.ensure_model_ready("llama-3")
    await manager.ensure_model_ready("qwen-3")

    assert set(manager._warm_pool) == {"llama-3", "qwen-3"}

    # Loading mistral should evict llama-3, then fail
    with pytest.raises(RuntimeError, match="Simulated loading failure"):
        await manager.ensure_model_ready("mistral")

    print("warm_pool:", list(manager._warm_pool))
    print("engine_models:", list(engine._models))
    print("unload_calls:", engine.unload_calls)

    # The evicted model should be removed from both registries
    assert "llama-3" not in manager._warm_pool
    assert "llama-3" not in engine._models

    # qwen-3 should remain in both registries
    assert "qwen-3" in manager._warm_pool
    assert "qwen-3" in engine._models

    # Failed model should exist in neither registry
    assert "mistral" not in manager._warm_pool
    assert "mistral" not in engine._models

    # Pool and engine should contain the same model IDs
    assert set(manager._warm_pool) == set(engine._models)