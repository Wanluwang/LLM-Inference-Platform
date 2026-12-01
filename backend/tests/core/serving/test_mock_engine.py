import pytest

from core.serving.mock_engine import MockEngine
from core.serving.kv_cache import KVCacheManager
from utils.types import CompletionRequest

@pytest.mark.asyncio
async def test_generate_cache_miss_stores_prompt():
    kv_cache = KVCacheManager(block_size=64)

    engine = MockEngine({
        "kv_cache": kv_cache,
        "latency_mean": 0,
        "latency_std": 0,
    })

    await engine.initialize()
    await engine.load_model("test-model")

    # Create a prompt with exactly 64 whitespace-separated tokens
    prompt = " ".join(f"token{i}" for i in range(64))

    request = CompletionRequest(
        model="test-model",
        prompt=prompt,
    )

    response = await engine.generate(request)

    stats = kv_cache.get_stats()

    # First request should be a cache miss
    assert stats.total_lookups == 1
    assert stats.cache_hits == 0

    # The full 64-token block should be stored
    assert stats.total_tokens == 64

    assert response.usage.prompt_tokens == 64
    
@pytest.mark.asyncio
async def test_generate_cache_hit_on_repeated_prompt():
    kv_cache = KVCacheManager(block_size=64)

    engine = MockEngine({
        "kv_cache": kv_cache,
        "latency_mean": 0,
        "latency_std": 0,
    })

    await engine.initialize()
    await engine.load_model("test-model")

    prompt = " ".join(f"token{i}" for i in range(64))

    request = CompletionRequest(
        model="test-model",
        prompt=prompt,
    )

    # First request: Cache Miss, then Store
    await engine.generate(request)

    # Second request: same prompt, should hit cache
    response = await engine.generate(request)

    stats = kv_cache.get_stats()

    assert stats.total_lookups == 2
    assert stats.cache_hits == 1
    assert stats.hit_rate == pytest.approx(0.5)
    
@pytest.mark.asyncio
async def test_load_model_failure_cleans_registry():
    engine = MockEngine()

    async def failing_sleep(*args, **kwargs):
        raise RuntimeError("Simulated loading failure")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "core.serving.mock_engine.asyncio.sleep",
        failing_sleep,
    )

    try:
        with pytest.raises(RuntimeError, match="Simulated loading failure"):
            await engine.load_model("llama-3")

        assert "llama-3" not in engine._models

    finally:
        monkeypatch.undo()
import asyncio
from utils.types import ModelStatus     
@pytest.mark.asyncio
async def test_load_model_cancellation_cleans_registry():
    engine = MockEngine()

    started = asyncio.Event()

    async def blocking_sleep(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "core.serving.mock_engine.asyncio.sleep",
        blocking_sleep,
    )

    try:
        task = asyncio.create_task(
            engine.load_model("llama-3")
        )

        await started.wait()

        assert "llama-3" in engine._models
        assert engine._models["llama-3"].status == ModelStatus.LOADING

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert "llama-3" not in engine._models

    finally:
        monkeypatch.undo()