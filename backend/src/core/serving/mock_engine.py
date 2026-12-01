import structlog

from core.serving.base_engine import BaseEngine
from utils.types import ModelInfo, ModelStatus, CompletionRequest, CompletionResponse, TokenUsage, StreamChunk
import asyncio
import random
import time
from collections.abc import AsyncIterator

logger = structlog.get_logger(__name__)

class MockEngine(BaseEngine):
    def __init__(self, config: dict | None = None):
        config = config or {}

        self.latency_mean = config.get("latency_mean", 25.0)
        self.latency_std = config.get("latency_std", 10.0)
        self.kv_cache = config.get("kv_cache")

        self._models: dict[str, ModelInfo] = {}

        self.MOCK_RESPONSES = [
            "Hello! This is a mock response from the inference engine.",
            "The model is running successfully and generated this response.",
            "Mock inference completed. The system is operating normally.",
        ]
        
    async def initialize(self) -> None:
        logger.info("mock_engine_initialized")
        
    async def load_model(self, model_id: str) -> ModelInfo:
        if model_id in self._models:
            raise ValueError(f"Model '{model_id}' already exists")

        model_info = ModelInfo(
            model_id=model_id,
            status=ModelStatus.LOADING,
        )

        self._models[model_id] = model_info

        logger.info(
            "model_loading_started",
            model_id=model_id,
        )

        try:
            await asyncio.sleep(random.uniform(0.5, 2.0))

            model_info.mark_ready()

            logger.info(
                "model_loading_completed",
                model_id=model_id,
                status=model_info.status.value,
            )

            return model_info

        except asyncio.CancelledError:
            self._models.pop(model_id, None)

            logger.warning(
                "model_loading_cancelled",
                model_id=model_id,
            )

            raise

        except Exception:
            model_info.status = ModelStatus.ERROR
            self._models.pop(model_id, None)

            logger.exception(
                "model_loading_failed",
                model_id=model_id,
            )

            raise
             
    async def unload_model(self, model_id: str) -> None:
        model_info = self._models.pop(model_id, None)

        if model_info is None:
            logger.warning(
                "model_unload_skipped",
                model_id=model_id,
                reason="model_not_found",
            )
            return

        logger.info(
            "model_unloaded",
            model_id=model_id,
        )
        
    async def generate(
        self,
        request: CompletionRequest,
    ) -> CompletionResponse:
        # 1. Validate model
        model_info = self._models.get(request.model)

        if model_info is None:
            raise ValueError(f"Model '{request.model}' is not loaded")

        if model_info.status != ModelStatus.READY:
            raise RuntimeError(
                f"Model '{request.model}' is not ready"
            )

        # 2. Build prompt text
        if request.messages:
            prompt_text = " ".join(
                message.get("content", "")
                for message in request.messages
            )
        else:
            prompt_text = request.prompt or ""
        # 3. KV Cache Lookup
        cached_tokens = 0

        if self.kv_cache and prompt_text:
            prefix_match = self.kv_cache.lookup_longest_prefix(
                prompt_text
            )
            cached_tokens = prefix_match.cached_tokens

        # 4. Generate mock text
        text = random.choice(self.MOCK_RESPONSES)

        # 5. Simulate inference latency
        latency_ms = max(
            0.0,
            random.gauss(
                self.latency_mean,
                self.latency_std,
            ),
        )

        await asyncio.sleep(latency_ms / 1000)

        # 6. Estimate token usage
        prompt_tokens = len(prompt_text.split())
        completion_tokens = len(text.split())

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        # 6. KV Cache Store
        if self.kv_cache and prompt_text:
            self.kv_cache.store_prefixes(
                prompt_text,
                cached_tokens=cached_tokens,
            )

        # 7. Update model metrics
        model_info.record_request(latency_ms)

        logger.info(
            "mock_inference_completed",
            model_id=request.model,
            request_id=request.request_id,
            latency_ms=round(latency_ms, 2),
            cached_tokens=cached_tokens,
            total_tokens=usage.total_tokens,
        )

        # 8. Return response
        return CompletionResponse(
            text=text,
            request_id=request.request_id,
            usage=usage,
            latency_ms=latency_ms,
        )
        
        
    async def generate_stream(
        self,
        request: CompletionRequest,
    ) -> AsyncIterator[StreamChunk]:

        # 1. Validate model
        model_info = self._models.get(request.model)

        if model_info is None:
            raise ValueError(f"Model '{request.model}' is not loaded")

        if model_info.status != ModelStatus.READY:
            raise RuntimeError(
                f"Model '{request.model}' is not ready"
            )

        # 2. Build prompt text
        if request.messages:
            prompt_text = " ".join(
                message.get("content", "")
                for message in request.messages
            )
        else:
            prompt_text = request.prompt or ""
            
        # 3. KV Cache Lookup
        cached_tokens = 0

        if self.kv_cache and prompt_text:
            prefix_match = self.kv_cache.lookup_longest_prefix(
                prompt_text
            )
            cached_tokens = prefix_match.cached_tokens

        # 3. Generate mock text
        text = random.choice(self.MOCK_RESPONSES)

        # 4. Split text into words
        tokens = text.split()

        logger.info(
            "mock_stream_started",
            model_id=request.model,
            request_id=request.request_id,
            cached_tokens=cached_tokens,
        )

        start_time = time.monotonic()

        # 5. Yield chunks one by one
        for i, token in enumerate(tokens):

            # Preserve spaces between chunks
            chunk_text = token if i == 0 else f" {token}"

            # Simulate token generation delay (5-20 ms)
            await asyncio.sleep(random.uniform(0.005, 0.02))

            # Mark the final chunk
            finish_reason = "stop" if i == len(tokens) - 1 else None

            yield StreamChunk(
                text=chunk_text,
                finish_reason=finish_reason,
                request_id=request.request_id,
            )

        # 6. Record total streaming latency
        latency_ms = (time.monotonic() - start_time) * 1000

        # 7. KV Cache Store
        if self.kv_cache and prompt_text:
            self.kv_cache.store_prefixes(
                prompt_text,
                cached_tokens=cached_tokens,
            )

        # 8. Update model metrics
        model_info.record_request(latency_ms)

        logger.info(
            "mock_stream_completed",
            model_id=request.model,
            request_id=request.request_id,
            latency_ms=round(latency_ms, 2),
            cached_tokens=cached_tokens,
            chunks=len(tokens),
        )
        
    async def health_check(self):
        return True
    
    async def shutdown(self) -> None:
        logger.info(
            "mock_engine_shutdown_started",
            loaded_models=len(self._models),
        )

        self._models.clear()

        logger.info("mock_engine_shutdown_completed")
        