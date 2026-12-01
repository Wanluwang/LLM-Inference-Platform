import time
from fastapi import APIRouter, HTTPException, Request
import json
from fastapi.responses import StreamingResponse
from utils.types import CompletionRequest
from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST


router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "healthy"}


@router.get("/health/live")
async def health_live():
    return {"status": "alive"}


@router.get("/health/ready")
async def health_ready(request: Request):
    services = request.app.state.services
    engine = services["engine"]

    is_healthy = await engine.health_check()

    if not is_healthy:
        raise HTTPException(
            status_code=503,
            detail="Inference engine is not ready",
        )

    return {"status": "ready"}


@router.post("/v1/completions")
async def create_completion(
    completion_request: CompletionRequest,
    request: Request,
):
    services = request.app.state.services

    cold_start = services["cold_start"]
    model_router = services["router"]
    batch_scheduler = services["batch_scheduler"]
    metrics = services["metrics"]
    drift_detector = services["drift_detector"]
    request_started = False
    start_time = time.perf_counter()

    try:
        # 1. Route: select the model
        if completion_request.model is None or completion_request.model == "auto":
            decision = model_router.route(completion_request)
            model_id = decision.model_id
        else:
            model_id = completion_request.model

        await cold_start.ensure_model_ready(model_id)

        # 3. Track request load
        model_router.start_request(model_id)
        request_started = True

        # 4. Inference
        # Use a copy so the original request is not modified.
        inference_request = completion_request.model_copy(
            update={"model": model_id}
        )

        response = await batch_scheduler.enqueue(inference_request)

        # 5. Record latency
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # 6. Record successful request
        metrics.record_request(model_id, "success")
        metrics.record_request_duration(
            model_id,
            "mock",
            latency_ms /1000,
        )

        # 7. Drift detection
        drift_detector.observe_request(
            latency_ms=latency_ms,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )

        # 8. Return response
        return response

    except Exception as exc:
        # Record failed request
        metrics.record_error(model_id)

        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(exc)}",
        ) from exc

    finally:
        # 9. Always release router load
        if request_started:
            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            model_router.finish_request(
                model_id,
                latency_ms,
            )
            
@router.get("/v1/models")
async def list_models(request: Request):
    services = request.app.state.services
    engine = services["engine"]

    models = engine.get_loaded_models()

    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "status": model_info.status.value,
            }
            for model_id, model_info in models.items()
        ],
    }
    
@router.post("/v1/models/{model_id}/load")
async def load_model(model_id: str, request: Request):
    services = request.app.state.services

    cold_start = services["cold_start"]
    engine = services["engine"]

    try:
        # 1. Ensure model is loaded and ready
        await cold_start.ensure_model_ready(model_id)

        # 2. Get model information from Engine
        model_info = engine.get_loaded_models()[model_id]

        # 3. Return model status
        return {
            "id": model_id,
            "object": "model",
            "status": model_info.status.value,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model '{model_id}': {str(exc)}",
        ) from exc
        
@router.delete("/v1/models/{model_id}")
async def unload_model(model_id: str, request: Request):
    services = request.app.state.services

    cold_start = services["cold_start"]

    try:
        unloaded = await cold_start.unload_model(model_id)

        if not unloaded:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_id}' is not loaded",
            )

        return {
            "id": model_id,
            "object": "model",
            "status": "unloaded",
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to unload model '{model_id}': {str(exc)}",
        ) from exc
        
@router.post("/v1/completions/stream")
async def create_completion_stream(
    completion_request: CompletionRequest,
    request: Request,
):
    services = request.app.state.services

    cold_start = services["cold_start"]
    model_router = services["router"]
    engine = services["engine"]
    metrics = services["metrics"]
    drift_detector = services["drift_detector"]

    request_started = False
    start_time = time.perf_counter()

    try:
        # 1. Route: select model
        if (
            completion_request.model is None
            or completion_request.model == "auto"
        ):
            decision = model_router.route(completion_request)
            model_id = decision.model_id
        else:
            model_id = completion_request.model

        # 2. Ensure model is ready
        await cold_start.ensure_model_ready(model_id)

        # 3. Track request load
        model_router.start_request(model_id)
        request_started = True

        # 4. Update request model
        inference_request = completion_request.model_copy(
            update={"model": model_id}
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Streaming inference failed: {str(exc)}",
        ) from exc

    async def event_generator():
        try:
            # 5. Generate streaming chunks
            async for chunk in engine.generate_stream(inference_request):
                yield (
                    f"data: {json.dumps(chunk.model_dump())}\n\n"
                )

            # 6. Record metrics
            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            metrics.record_request(model_id, "success")
            metrics.record_request_duration(
                model_id,
                "mock",
                latency_ms /1000,
            )

            # 7. Drift detection
            # Streaming currently does not return TokenUsage,
            # so use a simple token approximation.
            prompt_tokens = (
                len(inference_request.prompt.split())
                if inference_request.prompt
                else 0
            )

            drift_detector.observe_request(
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
            )

            # 8. Send SSE termination marker
            yield "data: [DONE]\n\n"

        except Exception as exc:
            metrics.record_error(model_id)

            error_data = {
                "error": {
                    "message": str(exc),
                    "type": "inference_error",
                }
            }

            yield f"data: {json.dumps(error_data)}\n\n"

        finally:
            # 9. Release router load
            if request_started:
                model_router.finish_request(
                    model_id,
                    (time.perf_counter() - start_time) * 1000,
                )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    
@router.post("/v1/chat/completions")
async def create_chat_completion(
    completion_request: CompletionRequest,
    request: Request,
):
    if not completion_request.messages:
        raise HTTPException(
            status_code=400,
            detail="messages is required",
        )

    return await create_completion(
        completion_request,
        request,
    )
    
@router.post("/v1/chat/completions/stream")
async def create_chat_completion_stream(
    completion_request: CompletionRequest,
    request: Request,
):
    if not completion_request.messages:
        raise HTTPException(
            status_code=400,
            detail="messages is required",
        )

    return await create_completion_stream(
        completion_request,
        request,
    )
    
@router.get("/metrics")
async def get_metrics(request: Request):
    services = request.app.state.services
    metrics = services["metrics"]

    return Response(
        content=metrics.export_metrics(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST,
        },
    )
    
@router.get("/v1/routing/stats")
async def get_routing_stats(request: Request):
    services = request.app.state.services
    model_router = services["router"]

    return model_router.get_stats()

@router.get("/v1/batch/stats")
async def get_batch_stats(request: Request):
    services = request.app.state.services
    batch_scheduler = services["batch_scheduler"]

    stats = batch_scheduler.get_stats()

    return {
        "queue_size": batch_scheduler.queue_size,
        "max_batch_size": batch_scheduler.max_batch_size,
        "max_wait_ms": batch_scheduler.max_wait_ms,
        "effective_max_wait_ms": batch_scheduler.current_max_wait_ms,
        "adaptive": batch_scheduler.adaptive,

        "batches_processed": stats.batches_processed,
        "requests_processed": stats.requests_processed,
        "requests_failed": stats.requests_failed,

        "average_batch_size": stats.average_batch_size,
        "average_wait_time_ms": stats.average_wait_time_ms,
        "average_processing_time_ms": stats.average_processing_time_ms,

        "max_queue_size": stats.max_queue_size,

        "recent_batches": [
            {
                "batch_size": batch.batch_size,
                "average_wait_time_ms": batch.average_wait_time_ms,
            }
            for batch in stats.recent_batches
        ],
    }
    
@router.get("/v1/kv-cache/stats")
async def get_kv_cache_stats(request: Request):
    services = request.app.state.services
    kv_cache = services["kv_cache"]

    stats = kv_cache.get_stats()

    memory_used_mb = kv_cache.memory_used_mb

    return {
        "cache_size": kv_cache.cache_size,
        "max_memory_mb": kv_cache.max_memory_mb,
        "memory_used_mb": memory_used_mb,
        "memory_utilization": (
            memory_used_mb / kv_cache.max_memory_mb
            if kv_cache.max_memory_mb > 0
            else 0.0
        ),
        "block_size": kv_cache.block_size,

        "total_lookups": stats.total_lookups,
        "cache_hits": stats.cache_hits,
        "hit_rate": stats.hit_rate,

        "total_tokens": stats.total_tokens,
        "tokens_saved": stats.tokens_saved,
        "tokens_saved_ratio": stats.tokens_saved_ratio,
    }
    
@router.get("/v1/cold-start/pool")
async def get_cold_start_pool(request: Request):
    services = request.app.state.services

    cold_start = services["cold_start"]

    return cold_start.get_pool_stats()

@router.post("/v1/cold-start/prefetch/{model_id}")
async def prefetch_model(
    model_id: str,
    request: Request,
):
    services = request.app.state.services
    cold_start = services["cold_start"]

    entry = await cold_start.prefetch(model_id)

    return {
        "model_id": entry.model_id,
        "status": "ready",
        "loaded_at": entry.loaded_at,
        "last_accessed": entry.last_accessed,
        "access_count": entry.access_count,
    }
    
@router.delete("/v1/cold-start/pool/{model_id}")
async def unload_cold_start_model(
    model_id: str,
    request: Request,
):
    services = request.app.state.services
    cold_start = services["cold_start"]

    unloaded = await cold_start.unload_model(model_id)

    if not unloaded:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_id} is not in warm pool",
        )

    return {
        "model_id": model_id,
        "status": "unloaded",
    }
    
@router.get("/v1/cold-start/status")
async def get_cold_start_status(request: Request):
    services = request.app.state.services
    cold_start = services["cold_start"]

    return cold_start.get_status()