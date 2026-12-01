from contextlib import asynccontextmanager
from api.routes import router
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from core.cold_start.manager import ColdStartConfig, ColdStartManager
from core.cold_start.traffic_analyzer import TrafficAnalyzer
from core.routing.router import ModelRouter
from core.serving.batch_scheduler import BatchScheduler
from core.serving.kv_cache import KVCacheManager
from core.serving.mock_engine import MockEngine
from deployment.manager import DeploymentManager
from monitoring.drift import DriftDetector
from monitoring.metrics import MetricsCollector
from fastapi.responses import JSONResponse
from core.serving.engine_factory import create_engine
from core.serving.kv_cache import KVCacheManager
from fastapi import Request
import asyncio
import random

_state: dict = {}


def get_state() -> dict:
    return _state

async def global_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal Server Error",
        },
    )
@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = None
    cold_start = None
    batch_scheduler = None

    try:
        # 1. KV Cache
        kv_cache = KVCacheManager()

        # 2. Engine
        engine = create_engine(
            engine_type="mock",
            config={
                "kv_cache": kv_cache,
                "latency_mean": 25.0,
                "latency_std": 10.0,
            },
        )
        await engine.initialize()

        # 3. Cold Start
        cold_start = ColdStartManager(
            config=ColdStartConfig(),
            engine=engine,
        )
        await cold_start.start()

        # 4. Model Router
        router = ModelRouter()

        router.register_endpoint(
            model_id="llama-3",
            endpoint="mock://llama-3",
            cost_per_1k=0.5,
            quality_score=0.90,
        )

        router.register_endpoint(
            model_id="qwen-3",
            endpoint="mock://qwen-3",
            cost_per_1k=0.3,
            quality_score=0.88,
        )

        # 5. Metrics
        metrics = MetricsCollector()

        # 6. Drift Detector
        drift_detector = DriftDetector()

        # 7. Traffic Analyzer
        traffic_analyzer = cold_start.traffic_analyzer

        # 8. Deployment Manager
        deployment_mgr = DeploymentManager()

        # 9. Batch Scheduler
        async def process_batch(requests):
            responses = []

            for inference_request in requests:
                response = await engine.generate(
                    inference_request
                )
                responses.append(response)

            return responses

        batch_scheduler = BatchScheduler()
        batch_scheduler.start(process_batch)
    
        # 11. Register services
        _state.update({
            "engine": engine,
            "cold_start": cold_start,
            "router": router,
            "metrics": metrics,
            "drift_detector": drift_detector,
            "traffic_analyzer": traffic_analyzer,
            "deployment_mgr": deployment_mgr,
            "kv_cache": kv_cache,
            "batch_scheduler": batch_scheduler,
        })

        app.state.services = _state

        yield

    finally:
        if traffic_task is not None:
            traffic_task.cancel()

            try:
                await traffic_task
            except asyncio.CancelledError:
                pass

        if batch_scheduler is not None:
            await batch_scheduler.stop()

        if cold_start is not None:
            await cold_start.stop()

        if engine is not None:
            await engine.shutdown()

        _state.clear()
             
def create_app(settings=None) -> FastAPI:
    app = FastAPI(
        title="LLM Inference Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.add_exception_handler(
        Exception,
        global_exception_handler,
    )
    return app

