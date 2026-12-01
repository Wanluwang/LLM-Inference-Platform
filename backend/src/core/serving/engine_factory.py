from core.serving.base_engine import BaseEngine
from core.serving.mock_engine import MockEngine

def create_engine(engine_type: str, config: dict) -> BaseEngine:
    engine_type = engine_type.lower()
    if engine_type == "mock":
        return MockEngine(config)
    elif engine_type == "vllm":
        from core.serving.vllm_engine import VLLMEngine
        return VLLMEngine(config)
    elif engine_type == "triton":
        from core.serving.triton_engine import TritonEngine
        return TritonEngine(config)
    else:
        raise NotImplementedError(f"Engine {engine_type} not supported")