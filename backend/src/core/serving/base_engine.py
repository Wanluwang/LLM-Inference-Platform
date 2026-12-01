#abstract BaseEngine base class
#three implementations:vllm trition mock
#engine factory returns corresponding instance based on config
#input: engine type, engine config
#output: BaseEngine instance
#Engine Abstraction ~60
import abc
from collections.abc import AsyncIterator
from typing import Any
from utils.types import CompletionRequest, CompletionResponse, ModelInfo, StreamChunk

class BaseEngine(abc.ABC):
    """Unified inference engine abstract base class."""
    
    def __init__(self, engine_config: dict[str, Any]) -> None:
        self._config = engine_config
        self._models: dict[str, ModelInfo] = {}
    
    @abc.abstractmethod
    async def initialize(self) -> None: 
        """Initialize the inference engine."""
        ...
    
    @abc.abstractmethod
    async def shutdown(self) -> None: 
        """Shutdown the inference engine."""
        ...
    
    @abc.abstractmethod
    async def load_model(self, model_id: str, **kwargs: Any) -> ModelInfo: 
        """Load a model into the engine."""
        ...
    
    @abc.abstractmethod
    async def unload_model(self, model_id: str) -> None: 
        """Unload a model from the engine."""
        ...
    
    @abc.abstractmethod
    async def generate(self, request: CompletionRequest) -> CompletionResponse: 
        """Generate a completion response."""
        ...
    
    @abc.abstractmethod
    async def generate_stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]: 
        """Generate streaming completion chunks."""
        ...
    
    @abc.abstractmethod
    async def health_check(self) -> bool: 
        """Check whether the engine is healthy."""
        ...
    
    def get_loaded_models(self) -> dict[str, ModelInfo]:
        """Return a copy of the loaded models mapping."""
        return dict(self._models)
    
    def is_model_loaded(self, model_id: str) -> bool:
        """Check whether a model is loaded."""
        return model_id in self._models