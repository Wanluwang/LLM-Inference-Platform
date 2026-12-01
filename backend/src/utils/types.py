from pydantic import BaseModel, Field
import uuid
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime, timezone

class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 1.0
    stream: bool = False
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    priority: int = 0

class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
class CompletionResponse(BaseModel):
    text: str
    request_id: str
    usage: TokenUsage
    latency_ms: float
    
class StreamChunk(BaseModel):
    text: str
    finish_reason: str | None = None
    request_id: str | None = None

class ModelStatus(str, Enum):
    LOADING = "LOADING"
    READY = "READY"
    WARMING = "WARMING"
    DRAINING = "DRAINING"
    ERROR = "ERROR"
    UNLOADED = "UNLOADED"
    
class ModelInfo(BaseModel):
    model_id: str
    status: ModelStatus = ModelStatus.LOADING
    loaded_at: datetime | None = None
    
    request_count: int = 0
    total_latency_ms: float = 0.0
    
    def mark_ready(self) -> None:
        self.status = ModelStatus.READY
        self.loaded_at = datetime.now(timezone.utc)

    def record_request(self, latency_ms: float) -> None:
        self.request_count += 1
        self.total_latency_ms += latency_ms
    
