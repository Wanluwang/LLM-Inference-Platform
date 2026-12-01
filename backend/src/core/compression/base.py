from dataclasses import dataclass

@dataclass
class CompressionResult:
    method: str
    original_size_mb: float
    compressed_size_mb: float
    compression_ratio: float
    accuracy_retention: float
    latency_impact_pct: float
    
from abc import ABC, abstractmethod


class BaseQuantizer(ABC):

    @abstractmethod
    def quantize(self, model_path: str, output_dir: str) -> CompressionResult:
        pass

    @abstractmethod
    def estimate_size(self, original_size_mb: float) -> float:
        pass
    
class FP8Quantizer(BaseQuantizer):
    COMPRESSION_RATIO = 2.0
    ACCURACY_RETENTION = 0.99

    def estimate_size(self, original_size_mb: float) -> float:
        return original_size_mb / self.COMPRESSION_RATIO

    def quantize(
        self,
        model_path: str,
        output_dir: str,
        original_size_mb: float,
    ) -> CompressionResult:
        compressed_size = self.estimate_size(original_size_mb)

        return CompressionResult(
            method="FP8",
            original_size_mb=original_size_mb,
            compressed_size_mb=compressed_size,
            compression_ratio=self.COMPRESSION_RATIO,
            accuracy_retention=self.ACCURACY_RETENTION,
            latency_impact_pct=0.0,
        )
        
class INT8Quantizer(BaseQuantizer):
    COMPRESSION_RATIO = 4.0
    ACCURACY_RETENTION = 0.97

    def estimate_size(self, original_size_mb: float) -> float:
        return original_size_mb / self.COMPRESSION_RATIO

    def quantize(
        self,
        model_path: str,
        output_dir: str,
        original_size_mb: float,
    ) -> CompressionResult:
        compressed_size = self.estimate_size(original_size_mb)

        return CompressionResult(
            method="INT8",
            original_size_mb=original_size_mb,
            compressed_size_mb=compressed_size,
            compression_ratio=self.COMPRESSION_RATIO,
            accuracy_retention=self.ACCURACY_RETENTION,
            latency_impact_pct=0.0,
        )
        
class AWQQuantizer(BaseQuantizer):
    COMPRESSION_RATIO = 4.0
    ACCURACY_RETENTION = 0.98

    def estimate_size(self, original_size_mb: float) -> float:
        return original_size_mb / self.COMPRESSION_RATIO

    def quantize(
        self,
        model_path: str,
        output_dir: str,
        original_size_mb: float,
    ) -> CompressionResult:
        compressed_size = self.estimate_size(original_size_mb)

        return CompressionResult(
            method="AWQ",
            original_size_mb=original_size_mb,
            compressed_size_mb=compressed_size,
            compression_ratio=self.COMPRESSION_RATIO,
            accuracy_retention=self.ACCURACY_RETENTION,
            latency_impact_pct=0.0,
        )
        
class GPTQQuantizer(BaseQuantizer):
    COMPRESSION_RATIO = 4.0
    ACCURACY_RETENTION = 0.96

    def estimate_size(self, original_size_mb: float) -> float:
        return original_size_mb / self.COMPRESSION_RATIO

    def quantize(
        self,
        model_path: str,
        output_dir: str,
        original_size_mb: float,
    ) -> CompressionResult:
        compressed_size = self.estimate_size(original_size_mb)

        return CompressionResult(
            method="GPTQ",
            original_size_mb=original_size_mb,
            compressed_size_mb=compressed_size,
            compression_ratio=self.COMPRESSION_RATIO,
            accuracy_retention=self.ACCURACY_RETENTION,
            latency_impact_pct=0.0,
        )