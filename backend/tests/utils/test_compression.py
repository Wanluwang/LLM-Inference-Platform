from core.compression.base import CompressionResult
import pytest
from core.compression.base import BaseQuantizer, AWQQuantizer, GPTQQuantizer
from core.compression.pipeline import CompressionPipeline

def test_compression_result_stores_fields():
    result = CompressionResult(
        method="FP8",
        original_size_mb=14000,
        compressed_size_mb=7000,
        compression_ratio=2.0,
        accuracy_retention=0.99,
        latency_impact_pct=0.0,
    )

    assert result.method == "FP8"
    assert result.original_size_mb == 14000
    assert result.compressed_size_mb == 7000
    assert result.compression_ratio == 2.0
    assert result.accuracy_retention == 0.99
    assert result.latency_impact_pct == 0.0


def test_base_quantizer_is_abstract():
    with pytest.raises(TypeError):
        BaseQuantizer()
        
from core.compression.base import FP8Quantizer
    
def test_fp8_quantize_returns_compression_result():
    quantizer = FP8Quantizer()

    result = quantizer.quantize(
        model_path="models/llama-3",
        output_dir="outputs/fp8",
        original_size_mb=14000,
    )

    assert isinstance(result, CompressionResult)
    assert result.method == "FP8"
    assert result.original_size_mb == 14000
    assert result.compressed_size_mb == 7000
    assert result.compression_ratio == 2.0
    assert result.accuracy_retention == 0.99
    assert result.latency_impact_pct == 0.0
    
from core.compression.base import INT8Quantizer


def test_int8_estimate_size():
    quantizer = INT8Quantizer()

    compressed_size = quantizer.estimate_size(14000)

    assert compressed_size == 3500
    
def test_int8_quantize_returns_compression_result():
    quantizer = INT8Quantizer()

    result = quantizer.quantize(
        model_path="models/llama-3",
        output_dir="outputs/int8",
        original_size_mb=14000,
    )

    assert isinstance(result, CompressionResult)
    assert result.method == "INT8"
    assert result.original_size_mb == 14000
    assert result.compressed_size_mb == 3500
    assert result.compression_ratio == 4.0
    assert result.accuracy_retention == 0.97
    
def test_awq_quantize_returns_compression_result():
    quantizer = AWQQuantizer()

    result = quantizer.quantize(
        model_path="models/llama-3",
        output_dir="outputs/awq",
        original_size_mb=14000,
    )

    assert isinstance(result, CompressionResult)
    assert result.method == "AWQ"
    assert result.original_size_mb == 14000
    assert result.compressed_size_mb == 3500
    assert result.compression_ratio == 4.0
    assert result.accuracy_retention == 0.98
    
def test_gptq_quantize_returns_compression_result():
    quantizer = GPTQQuantizer()

    result = quantizer.quantize(
        model_path="models/llama-3",
        output_dir="outputs/gptq",
        original_size_mb=14000,
    )

    assert isinstance(result, CompressionResult)
    assert result.method == "GPTQ"
    assert result.original_size_mb == 14000
    assert result.compressed_size_mb == 3500
    assert result.compression_ratio == 4.0
    assert result.accuracy_retention == 0.96
    
def test_pipeline_run_single_method():
    pipeline = CompressionPipeline()

    results = pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["FP8"],
    )

    assert len(results) == 1
    assert results[0].method == "FP8"
    assert results[0].original_size_mb == 14000
    assert results[0].compressed_size_mb == 7000
    
def test_pipeline_run_multiple_methods():
    pipeline = CompressionPipeline()

    results = pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["FP8", "INT8", "AWQ", "GPTQ"],
    )

    assert len(results) == 4

    methods = {result.method for result in results}

    assert methods == {"FP8", "INT8", "AWQ", "GPTQ"}
    
def test_pipeline_selects_best_method():
    pipeline = CompressionPipeline()

    results = pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["INT8", "AWQ", "GPTQ", "FP8"],
    )

    assert pipeline.best_method.method == "FP8"
    assert pipeline.best_method.accuracy_retention == 0.99
    
def test_pipeline_best_method_respects_selected_methods():
    pipeline = CompressionPipeline()

    results = pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["INT8", "AWQ", "GPTQ"],
    )

    assert len(results) == 3
    assert pipeline.best_method.method == "AWQ"
    assert pipeline.best_method.accuracy_retention == 0.98
    
def test_pipeline_rejects_unknown_method():
    pipeline = CompressionPipeline()

    with pytest.raises(ValueError, match="Unknown compression method"):
        pipeline.run(
            model_path="models/llama-3",
            output_dir="outputs",
            methods=["FP16"],
        )
        
def test_pipeline_rejects_empty_methods():
    pipeline = CompressionPipeline()

    with pytest.raises(ValueError, match="Methods cannot be empty"):
        pipeline.run(
            model_path="models/llama-3",
            output_dir="outputs",
            methods=[],
        )
        
def test_pipeline_accepts_custom_model_size():
    pipeline = CompressionPipeline(model_size_mb=8000)

    results = pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["FP8"],
    )

    assert results[0].original_size_mb == 8000
    assert results[0].compressed_size_mb == 4000
    
def test_pipeline_saves_markdown_report(tmp_path):
    pipeline = CompressionPipeline(model_size_mb=14000)

    pipeline.run(
        model_path="models/llama-3",
        output_dir="outputs",
        methods=["FP8", "INT8", "AWQ", "GPTQ"],
    )

    report_path = tmp_path / "compression_report.md"
    pipeline.save_report(report_path)

    assert report_path.exists()

    content = report_path.read_text()

    assert "FP8" in content
    assert "INT8" in content
    assert "AWQ" in content
    assert "GPTQ" in content
    assert "Accuracy Retention" in content
    assert "Best Method" in content
    
def test_pipeline_save_report_without_results():
    pipeline = CompressionPipeline()

    with pytest.raises(ValueError, match="No compression results available"):
        pipeline.save_report("compression_report.md")