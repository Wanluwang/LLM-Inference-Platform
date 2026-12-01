from core.compression.base import (
    FP8Quantizer,
    INT8Quantizer,
    AWQQuantizer,
    GPTQQuantizer,
)


class CompressionPipeline:

    def __init__(self, model_size_mb: float = 14000):
        self.quantizers = {
            "FP8": FP8Quantizer(),
            "INT8": INT8Quantizer(),
            "AWQ": AWQQuantizer(),
            "GPTQ": GPTQQuantizer(),
        }
        self.best_method = None
        self.model_size_mb = model_size_mb
        self.results = []

    def run(self, model_path, output_dir, methods=None):
        if methods is None:
            methods = list(self.quantizers.keys())
        if not methods:
            raise ValueError("Methods cannot be empty")
        results = []

        for method in methods:
            if method not in self.quantizers:
                raise ValueError(f"Unknown compression method: {method}")
            quantizer = self.quantizers[method]

            result = quantizer.quantize(
                model_path=model_path,
                output_dir=output_dir,
                original_size_mb=self.model_size_mb,
            )

            results.append(result)
            
        self.best_method = max(
            results,
            key=lambda result: result.accuracy_retention,
        )
        
        self.results = results
        return results
    
    def save_report(self, path):
        if not self.results:
            raise ValueError("No compression results available")

        lines = [
            "# Compression Report",
            "",
            f"Best Method: {self.best_method.method}",
            "",
            "| Method | Original Size (MB) | Compressed Size (MB) | Compression Ratio | Accuracy Retention | Latency Impact (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]

        for result in self.results:
            lines.append(
                f"| {result.method} "
                f"| {result.original_size_mb:.2f} "
                f"| {result.compressed_size_mb:.2f} "
                f"| {result.compression_ratio:.2f}x "
                f"| {result.accuracy_retention:.2%} "
                f"| {result.latency_impact_pct:.2f}% |"
            )

        report = "\n".join(lines)

        with open(path, "w", encoding="utf-8") as f:
            f.write(report)