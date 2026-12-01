import click
import uvicorn

from rich.console import Console
from rich.panel import Panel
import httpx
from core.compression.pipeline import CompressionPipeline
from core.registry.model_registry import ModelRegistry
from rich.table import Table
import asyncio
import time
import statistics
from simulator.traffic_simulator import run_simulator

import httpx

from rich.table import Table
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    TimeElapsedColumn,
)

console = Console()


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """LLM Inference Platform CLI."""
    pass


@cli.command()
@click.option("--host", default="0.0.0.0", help="Server host")
@click.option("--port", default=8000, type=int, help="Server port")
@click.option("--config", default=None, help="Path to configuration file")
def serve(host: str, port: int, config: str | None):
    """Start the inference API server."""

    console.print(
        Panel(
            f"[bold green]Starting LLM Inference Platform[/bold green]\n"
            f"Host: [cyan]{host}[/cyan]\n"
            f"Port: [cyan]{port}[/cyan]\n"
            f"Config: [cyan]{config or 'Default'}[/cyan]",
            title="LLM Infra",
            border_style="green",
        )
    )

    uvicorn.run(
        "api.app:create_app",
        host=host,
        port=port,
        factory=True,
        reload=False,
    )
    
@cli.command()
@click.option(
    "--url",
    default="http://127.0.0.1:8000",
    help="Inference server URL",
)
def health(url: str):
    """Check inference server health."""

    url = url.rstrip("/") + "/health"

    console.print("\n[bold]Checking inference server...[/bold]")

    try:
        response = httpx.get(url, timeout=5.0)

        table = Table(title="Health Check")
        table.add_column("Property", style="cyan")
        table.add_column("Value")

        table.add_row("URL", url)
        table.add_row("HTTP Status", str(response.status_code))
        table.add_row(
            "Status",
            "[green]Healthy[/green]"
            if response.is_success
            else "[red]Unhealthy[/red]",
        )

        try:
            table.add_row("Response", str(response.json()))
        except ValueError:
            table.add_row("Response", response.text)

        console.print(table)

        if not response.is_success:
            raise click.ClickException(
                f"Health check failed: HTTP {response.status_code}"
            )

    except httpx.RequestError as exc:
        console.print("[red]Server unreachable[/red]")
        raise click.ClickException(str(exc))

@cli.command()
@click.option(
    "--url",
    default="http://127.0.0.1:8000",
    help="Inference server URL",
)
@click.option(
    "--requests",
    default=100,
    type=int,
    help="Total number of requests",
)
@click.option(
    "--concurrency",
    default=10,
    type=int,
    help="Number of concurrent requests",
)
def benchmark(url: str, requests: int, concurrency: int):
    """Benchmark inference server performance."""

    if requests <= 0:
        raise click.BadParameter("--requests must be greater than 0")

    if concurrency <= 0:
        raise click.BadParameter("--concurrency must be greater than 0")

    endpoint = url.rstrip("/") + "/v1/completions"

    payload = {
        "model": "llama-3",
        "messages": [
            {
                "role": "user",
                "content": "Explain what a Large Language Model is.",
            }
        ],
        "max_tokens": 100,
    }

    async def run_benchmark():
        latencies = []
        errors = 0
        completed = 0

        semaphore = asyncio.Semaphore(concurrency)

        async with httpx.AsyncClient(timeout=60.0) as client:

            async def send_request():
                nonlocal errors, completed

                async with semaphore:
                    start_time = time.perf_counter()

                    try:
                        response = await client.post(
                            endpoint,
                            json=payload,
                        )

                        latency_ms = (
                            time.perf_counter() - start_time
                        ) * 1000

                        latencies.append(latency_ms)

                        if not response.is_success:
                            errors += 1

                    except httpx.RequestError:
                        latency_ms = (
                            time.perf_counter() - start_time
                        ) * 1000

                        latencies.append(latency_ms)
                        errors += 1

                    completed += 1

            tasks = [
                asyncio.create_task(send_request())
                for _ in range(requests)
            ]

            with Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]Benchmarking"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:

                progress_task = progress.add_task(
                    "Requests",
                    total=requests,
                )

                for future in asyncio.as_completed(tasks):
                    await future
                    progress.advance(progress_task)

        return latencies, errors, completed

    console.print(
        Panel(
            f"[cyan]Endpoint:[/cyan] {endpoint}\n"
            f"[cyan]Requests:[/cyan] {requests}\n"
            f"[cyan]Concurrency:[/cyan] {concurrency}",
            title="Benchmark Configuration",
            border_style="cyan",
        )
    )

    start_time = time.perf_counter()

    latencies, errors, completed = asyncio.run(
        run_benchmark()
    )

    total_time = time.perf_counter() - start_time
    successful = completed - errors

    table = Table(title="Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")

    table.add_row("Total Requests", str(completed))
    table.add_row("Successful", f"[green]{successful}[/green]")
    table.add_row("Failed", f"[red]{errors}[/red]")
    table.add_row("Total Time", f"{total_time:.2f} sec")
    table.add_row(
        "Throughput",
        f"{successful / total_time:.2f} req/sec",
    )

    if latencies:
        sorted_latencies = sorted(latencies)

        def percentile(values, p):
            index = round((len(values) - 1) * p)
            return values[index]

        table.add_row(
            "Average Latency",
            f"{statistics.mean(latencies):.2f} ms",
        )
        table.add_row(
            "P50 Latency",
            f"{percentile(sorted_latencies, 0.50):.2f} ms",
        )
        table.add_row(
            "P95 Latency",
            f"{percentile(sorted_latencies, 0.95):.2f} ms",
        )
        table.add_row(
            "P99 Latency",
            f"{percentile(sorted_latencies, 0.99):.2f} ms",
        )

    console.print(table)



@cli.command()
@click.option(
    "--url",
    default="http://127.0.0.1:8000",
    help="Inference server URL",
)
@click.option(
    "--model",
    default="llama-3",
    help="Model ID",
)
@click.option(
    "--concurrency",
    default=5,
    type=int,
    help="Number of concurrent clients",
)
@click.option(
    "--duration",
    default=60,
    type=int,
    help="Simulation duration in seconds",
)
def simulate(
    url: str,
    model: str,
    concurrency: int,
    duration: int,
):
    """Generate continuous HTTP traffic."""

    if concurrency <= 0:
        raise click.BadParameter(
            "Concurrency must be greater than 0"
        )

    if duration <= 0:
        raise click.BadParameter(
            "Duration must be greater than 0"
        )

    console.print(
        Panel(
            f"[cyan]Target:[/cyan] {url}\n"
            f"[cyan]Model:[/cyan] {model}\n"
            f"[cyan]Concurrency:[/cyan] {concurrency}\n"
            f"[cyan]Duration:[/cyan] {duration}s",
            title="Traffic Simulator",
            border_style="green",
        )
    )

    asyncio.run(
        run_simulator(
            url=url,
            model=model,
            concurrency=concurrency,
            duration=duration,
        )
    )

@cli.command()
@click.argument("model_path", type=click.Path(exists=True))
@click.option(
    "--output",
    required=True,
    type=click.Path(),
    help="Output directory for compressed model",
)
@click.option(
    "--method",
    default="fp8",
    type=click.Choice(
        ["fp8", "int8", "awq", "gptq"],
        case_sensitive=False,
    ),
    help="Compression method",
)
def compress(model_path: str, output: str, method: str):
    """Compress a model."""

    console.print(
        Panel(
            f"[cyan]Model:[/cyan] {model_path}\n"
            f"[cyan]Output:[/cyan] {output}\n"
            f"[cyan]Method:[/cyan] {method.upper()}",
            title="Compression Configuration",
            border_style="cyan",
        )
    )

    pipeline = CompressionPipeline()

    results = pipeline.run(
        model_path=model_path,
        output_dir=output,
        methods=[method.upper()],
    )

    console.print("[green]Compression completed successfully![/green]")

    table = Table(title="Compression Results")

    table.add_column("Method", style="cyan")
    table.add_column("Original (MB)")
    table.add_column("Compressed (MB)", style="green")
    table.add_column("Ratio", style="yellow")
    table.add_column("Accuracy Retention")
    table.add_column("Latency Impact")

    for result in results:
        table.add_row(
            result.method,
            f"{result.original_size_mb:.2f}",
            f"{result.compressed_size_mb:.2f}",
            f"{result.compression_ratio:.2f}x",
            f"{result.accuracy_retention:.2%}",
            f"{result.latency_impact_pct:.2f}%",
        )

    console.print(table)

    console.print(
        f"[bold green]Best method: {pipeline.best_method.method}[/bold green]"
    )


@cli.group()
def registry():
    """Manage registered models."""
    pass
@registry.command("list")
def list_models():
    """List registered models."""
    model_registry = ModelRegistry()

    models = model_registry.list_models()

    table = Table(title="Model Registry")

    table.add_column("Model Name", style="cyan")
    table.add_column("Latest Version", style="green")
    table.add_column("Description")

    for model in models:
        latest_version = (
            model.latest_versions[-1].version
            if model.latest_versions
            else "-"
        )

        table.add_row(
            model.name,
            str(latest_version),
            model.description or "",
        )

    console.print(table)
    
@registry.command("register")
@click.argument("model_name")
@click.option(
    "--artifact",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Path to model artifact directory",
)
@click.option(
    "--description",
    default="",
    help="Model description",
)
def register_model(model_name: str, artifact: str, description: str):
    """Register a model in MLflow Registry."""

    model_registry = ModelRegistry()

    version = model_registry.register(
        model_name=model_name,
        artifact_path=artifact,
        description=description,
    )

    console.print(
        Panel(
            f"[green]Model registered successfully![/green]\n\n"
            f"[cyan]Name:[/cyan] {version.name}\n"
            f"[cyan]Version:[/cyan] {version.version}\n"
            f"[cyan]Artifact:[/cyan] {artifact}",
            title="Model Registry",
            border_style="green",
        )
    )
if __name__ == "__main__":
    cli()