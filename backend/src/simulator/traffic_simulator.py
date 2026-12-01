
import asyncio
import argparse
import random
import time
import statistics

import httpx


BASE_PROMPT = [
    "Explain how an LLM inference platform works.",
    "What is continuous batching in LLM serving?",
    "Explain the benefits of KV cache in transformer models.",
    "How does model routing improve inference efficiency?",
    "Explain the difference between prefill and decode.",
]


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    request_id: int,
) -> dict:
    prompt = random.choice(BASE_PROMPT)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "max_tokens": 128,
        "temperature": 0.7,
        "stream": False,
        "request_id": f"sim-{request_id}",
    }

    start = time.perf_counter()

    try:
        response = await client.post(
            f"{url}/v1/chat/completions",
            json=payload,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        response.raise_for_status()

        return {
            "success": True,
            "latency_ms": latency_ms,
        }

    except Exception as exc:
        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        print(f"Request {request_id} failed: {exc}")

        return {
            "success": False,
            "latency_ms": latency_ms,
        }


async def run_simulator(
    url: str,
    model: str,
    concurrency: int,
    duration: int,
):
    print("Starting HTTP Traffic Simulator...")
    print(f"Target: {url}")
    print(f"Model: {model}")
    print(f"Concurrency: {concurrency}")
    print(f"Duration: {duration}s")

    results = []
    request_id = 0
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=120.0) as client:

        async def worker():
            nonlocal request_id

            while time.perf_counter() < end_time:
                async with semaphore:
                    request_id += 1

                    result = await send_request(
                        client,
                        url,
                        model,
                        request_id,
                    )

                    results.append(result)

        end_time = time.perf_counter() + duration

        workers = [
            asyncio.create_task(worker())
            for _ in range(concurrency)
        ]

        await asyncio.gather(*workers)

    successful = [
        r for r in results if r["success"]
    ]

    failed = [
        r for r in results if not r["success"]
    ]

    latencies = [
        r["latency_ms"] for r in successful
    ]

    print("\n========== Traffic Report ==========")
    print(f"Total requests: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    if latencies:
        print(
            f"Average latency: "
            f"{statistics.mean(latencies):.2f} ms"
        )

        print(
            f"Max latency: "
            f"{max(latencies):.2f} ms"
        )

        print(
            f"Min latency: "
            f"{min(latencies):.2f} ms"
        )

    print("====================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://localhost:8000",
    )

    parser.add_argument(
        "--model",
        default="llama-3",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    asyncio.run(
        run_simulator(
            url=args.url,
            model=args.model,
            concurrency=args.concurrency,
            duration=args.duration,
        )
    )
