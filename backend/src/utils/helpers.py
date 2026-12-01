#provide common utilities for logging, timing, retry, and rate limiting
import structlog
import time
import functools
import asyncio
import random
import asyncio
import functools

def configure_logging(level: str = "info") -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(__import__("logging"), level.upper())
        ),
    )
    
def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {(time.perf_counter()-start)*1000:.1f}ms")
        return result
    return wrapper

def _validate_retry_config(
    max_attempts: int,
    delay: float,
    max_delay: float,
    jitter_ratio: float,
) -> None:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    if delay < 0:
        raise ValueError("delay must be >= 0")

    if max_delay < 0:
        raise ValueError("max_delay must be >= 0")

    if not 0 <= jitter_ratio <= 1:
        raise ValueError(
            "jitter_ratio must be between 0 and 1"
        )

def _calculate_wait_time(
    attempt: int,
    delay: float,
    max_delay: float,
    jitter_ratio: float,
) -> float:
    backoff = min(
        delay * (2 ** attempt),
        max_delay,
    )

    jitter = backoff * jitter_ratio

    wait_time = random.uniform(
        backoff - jitter,
        backoff + jitter,
    )

    return min(wait_time, max_delay)


logger = structlog.get_logger(__name__)
def async_retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    max_delay: float = 10.0,
    jitter_ratio: float = 0.2,
    retryable_exceptions: tuple = (
        ConnectionError,
        TimeoutError,
    ),
):
    _validate_retry_config(
        max_attempts,
        delay,
        max_delay,
        jitter_ratio,
    )
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exc = None
            start_time = time.monotonic()
            for attempt in range(max_attempts):
                try:
                    result = await func(*args, **kwargs)
                    if attempt > 0:
                        total_elapsed_seconds = (
                            time.monotonic() - start_time
                        )

                        logger.info(
                            "retry_succeeded",
                            function=func.__name__,
                            attempt=attempt + 1,
                            max_attempts=max_attempts,
                            retries=attempt,
                            error_type=type(last_exc).__name__,
                            total_elapsed_seconds=round(
                                total_elapsed_seconds, 3
                            ),
                        )
                    return result
                except retryable_exceptions as e:
                    last_exc = e
                    if attempt < max_attempts - 1:
                        wait_time = _calculate_wait_time(
                            attempt,
                            delay,
                            max_delay,
                            jitter_ratio,
                        )
                        logger.warning(
                            "request_failed_retrying",
                            function=func.__name__,
                            attempt=attempt + 1,
                            max_attempts=max_attempts,
                            error_type=type(e).__name__,
                            wait_seconds=round(wait_time, 3),
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        total_elapsed_seconds = (
                            time.monotonic() - start_time
                        )
                        logger.error(
                            "retry_exhausted",
                            function=func.__name__,
                            attempts=max_attempts,
                            error_type=type(e).__name__,
                            total_elapsed_seconds=round(
                                total_elapsed_seconds, 3
                            ),
                        )
            raise last_exc
        return wrapper
    return decorator

    
