import asyncio
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4
import structlog
from collections import deque
from copy import deepcopy
from utils.types import CompletionRequest, CompletionResponse

from collections.abc import Awaitable, Callable

# 处理函数:接收一批请求,按相同顺序返回等长的响应列表
ProcessFn = Callable[[list[CompletionRequest]], Awaitable[list[CompletionResponse]]]
logger = structlog.get_logger(__name__)
@dataclass
class BatchEntry:
    """A request waiting to be scheduled."""
    request: CompletionRequest
    seq: int
    future: asyncio.Future[CompletionResponse]
    enqueued_at: float = field(default_factory=monotonic) 


@dataclass
class Batch:
    """A group of requests selected for processing."""
    trigger: str  # "size" | "time" | "drain"
    entries: list[BatchEntry] = field(default_factory=list)
    batch_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: float = field(default_factory=monotonic)

@dataclass
class BatchMetrics:
    """Metrics collected for a single batch."""
    batch_size: int
    average_wait_time_ms: float
    
@dataclass
class BatchStats:
    """Statistics collected by the batch scheduler."""
    batches_processed: int = 0
    requests_processed: int = 0
    requests_failed: int = 0

    total_wait_time_ms: float = 0.0
    total_processing_time_ms: float = 0.0

    max_queue_size: int = 0
    
    # Recent batch statistics
    recent_batches: deque[BatchMetrics] = field(
        default_factory=lambda: deque(maxlen=20)
    )

    @property
    def average_batch_size(self) -> float:
        if self.batches_processed == 0:
            return 0.0

        return self.requests_processed / self.batches_processed

    @property
    def average_wait_time_ms(self) -> float:
        if self.requests_processed == 0:
            return 0.0

        return self.total_wait_time_ms / self.requests_processed

    @property
    def average_processing_time_ms(self) -> float:
        if self.batches_processed == 0:
            return 0.0

        return self.total_processing_time_ms / self.batches_processed
    
    
class BatchScheduler:
    def __init__(
        self,
        max_batch_size: int = 8,
        max_wait_ms: float = 50.0,
        adaptive: bool = False,
        min_wait_ms: float = 5.0,
    ) -> None:

        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")

        if max_wait_ms <= 0:
            raise ValueError("max_wait_ms must be > 0")

        if min_wait_ms <= 0:
            raise ValueError("min_wait_ms must be > 0")

        if min_wait_ms > max_wait_ms:
            raise ValueError("min_wait_ms must be <= max_wait_ms")

        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.min_wait_ms = min_wait_ms
        self.effective_max_wait_ms = max_wait_ms
        self.adaptive = adaptive

        self._queue: list[BatchEntry] = []
        self._seq = 0
        self._stats = BatchStats()
        self._process_fn: ProcessFn | None = None
        self._task: asyncio.Task | None = None
        self._wakeup: asyncio.Event | None = None
        self._running = False
        

    def start(self, process_fn: ProcessFn) -> None:
        if self._running:
            raise RuntimeError("BatchScheduler is already running")

        self._process_fn = process_fn
        self._wakeup = asyncio.Event()
        self._running = True

        self._task = asyncio.create_task(
            self._run(),
            name="batch-scheduler",
        )

    async def _wait_for_wakeup(
            self,
            timeout: float | None = None,
        ) -> None:
        try:
            await asyncio.wait_for(
                self._wakeup.wait(),
                timeout=timeout,
            )
        except TimeoutError:
            pass
    
    async def _process_batch(self, batch: Batch) -> None:
        entries = batch.entries
        batch_size = len(entries)

        # 1. Record batch start time and request wait times
        batch_started_at = monotonic()

        wait_times = [
            (batch_started_at - entry.enqueued_at) * 1000
            for entry in entries
        ]

        total_wait_time_ms = sum(wait_times)

        average_wait_time_ms = (
            total_wait_time_ms / batch_size
            if batch_size > 0
            else 0.0
        )

        completed_ids = set()

        try:
            if self._process_fn is None:
                raise RuntimeError("process_fn has not been set")

            # 2. Process batch
            requests = [
                entry.request
                for entry in batch.entries
            ]
            responses = await self._process_fn(requests)

            entries_by_id = {
                entry.request.request_id: entry
                for entry in entries
            }

            # 3. Match responses to requests
            for response in responses:
                request_id = response.request_id
                entry = entries_by_id.get(request_id)

                # Unexpected response
                if entry is None:
                    logger.warning(
                        "unexpected_batch_response",
                        request_id=request_id,
                        batch_id=batch.batch_id,
                    )
                    continue

                # Duplicate response
                if request_id in completed_ids:
                    logger.warning(
                        "duplicate_batch_response",
                        request_id=request_id,
                        batch_id=batch.batch_id,
                    )
                    continue

                if not entry.future.done():
                    entry.future.set_result(response)

                completed_ids.add(request_id)

            # 4. Handle missing responses
            for entry in entries:
                request_id = entry.request.request_id

                if request_id not in completed_ids:
                    logger.warning(
                        "missing_batch_response",
                        request_id=request_id,
                        batch_id=batch.batch_id,
                    )

                    if not entry.future.done():
                        entry.future.set_exception(
                            RuntimeError(
                                f"Missing response for request {request_id}"
                            )
                        )

        except Exception as exc:
            # Batch-level failure
            for entry in entries:
                if not entry.future.done():
                    entry.future.set_exception(exc)

        finally:
            # 5. Calculate processing time
            processing_time_ms = (
                monotonic() - batch_started_at
            ) * 1000

            # 6. Update lifetime statistics
            self._stats.batches_processed += 1

            self._stats.requests_processed += len(completed_ids)

            self._stats.requests_failed += (
                batch_size - len(completed_ids)
            )

            self._stats.total_wait_time_ms += total_wait_time_ms

            self._stats.total_processing_time_ms += processing_time_ms

            # 7. Record recent batch metrics
            metrics = BatchMetrics(
                batch_size=batch_size,
                average_wait_time_ms=average_wait_time_ms,
            )

            self._stats.recent_batches.append(metrics)
            self._update_adaptive_wait()
    
    def _update_adaptive_wait(self) -> None:
        if not self.adaptive:
            return

        recent_batches = self._stats.recent_batches

        # Wait until we have enough historical data
        if len(recent_batches) < 5:
            return

        # 1. Calculate average batch size
        avg_batch_size = sum(
            metrics.batch_size
            for metrics in recent_batches
        ) / len(recent_batches)

        # 2. Calculate average waiting time
        avg_wait_time_ms = sum(
            metrics.average_wait_time_ms
            for metrics in recent_batches
        ) / len(recent_batches)

        # 3. Calculate ratios
        fill_ratio = avg_batch_size / self.max_batch_size

        wait_ratio = (
            avg_wait_time_ms / self.effective_max_wait_ms
        )

        # 4. Adjust waiting time
        if wait_ratio >= 0.7:
            self.effective_max_wait_ms *= 0.9

        elif fill_ratio < 0.5 and wait_ratio < 0.5:
            self.effective_max_wait_ms *= 1.1

        # 5. Keep the value within configured boundaries
        self.effective_max_wait_ms = max(
            self.min_wait_ms,
            min(
                self.effective_max_wait_ms,
                self.max_wait_ms,
            ),
        )

        logger.info(
            "adaptive_wait_updated",
            effective_max_wait_ms=self.effective_max_wait_ms,
            fill_ratio=fill_ratio,
            wait_ratio=wait_ratio,
        )
    def _get_adaptive_wait_ms(self) -> float:
        return self.effective_max_wait_ms
    
    async def _run(self) -> None:
        while True:
            # 1. Scheduler stopped and Queue empty -> exit
            if not self._running and not self._queue:
                break

            # 2. Queue empty -> wait for new requests
            if not self._queue:
                self._wakeup.clear()

                # Recheck after clearing the Event
                if not self._queue and self._running:
                    await self._wakeup.wait()

                continue

            # 3. Queue has requests
            # Calculate deadline based on the oldest request
            oldest = min(
                self._queue,
                key=lambda entry: entry.enqueued_at,
            )
            effective_wait_ms = self._get_adaptive_wait_ms()
            deadline = oldest.enqueued_at + effective_wait_ms / 1000

            # 4. If Scheduler stopped, Batch full, or deadline reached -> process
            if (
                len(self._queue) >= self.max_batch_size
                or not self._running
                or monotonic() >= deadline
            ):
                # Determine why the batch was triggered
                if not self._running:
                    trigger = "drain"
                elif len(self._queue) >= self.max_batch_size:
                    trigger = "size"
                else:
                    trigger = "time"
                entries = self._queue[:self.max_batch_size]
                del self._queue[:self.max_batch_size]

                batch = Batch(trigger=trigger, entries=entries)

                await self._process_batch(batch)
                continue

            # 5. Batch is not ready -> calculate remaining wait time
            remaining = max(
                0.0,
                deadline - monotonic(),
            )

            # 6. Reset old wakeup signal before waiting
            self._wakeup.clear()

            # 7. Recheck conditions after clearing Event
            if (
                len(self._queue) >= self.max_batch_size
                or not self._running
                or monotonic() >= deadline
            ):
                continue

            # 8. Wait for new requests or timeout
            await self._wait_for_wakeup(remaining)
            
            
    async def enqueue(
        self,
        request: CompletionRequest,
    ) -> CompletionResponse:
        """Enqueue a request and wait for its completion."""

        if not self._running:
            raise RuntimeError("BatchScheduler is not running")

        # 1. Create a Future for this request
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # 2. Create a BatchEntry
        self._seq += 1
        entry = BatchEntry(
            request=request,
            seq=self._seq,
            future=future,
        )

        # 3. Add entry to the queue
        self._queue.append(entry)

        # 4. Sort by priority (higher priority first)
        # Python's sort is stable, so equal priorities preserve FIFO order.
        self._queue.sort(
            key=lambda entry: (
                -entry.request.priority,
                entry.seq,
            )
        )

        # 5. Update queue statistics
        self._stats.max_queue_size = max(
            self._stats.max_queue_size,
            len(self._queue),
        )
        # 6. Notify the background worker
        self._wakeup.set()
        # 7. Wait for the result
        return await future
    from copy import deepcopy

    def get_stats(self) -> BatchStats:
        """Return a snapshot of scheduler statistics."""
        return deepcopy(self._stats)
    
    
    @property
    def queue_size(self) -> int:
        return len(self._queue)

    @property
    def current_max_wait_ms(self) -> float:
        return self.effective_max_wait_ms
    
    async def stop(self) -> None:
        # 1. Tell the scheduler to stop accepting new requests
        if self._running:
            self._running = False
            self._wakeup.set()

        # 2. Wait for the worker to finish processing all queued requests
        if self._task is not None:
            await self._task
            self._task = None