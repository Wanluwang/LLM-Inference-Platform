import hashlib
import time

from dataclasses import dataclass, field


@dataclass
class CacheEntry:
    block_hash: str
    block_text: str
    token_count: int
    memory_mb: float

    created_at: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_accessed = time.monotonic()


@dataclass
class CacheStats:
    total_lookups: int = 0
    cache_hits: int = 0
    total_tokens: int = 0
    tokens_saved: int = 0

    @property
    def hit_rate(self) -> float:
        if self.total_lookups == 0:
            return 0.0
        return self.cache_hits / self.total_lookups

    @property
    def tokens_saved_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.tokens_saved / self.total_tokens

@dataclass
class PrefixMatch:
    total_tokens: int
    cached_tokens: int
    remaining_tokens: int
    cache_entry: CacheEntry | None = None
    
class KVCacheManager:
    def __init__(
        self,
        max_memory_mb: float = 1024.0,
        block_size: int = 64,
        memory_per_token_mb: float = 0.01,
    ):
        self.max_memory_mb = max_memory_mb
        self.block_size = block_size
        self.memory_per_token_mb = memory_per_token_mb

        self._cache: dict[str, CacheEntry] = {}
        self._memory_used_mb = 0.0

        self._stats = CacheStats()
        
        
    def make_prefix_key(
        self,
        block_text: str,
        parent_hash: str,
    ) -> str:
        content = f"{parent_hash}:{block_text}"

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()
        
    def lookup(self, block_hash: str) -> CacheEntry | None:
        entry = self._cache.get(block_hash)

        if entry is None:
            return None

        entry.touch()
        return entry
    
    def store(
        self,
        block_hash: str,
        block_text: str,
        token_count: int,
        memory_mb: float,
    ) -> CacheEntry:

        if token_count < 0:
            raise ValueError("token_count cannot be negative")

        if memory_mb < 0:
            raise ValueError("memory_mb cannot be negative")

        if memory_mb > self.max_memory_mb:
            raise ValueError("Block exceeds maximum cache capacity")

        if block_hash in self._cache:
            entry = self._cache[block_hash]
            entry.touch()
            return entry

        while self._memory_used_mb + memory_mb > self.max_memory_mb:
            self.evict()

        entry = CacheEntry(
            block_hash=block_hash,
            block_text=block_text,
            token_count=token_count,
            memory_mb=memory_mb,
        )

        self._cache[block_hash] = entry
        self._memory_used_mb += memory_mb

        return entry
    
    def evict(self) -> CacheEntry:
        if not self._cache:
            raise RuntimeError("Cache is empty, nothing to evict")

        lru_key = min(
            self._cache,
            key=lambda key: self._cache[key].last_accessed,
        )

        entry = self._cache.pop(lru_key)
        self._memory_used_mb -= entry.memory_mb

        return entry
    
    def _split_into_blocks(
        self,
        prompt: str,
    ) -> list[str]:
        tokens = prompt.split()
        blocks = []

        for i in range(0, len(tokens), self.block_size):
            block_tokens = tokens[i : i + self.block_size]

            if len(block_tokens) < self.block_size:
                break

            blocks.append(" ".join(block_tokens))

        return blocks
    
    def lookup_longest_prefix(self, prompt: str, model_id: str | None = None) -> PrefixMatch:
        blocks = self._split_into_blocks(prompt)

        self._stats.total_lookups += 1
        self._stats.total_tokens += len(prompt.split())

        parent_hash = "ROOT" if model_id is None else f"ROOT:{model_id}"
        cached_tokens = 0
        last_entry = None

        for block in blocks:
            block_hash = self.make_prefix_key(
                block_text=block,
                parent_hash=parent_hash,
            )

            entry = self.lookup(block_hash)

            if entry is None:
                break

            cached_tokens += entry.token_count
            last_entry = entry
            parent_hash = block_hash

        if cached_tokens > 0:
            self._stats.cache_hits += 1
            self._stats.tokens_saved += cached_tokens

        total_tokens = len(prompt.split())

        return PrefixMatch(
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            remaining_tokens=total_tokens - cached_tokens,
            cache_entry=last_entry,
        )
    
    def store_prefixes(
        self,
        prompt: str,
        cached_tokens: int = 0,
        model_id: str | None = None,
    ) -> list[CacheEntry]:
        blocks = self._split_into_blocks(prompt)

        if cached_tokens % self.block_size != 0:
            raise ValueError(
                "cached_tokens must be a multiple of block_size"
            )

        parent_hash = "ROOT" if model_id is None else f"ROOT:{model_id}"
        new_entries = []

        for i, block in enumerate(blocks):
            block_hash = self.make_prefix_key(
                block_text=block,
                parent_hash=parent_hash,
            )

            if i * self.block_size < cached_tokens:
                parent_hash = block_hash
                continue

            memory_mb = self.block_size * self.memory_per_token_mb

            entry = self.store(
                block_hash=block_hash,
                block_text=block,
                token_count=self.block_size,
                memory_mb=memory_mb,
            )

            new_entries.append(entry)
            parent_hash = block_hash

        return new_entries
    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def memory_used_mb(self) -> float:
        return self._memory_used_mb
    def get_stats(self) -> CacheStats:
        return self._stats