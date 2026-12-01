from src.core.serving.kv_cache import KVCacheManager
import time
import pytest

def test_make_prefix_key_consistency():
    manager = KVCacheManager()

    block_text = "token1 token2 token3"
    parent_hash = "ROOT"

    hash_1 = manager.make_prefix_key(block_text, parent_hash)
    hash_2 = manager.make_prefix_key(block_text, parent_hash)

    assert hash_1 == hash_2
    
def test_make_prefix_key_different_parent():
    manager = KVCacheManager()

    hash_1 = manager.make_prefix_key(
        block_text="token1 token2",
        parent_hash="parent_A",
    )

    hash_2 = manager.make_prefix_key(
        block_text="token1 token2",
        parent_hash="parent_B",
    )

    assert hash_1 != hash_2
    
def test_lookup_existing_entry():
    manager = KVCacheManager()

    block_hash = "hash_123"

    stored_entry = manager.store(
        block_hash=block_hash,
        block_text="token1 token2",
        token_count=2,
        memory_mb=0.02,
    )

    entry = manager.lookup(block_hash)

    assert entry is not None
    assert entry == stored_entry
    assert entry.block_hash == block_hash
    
def test_lookup_missing_entry():
    manager = KVCacheManager()

    entry = manager.lookup("nonexistent_hash")

    assert entry is None
    
def test_lookup_updates_last_accessed():
    manager = KVCacheManager()

    entry = manager.store(
        block_hash="hash_123",
        block_text="token1 token2",
        token_count=2,
        memory_mb=0.02,
    )

    old_time = entry.last_accessed

    time.sleep(0.01)

    manager.lookup("hash_123")

    assert entry.last_accessed > old_time
    
def test_store_duplicate_key_does_not_increase_memory():
    manager = KVCacheManager()

    entry_1 = manager.store(
        block_hash="hash_123",
        block_text="token1 token2",
        token_count=2,
        memory_mb=0.02,
    )

    entry_2 = manager.store(
        block_hash="hash_123",
        block_text="token1 token2",
        token_count=2,
        memory_mb=0.02,
    )

    assert entry_1 is entry_2
    assert len(manager._cache) == 1
    assert manager._memory_used_mb == 0.02
    
def test_evict_least_recently_used():
        manager = KVCacheManager()

        entry_1 = manager.store(
            block_hash="hash_1",
            block_text="block 1",
            token_count=64,
            memory_mb=0.64,
        )

        entry_2 = manager.store(
            block_hash="hash_2",
            block_text="block 2",
            token_count=64,
            memory_mb=0.64,
        )

        # Access entry_1 to make it more recently used
        manager.lookup("hash_1")

        evicted_entry = manager.evict()

        assert evicted_entry is entry_2
        assert "hash_2" not in manager._cache
        assert "hash_1" in manager._cache
        
def test_store_evicts_when_memory_is_full():
    manager = KVCacheManager(max_memory_mb=1.0)

    manager.store(
        block_hash="hash_1",
        block_text="block 1",
        token_count=64,
        memory_mb=0.6,
    )

    manager.store(
        block_hash="hash_2",
        block_text="block 2",
        token_count=64,
        memory_mb=0.4,
    )

    # Cache is full (1.0 MB)
    # Adding another entry requires eviction
    entry_3 = manager.store(
        block_hash="hash_3",
        block_text="block 3",
        token_count=64,
        memory_mb=0.5,
    )

    assert entry_3.block_hash == "hash_3"
    assert "hash_3" in manager._cache
    assert manager._memory_used_mb == pytest.approx(0.9)
    assert len(manager._cache) == 2
    
def test_split_into_blocks():
    manager = KVCacheManager(block_size=4)

    prompt = " ".join(f"token{i}" for i in range(10))

    blocks = manager._split_into_blocks(prompt)

    assert len(blocks) == 2
    assert blocks[0] == "token0 token1 token2 token3"
    assert blocks[1] == "token4 token5 token6 token7"
    
def test_lookup_longest_prefix_cache_miss():
    manager = KVCacheManager(block_size=4)

    prompt = "token1 token2 token3 token4 token5 token6"

    result = manager.lookup_longest_prefix(prompt)

    assert result.total_tokens == 6
    assert result.cached_tokens == 0
    assert result.remaining_tokens == 6
    assert result.cache_entry is None
    
def test_lookup_longest_prefix_partial_hit():
    manager = KVCacheManager(block_size=4)

    prompt = " ".join(f"token{i}" for i in range(8))

    # Cache only the first block
    first_block = "token0 token1 token2 token3"
    first_hash = manager.make_prefix_key(
        block_text=first_block,
        parent_hash="ROOT",
    )

    manager.store(
        block_hash=first_hash,
        block_text=first_block,
        token_count=4,
        memory_mb=0.04,
    )

    result = manager.lookup_longest_prefix(prompt)

    assert result.total_tokens == 8
    assert result.cached_tokens == 4
    assert result.remaining_tokens == 4
    assert result.cache_entry.block_hash == first_hash
    
def test_lookup_longest_prefix_full_hit():
    manager = KVCacheManager(block_size=4)

    prompt = " ".join(f"token{i}" for i in range(8))

    block_0 = "token0 token1 token2 token3"
    block_1 = "token4 token5 token6 token7"

    hash_0 = manager.make_prefix_key(
        block_text=block_0,
        parent_hash="ROOT",
    )

    hash_1 = manager.make_prefix_key(
        block_text=block_1,
        parent_hash=hash_0,
    )

    manager.store(
        block_hash=hash_0,
        block_text=block_0,
        token_count=4,
        memory_mb=0.04,
    )

    manager.store(
        block_hash=hash_1,
        block_text=block_1,
        token_count=4,
        memory_mb=0.04,
    )

    result = manager.lookup_longest_prefix(prompt)

    assert result.total_tokens == 8
    assert result.cached_tokens == 8
    assert result.remaining_tokens == 0
    assert result.cache_entry is not None
    assert result.cache_entry.block_hash == hash_1
    
def test_lookup_longest_prefix_stops_at_first_miss():
    manager = KVCacheManager(block_size=4)

    block_0 = "token0 token1 token2 token3"
    block_1 = "token4 token5 token6 token7"

    hash_0 = manager.make_prefix_key(
        block_text=block_0,
        parent_hash="ROOT",
    )

    hash_1 = manager.make_prefix_key(
        block_text=block_1,
        parent_hash=hash_0,
    )

    # Store only block_1, but not block_0
    manager.store(
        block_hash=hash_1,
        block_text=block_1,
        token_count=4,
        memory_mb=0.04,
    )

    prompt = f"{block_0} {block_1}"

    result = manager.lookup_longest_prefix(prompt)

    assert result.cached_tokens == 0
    assert result.remaining_tokens == 8
    assert result.cache_entry is None
    
def test_lookup_longest_prefix_updates_stats_on_miss():
    manager = KVCacheManager(block_size=4)

    prompt = "token1 token2 token3 token4 token5"

    result = manager.lookup_longest_prefix(prompt)
    stats = manager.get_stats()

    assert result.cached_tokens == 0

    assert stats.total_lookups == 1
    assert stats.cache_hits == 0
    assert stats.total_tokens == 5
    assert stats.tokens_saved == 0

    assert stats.hit_rate == 0.0
    assert stats.tokens_saved_ratio == 0.0
    
def test_lookup_longest_prefix_updates_stats_on_hit():
    manager = KVCacheManager(block_size=4)

    prompt = "token0 token1 token2 token3 token4 token5"

    block_0 = "token0 token1 token2 token3"
    hash_0 = manager.make_prefix_key(
        block_text=block_0,
        parent_hash="ROOT",
    )

    manager.store(
        block_hash=hash_0,
        block_text=block_0,
        token_count=4,
        memory_mb=0.04,
    )

    manager.lookup_longest_prefix(prompt)
    stats = manager.get_stats()

    assert stats.total_lookups == 1
    assert stats.cache_hits == 1
    assert stats.total_tokens == 6
    assert stats.tokens_saved == 4

    assert stats.hit_rate == 1.0
    assert stats.tokens_saved_ratio == pytest.approx(4 / 6)
    
def test_lookup_longest_prefix_stats_accumulate():
    manager = KVCacheManager(block_size=4)

    prompt_1 = "token0 token1 token2 token3"
    prompt_2 = "token4 token5"

    manager.lookup_longest_prefix(prompt_1)
    manager.lookup_longest_prefix(prompt_2)

    stats = manager.get_stats()

    assert stats.total_lookups == 2
    assert stats.cache_hits == 0
    assert stats.total_tokens == 6
    assert stats.tokens_saved == 0

    assert stats.hit_rate == 0.0
    assert stats.tokens_saved_ratio == 0.0
    
def test_store_prefixes():
    manager = KVCacheManager(
        block_size=4,
        memory_per_token_mb=0.01,
    )

    prompt = " ".join(f"token{i}" for i in range(10))

    entries = manager.store_prefixes(prompt)

    assert len(entries) == 2
    assert len(manager._cache) == 2

    assert entries[0].token_count == 4
    assert entries[1].token_count == 4

    assert entries[0].block_text == "token0 token1 token2 token3"
    assert entries[1].block_text == "token4 token5 token6 token7"

    assert manager._memory_used_mb == pytest.approx(0.08)
    
def test_store_prefixes_skips_cached_blocks():
    manager = KVCacheManager(
        block_size=4,
        memory_per_token_mb=0.01,
    )

    prompt = " ".join(f"token{i}" for i in range(12))

    entries = manager.store_prefixes(
        prompt,
        cached_tokens=8,
    )

    assert len(entries) == 1
    assert len(manager._cache) == 1

    assert entries[0].block_text == "token8 token9 token10 token11"
    assert entries[0].token_count == 4

    assert manager._memory_used_mb == pytest.approx(0.04)