"""Stage 3 prefix boundaries, hash-chain isolation and eviction ownership."""

import unittest

from infercraft.kv_cache.block_pool import BlockPool
from infercraft.kv_cache.prefix import PrefixCache


class TestPrefixCache(unittest.TestCase):
    def make_cache(self, blocks=4):
        pool = BlockPool(blocks, block_size=4)
        return PrefixCache(pool), pool

    def publish(self, cache, pool, tokens):
        blocks = [pool.allocate() for _ in range((len(tokens) + 3) // 4)]
        cache.insert(tokens, blocks)
        for block in blocks:
            pool.free(block)
        return blocks

    def test_partial_block_is_not_published(self):
        cache, pool = self.make_cache()
        blocks = self.publish(cache, pool, list(range(6)))
        self.assertIsNotNone(blocks[0].hash)
        self.assertIsNone(blocks[1].hash)
        self.assertEqual(pool.num_cached_blocks, 1)
        matched, hits = cache.match(list(range(6)) + [99])
        self.assertEqual(matched, 4)
        self.assertEqual(hits, blocks[:1])
        for block in hits:
            pool.free(block)
        self.assertEqual(pool.status()["active"], 0)

    def test_matching_always_leaves_a_token_for_logits(self):
        cache, pool = self.make_cache()
        self.publish(cache, pool, list(range(8)))
        # At an exact block boundary the last full block must be recomputed.
        for length, expected in ((1, 0), (3, 0), (4, 0), (5, 4), (8, 4), (9, 8)):
            with self.subTest(length=length):
                matched, hits = cache.match(list(range(length)))
                self.assertEqual(matched, expected)
                self.assertEqual(len(hits), expected // 4)
                for block in hits:
                    self.assertEqual(block.ref_cnt, 1)
                    pool.free(block)
        self.assertEqual(pool.status(), {"total": 4, "free": 2, "active": 0, "cached": 2})

    def test_identical_suffix_with_different_parent_does_not_hit(self):
        cache, pool = self.make_cache()
        first = [1, 2, 3, 4, 5, 6, 7, 8]
        cached = self.publish(cache, pool, first)
        other_root = self.publish(cache, pool, [9, 10, 11, 12])
        matched, hits = cache.match([9, 10, 11, 12, 5, 6, 7, 8, 99])
        self.assertEqual(matched, 4)
        self.assertEqual(hits, other_root)
        self.assertEqual([block.ref_cnt for block in cached], [0, 0])
        for block in hits:
            pool.free(block)

    def test_matching_stops_at_first_missing_block(self):
        cache, pool = self.make_cache()
        cached = self.publish(cache, pool, list(range(12)))
        matched, hits = cache.match([0, 1, 2, 3] + [99] * 4 + [8, 9, 10, 11, 12])
        self.assertEqual(matched, 4)
        self.assertEqual(hits, cached[:1])
        self.assertEqual([block.ref_cnt for block in cached], [1, 0, 0])
        for block in hits:
            pool.free(block)

    def test_evicted_parent_prevents_reusing_remaining_child(self):
        cache, pool = self.make_cache(blocks=2)
        cached = self.publish(cache, pool, list(range(8)))
        pool.evict_lru()
        reused = pool.allocate()
        self.assertEqual(reused.block_id, cached[0].block_id)
        cache.insert([10, 11, 12, 13], [reused])
        matched, hits = cache.match(list(range(9)))
        self.assertEqual((matched, hits), (0, []))
        self.assertEqual(cached[1].ref_cnt, 0)
        pool.free(reused)
        self.assertEqual(pool.status()["active"], 0)

    def test_evicting_duplicate_hash_keeps_newer_mapping(self):
        cache, pool = self.make_cache(blocks=2)
        tokens = [1, 2, 3, 4]
        old = self.publish(cache, pool, tokens)[0]
        newer = self.publish(cache, pool, tokens)[0]
        self.assertNotEqual(old.block_id, newer.block_id)
        pool.evict_lru()
        matched, hits = cache.match(tokens + [99])
        self.assertEqual(matched, 4)
        self.assertEqual(hits, [newer])
        pool.free(newer)
        self.assertEqual(pool.status(), {"total": 2, "free": 1, "active": 0, "cached": 1})
