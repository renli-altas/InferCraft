"""Stage 2 block ownership and leak checks; prefix caching belongs to stage 3."""

import random
import unittest

from infercraft.kv_cache.block import BlockStatus


class TestBlockPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Implementation import errors must be reported as errors, never skipped.
        from infercraft.kv_cache.block_pool import BlockPool

        cls.pool_type = BlockPool

    def assert_pool(self, pool, active_ids):
        stats = pool.status()
        self.assertEqual(stats, {
            "total": pool.num_blocks,
            "free": pool.num_blocks - len(active_ids),
            "active": len(active_ids),
            "cached": 0,
        })
        self.assertEqual(pool.num_free_blocks, stats["free"])
        self.assertEqual(pool.num_cached_blocks, 0)
        for block_id in range(pool.num_blocks):
            block = pool.get_block(block_id)
            self.assertEqual(block.ref_cnt, int(block_id in active_ids))
            expected = BlockStatus.ACTIVE if block_id in active_ids else BlockStatus.FREE
            self.assertEqual(block.status, expected)

    def test_new_pool_is_entirely_free(self):
        self.assert_pool(self.pool_type(4, 16), set())

    def test_allocate_release_and_reuse(self):
        pool = self.pool_type(3, 16)
        blocks = [pool.allocate() for _ in range(3)]
        ids = {b.block_id for b in blocks}
        self.assertEqual(len(ids), 3)
        self.assert_pool(pool, ids)
        for block in blocks:
            self.assertIs(pool.get_block(block.block_id), block)
        pool.free(blocks[1])
        self.assert_pool(pool, ids - {blocks[1].block_id})
        reused = pool.allocate()
        self.assertEqual(reused.block_id, blocks[1].block_id)
        self.assert_pool(pool, ids)
        for block in blocks:
            pool.free(block)
        self.assert_pool(pool, set())

    def test_exhaustion_does_not_change_ownership(self):
        pool = self.pool_type(1, 16)
        block = pool.allocate()
        with self.assertRaises(RuntimeError):
            pool.allocate()
        self.assert_pool(pool, {block.block_id})

    def test_double_free_is_rejected_without_corrupting_counts(self):
        pool = self.pool_type(1, 16)
        block = pool.allocate()
        pool.free(block)
        with self.assertRaises(ValueError):
            pool.free(block)
        self.assert_pool(pool, set())

    def test_get_block_bounds(self):
        pool = self.pool_type(2, 16)
        for block_id in (-1, 2):
            with self.subTest(block_id=block_id), self.assertRaises(ValueError):
                pool.get_block(block_id)

    def test_randomized_allocation_preserves_invariants(self):
        rng = random.Random(2026)
        pool = self.pool_type(8, 16)
        active = {}
        for _ in range(200):
            if active and (len(active) == 8 or rng.random() < 0.5):
                block_id = rng.choice(sorted(active))
                pool.free(active.pop(block_id))
            else:
                block = pool.allocate()
                self.assertNotIn(block.block_id, active)
                active[block.block_id] = block
            self.assert_pool(pool, set(active))
        for block in active.values():
            pool.free(block)
        self.assert_pool(pool, set())

    def test_nonpositive_dimensions_are_rejected(self):
        for blocks, size in ((0, 16), (-1, 16), (2, 0), (2, -1)):
            with self.subTest(blocks=blocks, size=size), self.assertRaises(ValueError):
                self.pool_type(blocks, size)
