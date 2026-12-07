"""Logical-to-physical KV addressing, without a model or GPU."""

import unittest

from infercraft.kv_cache.block import BlockStatus, BlockTable, KVCacheBlock


class TestBlock(unittest.TestCase):
    def test_new_block_is_free(self):
        block = KVCacheBlock(block_id=3)
        self.assertEqual(block.status, BlockStatus.FREE)
        self.assertEqual(block.ref_cnt, 0)
        self.assertIsNone(block.hash)
        self.assertFalse(block.is_evictable)

    def test_negative_block_id_is_rejected(self):
        with self.assertRaises(ValueError):
            KVCacheBlock(block_id=-1)

    def test_only_unreferenced_cached_blocks_are_evictable(self):
        for status in BlockStatus:
            for refs in (0, 1, 2):
                with self.subTest(status=status, refs=refs):
                    block = KVCacheBlock(0, status=status, ref_cnt=refs)
                    self.assertEqual(
                        block.is_evictable, status == BlockStatus.CACHED and refs == 0
                    )


class TestBlockTable(unittest.TestCase):
    def test_required_blocks_at_page_boundaries(self):
        table = BlockTable(block_size=16)
        for length, expected in ((0, 0), (1, 1), (15, 1), (16, 1), (17, 2), (1000, 63)):
            with self.subTest(length=length):
                self.assertEqual(table.required_blocks(length), expected)
        with self.assertRaises(ValueError):
            table.required_blocks(-1)

    def test_append_and_independent_default_tables(self):
        first, second = BlockTable(16), BlockTable(16)
        first.append(7)
        first.append(2)
        self.assertEqual(first.blocks, [7, 2])
        self.assertEqual(len(first), 2)
        self.assertEqual(first.num_slots, 32)
        self.assertEqual(second.blocks, [])

    def test_slot_mapping_uses_physical_pages_and_offsets(self):
        table = BlockTable(16, blocks=[7, 2, 9])
        self.assertEqual(table.slot_mapping(0, 3), [112, 113, 114])
        self.assertEqual(table.slot_mapping(14, 5), [126, 127, 32, 33, 34])
        self.assertEqual(table.slot_mapping(16, 17), list(range(32, 48)) + [144])

    def test_empty_ranges_include_end_of_capacity(self):
        self.assertEqual(BlockTable(16).slot_mapping(0, 0), [])
        self.assertEqual(BlockTable(16, blocks=[5]).slot_mapping(16, 0), [])

    def test_invalid_slot_ranges_are_rejected(self):
        table = BlockTable(16, blocks=[5])
        for start, count in ((-1, 1), (0, -1)):
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                table.slot_mapping(start, count)
        for start, count in ((0, 17), (16, 1), (17, 0)):
            with self.subTest(start=start, count=count), self.assertRaises(IndexError):
                table.slot_mapping(start, count)
