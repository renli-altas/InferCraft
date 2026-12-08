"""Stage 3 decode bucketing, eager fallback and static buffer reuse."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from infercraft.attention.base import AttentionMetadata
from infercraft.engine.graph import DecodeGraphRunner, batch_bucket


class TestDecodeGraphContract(unittest.TestCase):
    def test_batch_bucket_boundaries_and_nonstandard_maximum(self):
        cases = ((1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8),
                 (9, 16), (16, 16), (17, 32), (32, 32), (33, 48), (49, 64), (64, 64))
        for size, expected in cases:
            with self.subTest(size=size):
                self.assertEqual(batch_bucket(size, 64), expected)
        self.assertEqual(batch_bucket(17, 23), 23)
        self.assertEqual(batch_bucket(23, 23), 23)

    def test_invalid_batch_size_is_rejected(self):
        for size in (0, -1, 65):
            with self.subTest(size=size), self.assertRaises(ValueError):
                batch_bucket(size, 64)

    def test_prefill_falls_back_without_creating_a_graph(self):
        # The fallback must work without initializing a CUDA context.
        runner = DecodeGraphRunner.__new__(DecodeGraphRunner)
        runner.kv_cache = object()
        expected = torch.zeros((1, 4))
        runner.model = Mock(return_value=expected)
        runner.graphs = {}
        runner.replay_count = 0
        ids, positions = torch.tensor([10, 11]), torch.tensor([0, 1])
        metadata = SimpleNamespace(max_query_len=2)
        self.assertIs(runner.run(ids, positions, metadata), expected)
        runner.model.assert_called_once_with(ids, positions, runner.kv_cache, metadata)
        self.assertEqual(runner.graphs, {})
        self.assertEqual(runner.replay_count, 0)


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class TestDecodeGraphBuffers(unittest.TestCase):
    def make_runner(self, max_model_len=512):
        def model(input_ids, positions, kv_cache, attn_meta):
            # Make every copied input observable in the captured output.
            return (input_ids + positions + attn_meta.seq_len
                    + attn_meta.block_table.sum(-1)).float().unsqueeze(-1)

        return DecodeGraphRunner(model, SimpleNamespace(block_size=16), 4, max_model_len)

    def make_inputs(self, ids, positions, lengths, tables):
        batch = len(ids)
        return (
            torch.tensor(ids, device="cuda", dtype=torch.long),
            torch.tensor(positions, device="cuda", dtype=torch.long),
            AttentionMetadata(
                query_len=torch.ones(batch, device="cuda", dtype=torch.int32),
                seq_len=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                query_start_loc=torch.arange(batch + 1, device="cuda", dtype=torch.int32),
                slot_mapping=torch.arange(batch, device="cuda", dtype=torch.long),
                block_table=torch.tensor(tables, device="cuda", dtype=torch.int32),
                max_query_len=1, max_seq_len=max(lengths),
            ),
        )

    @torch.inference_mode()
    def test_replay_keeps_addresses_and_clears_old_rows_and_pages(self):
        runner = self.make_runner()
        first = self.make_inputs([11, 12, 13, 14], [20, 21, 22, 23], [21, 22, 23, 24],
                                 [[3, 4], [5, 6], [7, 8], [9, 10]])
        self.assertEqual(runner.run(*first).flatten().tolist(), [59., 66., 73., 80.])
        entry = runner.graphs[(4, 128)]
        def buffer_addresses():
            return [tensor.data_ptr() for tensor in (
                entry.input_ids, entry.positions, entry.metadata.seq_len,
                entry.metadata.slot_mapping, entry.metadata.block_table,
            )]

        addresses = buffer_addresses()

        # Batch=3 reuses batch=4's graph. The shorter page tables and missing
        # fourth request must not retain metadata from the preceding replay.
        second = self.make_inputs([101, 102, 103], [2, 3, 4], [3, 4, 5], [[2], [3], [4]])
        self.assertEqual(runner.run(*second).flatten().tolist(), [108., 112., 116.])
        self.assertIs(runner.graphs[(4, 128)], entry)
        self.assertEqual(buffer_addresses(), addresses)
        self.assertEqual(entry.input_ids.tolist(), [101, 102, 103, 0])
        self.assertEqual(entry.positions.tolist(), [2, 3, 4, 0])
        self.assertEqual(entry.metadata.seq_len.tolist(), [3, 4, 5, 1])
        self.assertEqual(entry.metadata.slot_mapping.tolist(), [0, 1, 2, -1])
        self.assertEqual(entry.metadata.block_table.tolist(),
                         [[2] + [0] * 7, [3] + [0] * 7, [4] + [0] * 7, [0] * 8])
        self.assertEqual(len(runner.graphs), 1)
        self.assertEqual(runner.replay_count, 2)

    @torch.inference_mode()
    def test_context_boundaries_and_max_model_len_clipping(self):
        cases = (
            (512, ((127, 128), (128, 128), (129, 256), (257, 512))),
            (192, ((128, 128), (129, 192), (192, 192))),
        )
        for maximum, lengths in cases:
            runner = self.make_runner(maximum)
            for length, bucket in lengths:
                with self.subTest(maximum=maximum, length=length):
                    inputs = self.make_inputs([7], [length - 1], [length],
                                              [[0] * ((length + 15) // 16)])
                    self.assertEqual(runner.run(*inputs).item(), 2 * length + 6)
                    self.assertIn((1, bucket), runner.graphs)
            self.assertEqual(set(runner.graphs), {(1, bucket) for _, bucket in lengths})
