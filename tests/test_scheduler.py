"""Drive real scheduling with deterministic fake model tokens, entirely on CPU."""

import unittest

from infercraft.engine.protocol import FinishReason, SamplingParams
from infercraft.engine.sequence import Sequence, SequenceStatus


class TestScheduler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from infercraft.engine.scheduler import Batch, Scheduler
        from infercraft.kv_cache.block_pool import BlockPool

        cls.batch_type, cls.scheduler_type, cls.pool_type = Batch, Scheduler, BlockPool

    def make_scheduler(self, blocks=16, block_size=4, max_seqs=2, budget=8):
        pool = self.pool_type(blocks, block_size)
        scheduler = self.scheduler_type(max_seqs, budget, pool)
        return scheduler, pool

    def make_seq(self, seq_id=0, prompt_len=3, max_tokens=5, stop=()):
        return Sequence(seq_id, list(range(10, 10 + prompt_len)),
                        SamplingParams(max_tokens=max_tokens, stop_token_ids=stop))

    def assert_batch_invariants(self, scheduler, batch):
        self.assertLessEqual(len(batch.seqs), scheduler.max_num_seqs)
        self.assertEqual(len(batch.seqs), len(batch.query_lens))
        self.assertEqual(batch.num_batched_tokens, sum(batch.query_lens))
        self.assertLessEqual(batch.num_batched_tokens, scheduler.max_num_batched_tokens)
        occupied = []
        for seq in scheduler.running:
            self.assertEqual(seq.status, SequenceStatus.RUNNING)
            occupied.extend(seq.block_table.blocks)
        self.assertEqual(len(occupied), len(set(occupied)), "不同请求不能占用同一物理块")
        self.assertEqual(scheduler.block_pool.status()["active"], len(occupied))
        expected_sample_indices = []
        for i, (seq, query_len) in enumerate(zip(batch.seqs, batch.query_lens)):
            self.assertGreater(query_len, 0)
            self.assertLessEqual(query_len, seq.num_pending_tokens)
            self.assertGreaterEqual(seq.block_table.num_slots, seq.num_computed_tokens + query_len)
            if query_len == seq.num_pending_tokens:
                expected_sample_indices.append(i)
        self.assertEqual(batch.sample_indices, expected_sample_indices)

    def assert_all_free(self, pool):
        self.assertEqual(pool.status(), {
            "total": pool.num_blocks, "free": pool.num_blocks, "active": 0, "cached": 0,
        })

    def test_empty_scheduler_and_empty_batch(self):
        scheduler, pool = self.make_scheduler()
        self.assertFalse(scheduler.has_unfinished())
        batch = scheduler.schedule()
        self.assertFalse(batch)
        self.assertEqual(scheduler.update(batch, []), [])
        self.assert_all_free(pool)

    def test_initial_prefill_allocates_only_required_pages(self):
        scheduler, pool = self.make_scheduler(block_size=16, budget=32)
        seq = self.make_seq(prompt_len=16)
        scheduler.add_request(seq)
        batch = scheduler.schedule()
        self.assert_batch_invariants(scheduler, batch)
        self.assertEqual(batch.query_lens, [16])
        self.assertEqual(batch.sample_indices, [0])
        self.assertEqual(len(seq.block_table), 1)
        self.assertEqual(pool.status()["active"], 1)

    def test_running_decode_precedes_waiting_prefill_in_mixed_batch(self):
        scheduler, _ = self.make_scheduler(budget=4)
        first, second = self.make_seq(0), self.make_seq(1)
        scheduler.add_request(first)
        scheduler.add_request(second)
        batch = scheduler.schedule()
        self.assertEqual(batch.seqs, [first, second])
        self.assertEqual(batch.query_lens, [3, 1])
        self.assertEqual(batch.sample_indices, [0])
        scheduler.update(batch, [20])
        batch = scheduler.schedule()
        self.assert_batch_invariants(scheduler, batch)
        self.assertEqual(batch.seqs, [first, second])
        self.assertEqual(batch.query_lens, [1, 2])
        self.assertEqual(batch.sample_indices, [0, 1])

    def test_finished_request_releases_pages_and_admits_new_request(self):
        scheduler, pool = self.make_scheduler(max_seqs=1)
        first = self.make_seq(0, prompt_len=2, max_tokens=2)
        second = self.make_seq(1, prompt_len=2, max_tokens=1)
        scheduler.add_request(first)
        scheduler.update(scheduler.schedule(), [20])
        scheduler.add_request(second)  # Arrives while the first request is running.
        batch = scheduler.schedule()
        self.assertEqual(batch.seqs, [first])
        self.assertEqual(scheduler.update(batch, [21]), [first])
        self.assertIsNone(first.block_table)
        self.assertEqual(first.output_token_ids, [20, 21])
        batch = scheduler.schedule()
        self.assertEqual(batch.seqs, [second])
        self.assertEqual(scheduler.update(batch, [30]), [second])
        self.assertFalse(scheduler.has_unfinished())
        self.assert_all_free(pool)

    def test_decode_grows_page_table_at_the_actual_kv_boundary(self):
        scheduler, _ = self.make_scheduler()
        seq = self.make_seq(max_tokens=4)
        scheduler.add_request(seq)
        scheduler.update(scheduler.schedule(), [20])
        self.assertEqual(len(seq.block_table), 1)  # Three prompt tokens in KV.
        scheduler.update(scheduler.schedule(), [21])
        self.assertEqual(len(seq.block_table), 1)  # Four tokens in KV.
        batch = scheduler.schedule()
        self.assertEqual(len(seq.block_table), 2)  # Fifth KV token needs a new page.
        self.assert_batch_invariants(scheduler, batch)
        scheduler.update(batch, [22])
        self.assertEqual(seq.num_computed_tokens, 5)

    def test_partial_recomputation_does_not_sample_until_logical_end(self):
        scheduler, _ = self.make_scheduler(budget=4)
        seq = self.make_seq(prompt_len=4, max_tokens=8)
        seq.output_token_ids = [20, 21, 22]
        seq.preempt_count = 1
        scheduler.add_request(seq)
        batch = scheduler.schedule()
        self.assertEqual(batch.query_lens, [4])
        self.assertEqual(batch.sample_indices, [])
        self.assertEqual(scheduler.update(batch, []), [])
        self.assertEqual(seq.num_computed_tokens, 4)
        self.assertEqual(seq.output_token_ids, [20, 21, 22])
        batch = scheduler.schedule()
        self.assertEqual(batch.query_lens, [3])
        self.assertEqual(batch.sample_indices, [0])
        scheduler.update(batch, [23])
        self.assertEqual(seq.num_computed_tokens, 7)
        self.assertEqual(seq.output_token_ids, [20, 21, 22, 23])

    def test_stop_token_is_omitted_and_pages_are_released(self):
        scheduler, pool = self.make_scheduler()
        seq = self.make_seq(stop=(99,))
        scheduler.add_request(seq)
        scheduler.update(scheduler.schedule(), [20])
        self.assertEqual(scheduler.update(scheduler.schedule(), [99]), [seq])
        self.assertEqual(seq.output_token_ids, [20])
        self.assertEqual(seq.finish_reason, FinishReason.STOP)
        self.assertIsNone(seq.block_table)
        self.assert_all_free(pool)

    def test_invalid_sample_count_is_rejected_before_mutating_state(self):
        scheduler, _ = self.make_scheduler()
        seq = self.make_seq()
        scheduler.add_request(seq)
        batch = scheduler.schedule()
        with self.assertRaises(ValueError):
            scheduler.update(batch, [])
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.output_token_ids, [])

    def test_tiny_pool_forces_preemption_and_preserves_exact_outputs(self):
        scheduler, pool = self.make_scheduler(blocks=3, budget=8)
        seqs = [self.make_seq(i, prompt_len=4, max_tokens=5) for i in range(2)]
        for seq in seqs:
            scheduler.add_request(seq)
        completed = []
        for _ in range(128):
            if not scheduler.has_unfinished():
                break
            before = {seq.seq_id: list(seq.output_token_ids) for seq in seqs}
            batch = scheduler.schedule()
            for seq in seqs:
                self.assertEqual(seq.output_token_ids, before[seq.seq_id],
                                 "调度或抢占不能丢弃已生成的 token")
            self.assert_batch_invariants(scheduler, batch)
            tokens = [100 + batch.seqs[i].seq_id * 10 + batch.seqs[i].num_output_tokens
                      for i in batch.sample_indices]
            completed.extend(scheduler.update(batch, tokens))
        self.assertFalse(scheduler.has_unfinished(), "128 轮后仍未结束，可能存在抢占活锁")
        self.assertGreater(sum(seq.preempt_count for seq in seqs), 0)
        self.assertCountEqual([seq.seq_id for seq in completed], [0, 1])
        for seq in seqs:
            self.assertEqual(seq.output_token_ids, [100 + seq.seq_id * 10 + i for i in range(5)])
            self.assertIsNone(seq.block_table)
        self.assert_all_free(pool)

    def test_abort_releases_running_and_waiting_requests(self):
        scheduler, pool = self.make_scheduler(max_seqs=1)
        seqs = [self.make_seq(i) for i in range(2)]
        for seq in seqs:
            scheduler.add_request(seq)
        scheduler.update(scheduler.schedule(), [20])
        scheduler.abort_all()
        for seq in seqs:
            self.assertEqual(seq.status, SequenceStatus.ABORTED)
            self.assertEqual(seq.finish_reason, FinishReason.ABORT)
            self.assertIsNone(seq.block_table)
        self.assertFalse(scheduler.has_unfinished())
        self.assert_all_free(pool)
        scheduler.abort_all()  # Empty cancellation is safe.

    def test_duplicate_and_nonwaiting_requests_are_rejected(self):
        scheduler, _ = self.make_scheduler()
        scheduler.add_request(self.make_seq(0))
        with self.assertRaises(ValueError):
            scheduler.add_request(self.make_seq(0))
        seq = self.make_seq(1)
        seq.mark_running()
        with self.assertRaises(ValueError):
            scheduler.add_request(seq)

    def test_oversized_or_empty_requests_are_rejected(self):
        for prompt_len, max_tokens in ((0, 1), (13, 1), (3, 11)):
            scheduler, _ = self.make_scheduler(blocks=3, budget=8)
            with self.subTest(prompt_len=prompt_len, max_tokens=max_tokens):
                with self.assertRaises(ValueError):
                    scheduler.add_request(self.make_seq(prompt_len=prompt_len, max_tokens=max_tokens))

    def test_nonpositive_scheduler_limits_are_rejected(self):
        for max_seqs, budget in ((0, 8), (-1, 8), (2, 0), (2, -1)):
            with self.subTest(max_seqs=max_seqs, budget=budget), self.assertRaises(ValueError):
                self.make_scheduler(max_seqs=max_seqs, budget=budget)
