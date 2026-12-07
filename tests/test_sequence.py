"""Request state, computed KV length, and recomputation semantics."""

import unittest

from infercraft.engine.protocol import FinishReason, SamplingParams
from infercraft.engine.sequence import Sequence, SequenceStatus
from infercraft.kv_cache.block import BlockTable


class TestSequence(unittest.TestCase):
    def make_sequence(self, **params):
        return Sequence(0, [10, 11, 12], SamplingParams(max_tokens=3, **params))

    def test_lengths_separate_logical_tokens_from_computed_kv(self):
        seq = self.make_sequence()
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.num_pending_tokens, 3)
        self.assertEqual(seq.last_token_id, 12)
        seq.mark_running()
        seq.num_computed_tokens = 3
        self.assertIsNone(seq.append_token(20))
        self.assertEqual(seq.num_prompt_tokens, 3)
        self.assertEqual(seq.num_output_tokens, 1)
        self.assertEqual(seq.total_tokens, 4)
        self.assertEqual(seq.num_computed_tokens, 3)
        self.assertEqual(seq.num_pending_tokens, 1)
        self.assertEqual(seq.last_token_id, 20)
        self.assertEqual(seq.all_token_ids, [10, 11, 12, 20])

    def test_length_termination(self):
        seq = self.make_sequence()
        seq.mark_running()
        self.assertIsNone(seq.append_token(20))
        self.assertIsNone(seq.append_token(21))
        self.assertEqual(seq.append_token(22), FinishReason.LENGTH)
        self.assertEqual(seq.finish_reason, FinishReason.LENGTH)
        self.assertEqual(seq.status, SequenceStatus.FINISHED_LENGTH)
        self.assertTrue(seq.is_finished)

    def test_stop_token_termination(self):
        seq = self.make_sequence(stop_token_ids=(99,))
        seq.mark_running()
        self.assertEqual(seq.append_token(99), FinishReason.STOP)
        self.assertEqual(seq.status, SequenceStatus.FINISHED_STOPPED)
        self.assertEqual(seq.finish_reason, FinishReason.STOP)

    def test_abort_reason_uses_public_protocol_enum(self):
        seq = self.make_sequence()
        seq.mark_running()
        seq.finish(FinishReason.ABORT)
        self.assertEqual(seq.status, SequenceStatus.ABORTED)
        self.assertTrue(seq.is_finished)

    def test_preemption_preserves_outputs_and_resets_kv_progress(self):
        seq = self.make_sequence()
        seq.mark_running()
        seq.append_token(20)
        seq.num_computed_tokens = 3
        seq.block_table = BlockTable(16, blocks=[5])
        seq.preempt(preserve_output=True)
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.output_token_ids, [20])
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.num_pending_tokens, 4)
        self.assertEqual(seq.preempt_count, 1)
        self.assertIsNone(seq.block_table)
        seq.mark_running()
        self.assertEqual(seq.status, SequenceStatus.RUNNING)

    def test_preemption_can_discard_outputs(self):
        seq = self.make_sequence()
        seq.mark_running()
        seq.append_token(20)
        seq.preempt()
        self.assertEqual(seq.output_token_ids, [])
        self.assertEqual(seq.num_pending_tokens, 3)

    def test_finished_request_cannot_be_reused(self):
        seq = self.make_sequence(stop_token_ids=(99,))
        seq.mark_running()
        seq.append_token(99)
        with self.assertRaises(RuntimeError):
            seq.append_token(20)
        with self.assertRaises(RuntimeError):
            seq.mark_running()
        with self.assertRaises(RuntimeError):
            seq.finish(FinishReason.LENGTH)
        seq.preempt(preserve_output=True)
        self.assertEqual(seq.status, SequenceStatus.FINISHED_STOPPED)
        self.assertEqual(seq.preempt_count, 0)

    def test_requests_do_not_share_mutable_defaults(self):
        first, second = self.make_sequence(), self.make_sequence()
        first.output_token_ids.append(20)
        self.assertEqual(second.output_token_ids, [])
