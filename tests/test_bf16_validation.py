"""Check that BF16 validation accepts near ties and rejects meaningful errors."""

import unittest

import torch

from tests.parity._stage2_reference import assert_bf16_stability


class TestBF16Validation(unittest.TestCase):
    def test_small_error_with_a_stable_winner(self):
        ref = torch.tensor([[10., 8., -3.]])
        got = torch.tensor([[10.0625, 8., -3.]])
        metrics = assert_bf16_stability(self, got, ref)
        self.assertEqual(metrics["stable_rows"], 1)
        self.assertEqual(metrics["near_tie_changes"], 0)

    def test_near_tie_argmax_change_is_reported(self):
        ref = torch.tensor([[10., 10., 0.]])
        got = torch.tensor([[10., 10.0625, 0.]])
        metrics = assert_bf16_stability(self, got, ref)
        self.assertEqual(metrics["near_tie_rows"], 1)
        self.assertEqual(metrics["near_tie_changes"], 1)

    def test_stable_argmax_change_is_rejected_even_with_small_global_error(self):
        # A large vocabulary makes global L2/KL small. The independent ranking
        # assertion still catches a swapped, clearly separated top pair.
        ref = torch.full((1, 1002), 9.)
        ref[0, :2] = torch.tensor([10., 9.5])
        got = ref.clone()
        got[0, :2] = torch.tensor([9.7, 9.8])
        with self.assertRaisesRegex(AssertionError, "well-separated"):
            assert_bf16_stability(self, got, ref)

    def test_swapped_request_logits_are_rejected(self):
        ref = torch.tensor([[10., -10., 0.], [-10., 10., 0.]])
        with self.assertRaisesRegex(AssertionError, "scaled max error"):
            assert_bf16_stability(self, ref.flip(0), ref)

    def test_nonfinite_logits_are_rejected(self):
        ref = torch.tensor([[10., 9., 0.]])
        got = ref.clone()
        got[0, 0] = float("nan")
        with self.assertRaisesRegex(AssertionError, "nonfinite"):
            assert_bf16_stability(self, got, ref)
