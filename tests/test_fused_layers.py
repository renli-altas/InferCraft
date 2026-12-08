"""Stage 3 fused projection loading and masked/noncontiguous kernel inputs."""

import unittest

import torch
import torch.nn.functional as F

from infercraft.config import ModelConfig
from infercraft.layers.linear import swiglu
from infercraft.layers.norm import fused_rms_norm, rms_norm
from infercraft.models.qwen3 import Qwen3ForCausalLM


class TestFusedWeights(unittest.TestCase):
    @torch.inference_mode()
    def test_split_checkpoint_weights_are_used_by_merged_qkv_and_mlp(self):
        cfg = ModelConfig(
            arch="qwen3", hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            intermediate_size=12, vocab_size=16, rms_norm_eps=1e-6,
            rope_theta=10000., max_position_embeddings=16, tie_word_embeddings=False,
        )
        with torch.random.fork_rng():
            torch.manual_seed(41)
            model = Qwen3ForCausalLM(cfg, torch.device("cpu"), torch.float32)
        generator = torch.Generator().manual_seed(42)
        names_and_shapes = {
            "self_attn.q_proj": (8, 8), "self_attn.k_proj": (4, 8),
            "self_attn.v_proj": (4, 8), "mlp.gate_proj": (12, 8),
            "mlp.up_proj": (12, 8), "mlp.down_proj": (8, 12),
        }
        weights = {name: torch.randn(shape, generator=generator) * .1
                   for name, shape in names_and_shapes.items()}
        unused = model.load_weights((f"model.layers.0.{name}.weight", tensor)
                                    for name, tensor in weights.items())
        self.assertEqual(unused, set())
        x = torch.randn((7, 8), generator=generator)
        attn, mlp = model.layers[0].self_attn, model.layers[0].mlp
        expected_qkv = torch.cat([F.linear(x, weights[f"self_attn.{name}_proj"])
                                  for name in ("q", "k", "v")], dim=-1)
        torch.testing.assert_close(attn.qkv_proj(x), expected_qkv)
        gate, up = [F.linear(x, weights[f"mlp.{name}_proj"]) for name in ("gate", "up")]
        expected_mlp = F.linear(F.silu(gate) * up, weights["mlp.down_proj"])
        torch.testing.assert_close(mlp(x), expected_mlp)
        mlp.fused = False
        torch.testing.assert_close(mlp(x), expected_mlp)

    def test_cpu_fallback_preserves_residual_and_swiglu_values(self):
        x = torch.arange(12, dtype=torch.float32).reshape(2, 6) / 10
        residual = -x / 2
        weight = torch.linspace(.5, 1.5, 6)
        got, saved = fused_rms_norm(x, weight, 1e-6, residual)
        torch.testing.assert_close(saved, x + residual, rtol=0, atol=0)
        torch.testing.assert_close(got, rms_norm(x + residual, weight, 1e-6))
        gate, up = x.chunk(2, dim=-1)
        torch.testing.assert_close(swiglu(x), F.silu(gate) * up)


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class TestFusedKernelBoundaries(unittest.TestCase):
    @torch.inference_mode()
    def test_noncontiguous_inputs_and_non_power_of_two_widths(self):
        generator = torch.Generator().manual_seed(43)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn((5, 160), generator=generator).to(device="cuda", dtype=dtype)[:, ::2]
                original = x.clone()
                residual = torch.randn((5, 80), generator=generator).to(device="cuda", dtype=dtype)
                weight = torch.randn(80, generator=generator).to(device="cuda", dtype=dtype)
                self.assertFalse(x.is_contiguous())
                got, saved = fused_rms_norm(x, weight, 1e-6, residual)
                torch.testing.assert_close(saved, x + residual, rtol=0, atol=0)
                torch.testing.assert_close(got, rms_norm(x + residual, weight, 1e-6))
                torch.testing.assert_close(x, original, rtol=0, atol=0)
                packed = torch.randn((5, 148), generator=generator).to(device="cuda", dtype=dtype)[:, ::2]
                self.assertFalse(packed.is_contiguous())
                torch.testing.assert_close(swiglu(packed), swiglu(packed, fused=False))
