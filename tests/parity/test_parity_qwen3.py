
from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen" / "Qwen3-0.6B"
RUN_SLOW = os.environ.get("RUN_SLOW") == "1"


@unittest.skipUnless(RUN_SLOW, "慢测试：设置 RUN_SLOW=1 打开")
@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
@unittest.skipUnless(MODEL_DIR.exists(), f"缺少本地权重 {MODEL_DIR}")
class TestParityWithHF(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        cls.prompt = "PagedAttention 的核心思想是什么？"
        cls.ids = cls.tok(cls.prompt)["input_ids"]

    def test_prefill_last_logits(self) -> None:
        from transformers import AutoModelForCausalLM

        from infercraft.attention.naive import NaiveKVCache
        from infercraft.models.qwen3 import Qwen3ForCausalLM

        device = torch.device("cuda:0")
        dtype = torch.bfloat16

        hf = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), dtype=dtype, device_map=None
        ).to(device).eval()
        ids = torch.tensor([self.ids], device=device)
        with torch.inference_mode():
            ref = hf(ids).logits[0, -1].float()

        ours = Qwen3ForCausalLM.from_pretrained(str(MODEL_DIR), device, dtype)
        # Stage 1 compares the original SDPA path without stage 3 fusion.
        ours.set_fused_ops(False)
        cache = NaiveKVCache(
            ours.config.num_hidden_layers,
            len(self.ids),
            ours.config.num_key_value_heads,
            ours.config.head_dim,
            device,
            dtype,
        )
        with torch.inference_mode():
            got = ours(
                ids[0], torch.arange(len(self.ids), device=device), cache
            )[0]

        max_diff = (got - ref).abs().max().item()
        self.assertLess(max_diff, 2e-2, f"logits 最大偏差 {max_diff:.4e}")

    def test_greedy_32_tokens(self) -> None:
        """greedy 32 token 应逐 token 一致（bf16 下允许 logits 有微差，argmax 一致即可）。"""
        from transformers import AutoModelForCausalLM

        from infercraft.engine.protocol import SamplingParams
        from infercraft.llm import LLM

        device = torch.device("cuda:0")
        hf = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), dtype=torch.bfloat16, device_map=None
        ).to(device).eval()
        ids = torch.tensor([self.ids], device=device)
        with torch.inference_mode():
            ref_tokens = hf.generate(
                ids, max_new_tokens=32, do_sample=False, pad_token_id=self.tok.eos_token_id
            )[0, len(self.ids) :].tolist()

        llm = LLM(str(MODEL_DIR), device="cuda", backend="naive", enable_fused_ops=False)
        out = llm.generate(
            [self.prompt], SamplingParams(temperature=0.0, max_tokens=32)
        )[0].outputs[0].token_ids
        self.assertEqual(out, ref_tokens)


if __name__ == "__main__":
    unittest.main()
