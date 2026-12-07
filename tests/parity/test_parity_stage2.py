"""RUN_SLOW=1: strict FP32 paged-model parity with Hugging Face.

This deliberately drives ModelRunner + Scheduler directly: LLM.generate still
uses the stage 1 path and cannot establish that paged execution is correct.
Prompts use raw token IDs; all cases generate exactly 32 greedy tokens without
EOS stopping. BF16 error and ranking checks live in test_stability_stage2_bf16.
"""

import os
import unittest
from dataclasses import replace
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen" / "Qwen3-0.6B"


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "慢测试：设置 RUN_SLOW=1 打开")
@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
@unittest.skipUnless((MODEL_DIR / "config.json").is_file(), f"缺少本地权重 {MODEL_DIR}")
class TestStage2FP32Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from infercraft.config import EngineConfig
        from infercraft.device import Device
        from infercraft.config import DeviceType
        from infercraft.engine.model_runner import ModelRunner

        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        cls.addClassCleanup(torch.set_float32_matmul_precision, previous_precision)
        cls.device = Device(DeviceType.CUDA)
        cls.config = EngineConfig.from_model_dir(
            str(MODEL_DIR), max_model_len=256, max_num_seqs=4, dtype="float32"
        )
        # Fixed, small cache makes this independent of desktop GPU memory use.
        cls.config = replace(cls.config, cache=replace(cls.config.cache, num_gpu_blocks=64))
        cls.runner = ModelRunner(cls.config, cls.device)
        cls.reference_model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
        ).to(cls.device.torch_device).eval()
        assert next(cls.runner.model.parameters()).dtype == torch.float32
        assert cls.runner.kv_cache.k.dtype == torch.float32
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        base = tok("PagedAttention 的核心思想是什么？")["input_ids"]
        cls.prompts = [base, base[:1], (base * 5)[:33]]
        cls.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        cls.expected = [cls.reference_tokens(ids) for ids in cls.prompts]

    @classmethod
    def tearDownClass(cls):
        del cls.runner, cls.reference_model

    @classmethod
    @torch.inference_mode()
    def reference_tokens(cls, ids):
        inputs = torch.tensor([ids], device=cls.device.torch_device)
        return cls.reference_model.generate(
            inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=32,
            do_sample=False, eos_token_id=None, pad_token_id=cls.pad_token_id,
        )[0, len(ids):].tolist()

    def run_paged(self, prompts, *, tiny_pool=False, staggered=False):
        from infercraft.engine.protocol import SamplingParams
        from infercraft.engine.scheduler import Scheduler
        from infercraft.engine.sequence import Sequence
        from infercraft.kv_cache.block_pool import BlockPool

        runner = self.runner
        # A fresh ownership map isolates failures between cases. It addresses the
        # runner's existing physical storage; no weights or tensors are reloaded.
        original_pool = runner.block_pool
        runner.block_pool = BlockPool(4 if tiny_pool else self.config.cache.num_gpu_blocks,
                                      self.config.cache.block_size)
        pool = runner.block_pool
        scheduler = Scheduler(4, 256, pool)
        seqs = [Sequence(i, list(ids), SamplingParams(temperature=0., max_tokens=32))
                for i, ids in enumerate(prompts)]
        completed = []
        try:
            for seq in seqs[:1] if staggered else seqs:
                scheduler.add_request(seq)
            for step in range(512):
                if staggered and step == 2:
                    for seq in seqs[1:]:
                        scheduler.add_request(seq)
                if not scheduler.has_unfinished():
                    break
                batch = scheduler.schedule()
                if batch:
                    completed.extend(scheduler.update(batch, runner.run(batch)))
            self.assertFalse(scheduler.has_unfinished(), "512 轮后仍未完成")
            self.assertCountEqual([seq.seq_id for seq in completed], list(range(len(seqs))))
            self.assertEqual(pool.status(), {
                "total": pool.num_blocks, "free": pool.num_blocks, "active": 0, "cached": 0,
            })
            for seq in seqs:
                self.assertIsNone(seq.block_table)
            return seqs
        finally:
            # Avoid masking a primary assertion/model error with a cleanup error.
            runner.block_pool = original_pool

    def test_single_request_greedy_32_tokens(self):
        seqs = self.run_paged(self.prompts[:1])
        self.assertEqual(seqs[0].output_token_ids, self.expected[0])

    def test_batched_outputs_equal_individual_hf_outputs(self):
        seqs = self.run_paged(self.prompts)
        self.assertEqual([seq.output_token_ids for seq in seqs], self.expected)

    def test_requests_can_join_during_decode(self):
        seqs = self.run_paged(self.prompts, staggered=True)
        self.assertEqual([seq.output_token_ids for seq in seqs], self.expected)

    def test_forced_preemption_preserves_all_32_token_ids(self):
        # Each request fits alone in 4 pages, while three growing requests do not.
        seqs = self.run_paged([self.prompts[0]] * 3, tiny_pool=True)
        self.assertGreater(sum(seq.preempt_count for seq in seqs), 0)
        for seq in seqs:
            self.assertEqual(seq.output_token_ids, self.expected[0])

    def test_prefill_last_logits_match_hf(self):
        from infercraft.engine.protocol import SamplingParams
        from infercraft.engine.scheduler import Scheduler
        from infercraft.engine.sequence import Sequence
        from infercraft.kv_cache.block_pool import BlockPool

        runner, cfg = self.runner, self.config.model
        pool = BlockPool(self.config.cache.num_gpu_blocks, self.config.cache.block_size)
        scheduler = Scheduler(4, 256, pool)
        # unittest reports cleanup errors separately instead of masking the
        # original model/assertion traceback in a finally block.
        self.addCleanup(scheduler.abort_all)
        for i, ids in enumerate(self.prompts):
            scheduler.add_request(Sequence(i, ids, SamplingParams(max_tokens=32)))
        batch = scheduler.schedule()
        self.assertEqual(len(batch.seqs), len(self.prompts))
        got = runner.execute(batch)
        self.assertEqual(tuple(got.shape), (len(self.prompts), cfg.vocab_size))
        with torch.inference_mode():
            for row, ids in enumerate(self.prompts):
                inputs = torch.tensor([ids], device=self.device.torch_device)
                ref = self.reference_model(inputs, attention_mask=torch.ones_like(inputs),
                                           use_cache=False, logits_to_keep=1).logits[0, -1].float()
                max_diff = (got[row].float() - ref.float()).abs().max().item()
                self.assertLess(max_diff, 2e-4, f"request={row}, max|Δlogits|={max_diff:.4e}")
        scheduler.abort_all()
        self.assertEqual(pool.status()["free"], pool.num_blocks)
