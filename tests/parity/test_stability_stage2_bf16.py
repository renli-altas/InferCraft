"""RUN_SLOW=1: BF16 error and ranking stability at matched prefixes/batch shapes.

Reference tokens advance both paths. A near-tie argmax disagreement therefore
does not turn the next iteration into a comparison of unrelated continuations.
The SDPA reference has independent physical KV tensors, including during replay.
"""

import json
import os
from pathlib import Path
import unittest
from dataclasses import replace

import torch

from ._stage2_reference import PagedSDPAReference, assert_bf16_stability

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen" / "Qwen3-0.6B"


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "慢测试：设置 RUN_SLOW=1 打开")
@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
@unittest.skipUnless((MODEL_DIR / "config.json").is_file(), f"缺少本地权重 {MODEL_DIR}")
class TestStage2BF16Stability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        from infercraft.config import DeviceType, EngineConfig
        from infercraft.device import Device
        from infercraft.engine.model_runner import ModelRunner
        from infercraft.kv_cache.paged_pool import PagedKVCachePool

        # Keep the stage 2 input trajectory: this comparison isolates paged
        # attention, while stage 3 fusion is checked separately.
        config = EngineConfig.from_model_dir(
            str(MODEL_DIR), dtype="bfloat16", max_model_len=256,
            max_num_seqs=4, enable_fused_ops=False,
        )
        config = replace(config, cache=replace(config.cache, num_gpu_blocks=64))
        cls.runner = ModelRunner(config, Device(DeviceType.CUDA))
        cfg = config.model
        cls.reference_cache = PagedKVCachePool(
            cfg.num_hidden_layers, 64, config.cache.block_size, cfg.num_key_value_heads,
            cfg.head_dim, torch.bfloat16, cls.runner.device.torch_device,
        )
        cls.reference_backend = PagedSDPAReference()
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        base = tokenizer("PagedAttention 的核心思想是什么？")["input_ids"]
        cls.prompts = [base, base[:1], (base*5)[:33]]
        cls.metrics = {}

    @classmethod
    def tearDownClass(cls):
        del cls.runner, cls.reference_cache

    @torch.inference_mode()
    def compare_batch(self, batch, context):
        runner = self.runner
        ids, positions, metadata = runner.prepare_inputs(batch)
        candidate_backend = runner.model.attn_backend
        got = runner.model(ids, positions, runner.kv_cache, metadata)
        try:
            runner.model.attn_backend = self.reference_backend
            ref = runner.model(ids, positions, self.reference_cache, metadata)
        finally:
            runner.model.attn_backend = candidate_backend
        metrics = assert_bf16_stability(self, got, ref, context)
        return ref, metrics

    def exercise(self, prompts, *, tiny_pool=False, staggered=False):
        from infercraft.engine.protocol import SamplingParams
        from infercraft.engine.scheduler import Scheduler
        from infercraft.engine.sequence import Sequence
        from infercraft.kv_cache.block_pool import BlockPool

        blocks = 4 if tiny_pool else 64
        pool = BlockPool(blocks, self.runner.config.cache.block_size)
        scheduler = Scheduler(4, 256, pool)
        self.addCleanup(scheduler.abort_all)
        seqs = [Sequence(i, list(ids), SamplingParams(max_tokens=32)) for i, ids in enumerate(prompts)]
        for seq in seqs[:1] if staggered else seqs:
            scheduler.add_request(seq)
        summary = {
            "scaled_max_error": 0., "relative_l2_error": 0., "kl": 0.,
            "stable_rows": 0, "near_tie_rows": 0, "near_tie_changes": 0,
            "max_batch_size": 0, "steps": 0,
        }
        completed = []
        for step in range(512):
            if staggered and step == 2:
                for seq in seqs[1:]:
                    scheduler.add_request(seq)
            if not scheduler.has_unfinished():
                break
            batch = scheduler.schedule()
            if not batch:
                continue
            reference, metrics = self.compare_batch(batch, f"{self._testMethodName}, step={step}")
            summary["steps"] += 1
            summary["max_batch_size"] = max(summary["max_batch_size"], len(batch.seqs))
            for name in ("scaled_max_error", "relative_l2_error", "kl"):
                summary[name] = max(summary[name], metrics[name])
            for name in ("stable_rows", "near_tie_rows", "near_tie_changes"):
                summary[name] += metrics[name]
            tokens = reference[batch.sample_indices].argmax(-1).tolist() if batch.sample_indices else []
            completed.extend(scheduler.update(batch, tokens))
        self.assertFalse(scheduler.has_unfinished(), "512 轮后仍未结束")
        self.assertCountEqual([seq.seq_id for seq in completed], list(range(len(seqs))))
        self.assertGreater(summary["stable_rows"], 0, "排序稳定性检查不能全部落在近似并列区域")
        self.assertGreater(summary["max_batch_size"], 1)
        for seq in seqs:
            self.assertEqual(seq.num_output_tokens, 32)
            self.assertIsNone(seq.block_table)
        self.assertEqual(pool.status(), {"total": blocks, "free": blocks, "active": 0, "cached": 0})
        summary["preemptions"] = sum(seq.preempt_count for seq in seqs)
        if tiny_pool:
            self.assertGreater(summary["preemptions"], 0)
        self.metrics[self._testMethodName] = summary
        print("BF16_STABILITY", self._testMethodName, json.dumps(summary), flush=True)

    def test_mixed_batch_error_and_ranking(self):
        self.exercise(self.prompts)

    def test_late_arrival_error_and_ranking(self):
        self.exercise(self.prompts, staggered=True)

    def test_preemption_error_and_ranking(self):
        self.exercise([self.prompts[0]]*3, tiny_pool=True)
