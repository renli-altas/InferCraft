"""RUN_SLOW=1: real-model stage 3 generation and prefix reuse in FP32.

Use FP32 for exact token comparisons across changed GEMM/query shapes, as in
the stage 2 parity policy. BF16 fused kernels have separate local oracles.
"""

import os
import unittest
from pathlib import Path

import torch

from infercraft.config import CacheConfig
from infercraft.engine.protocol import SamplingParams
from infercraft.engine.scheduler import Scheduler
from infercraft.kv_cache.block_pool import BlockPool
from infercraft.llm import LLM


MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen" / "Qwen3-0.6B"


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "慢测试：设置 RUN_SLOW=1 打开")
@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
@unittest.skipUnless((MODEL_DIR / "config.json").is_file(), f"缺少本地权重 {MODEL_DIR}")
class TestStage3Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        cls.addClassCleanup(torch.set_float32_matmul_precision, previous_precision)
        cls.llm = LLM(
            str(MODEL_DIR), device="cuda", dtype=torch.float32,
            max_model_len=512, max_num_seqs=4,
            cache_config=CacheConfig(num_gpu_blocks=64, enable_prefix_caching=True),
        )
        cls.graphs = cls.llm.runner.graph_runner
        base = cls.llm.tokenizer("PagedAttention 的核心思想是什么？")["input_ids"]
        cls.prompts = [base, base[:1], (base * 5)[:33]]
        cls.params = SamplingParams(max_tokens=32, ignore_eos=True)

    @classmethod
    def tearDownClass(cls):
        del cls.llm, cls.graphs

    def reset_scheduler(self, *, graph=True, budget=512):
        runner = self.llm.runner
        runner.graph_runner = self.graphs if graph else None
        runner.block_pool = BlockPool(64, 16)
        self.llm.scheduler = Scheduler(4, budget, runner.block_pool, enable_prefix_caching=True)

    def generate(self, prompts):
        outputs = self.llm.generate_token_ids(prompts, self.params)
        self.assertEqual(self.llm.runner.block_pool.status()["active"], 0)
        return [out.token_ids for out in outputs]

    def test_graph_padding_preserves_all_32_tokens(self):
        self.reset_scheduler(graph=False)
        expected = self.generate(self.prompts)
        self.reset_scheduler()
        before = self.graphs.replay_count
        self.assertEqual(self.generate(self.prompts), expected)
        self.assertGreater(self.graphs.replay_count, before)

    def test_prefix_hits_preserve_all_32_tokens(self):
        self.reset_scheduler()
        prompts = [self.prompts[-1]] * 3
        expected = self.generate(prompts)
        prefix = self.llm.scheduler.prefix_cache
        before = prefix.hit_tokens
        self.assertEqual(self.generate(prompts), expected)
        self.assertEqual(prefix.hit_tokens - before, 3 * 32)
        self.assertGreater(self.llm.runner.block_pool.num_cached_blocks, 0)

    def test_small_prefill_budget_preserves_all_32_tokens(self):
        self.reset_scheduler(graph=False)
        expected = self.generate(self.prompts)
        self.reset_scheduler(budget=3)
        self.assertEqual(self.generate(self.prompts), expected)

    def test_chat_template_returns_usable_ids_and_outputs(self):
        self.reset_scheduler()
        outputs = self.llm.generate(
            ["你好"], SamplingParams(max_tokens=2, ignore_eos=True), use_chat_template=True,
        )
        self.assertEqual(len(outputs[0].outputs[0].token_ids), 2)
        self.assertIsInstance(outputs[0].outputs[0].text, str)
