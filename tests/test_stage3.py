"""Stage 3 ownership, completion, fusion and CUDA Graph regressions."""

import unittest
from types import SimpleNamespace

import torch

from infercraft.config import CacheConfig, DeviceType, EngineConfig, ModelConfig
from infercraft.device import Device
from infercraft.engine.protocol import FinishReason, SamplingParams
from infercraft.engine.scheduler import Scheduler
from infercraft.engine.sequence import Sequence
from infercraft.kv_cache.block_pool import BlockPool
from infercraft.kv_cache.prefix import chain_hash
from infercraft.llm import LLM


class TestStage3Scheduling(unittest.TestCase):
    def make_scheduler(self, blocks=12, budget=32):
        pool = BlockPool(blocks, 4)
        return Scheduler(4, budget, pool, enable_prefix_caching=True), pool

    def test_long_prompt_is_chunked_without_premature_sampling(self):
        scheduler, pool = self.make_scheduler(budget=3)
        seq = Sequence(0, list(range(9)), SamplingParams(max_tokens=2))
        scheduler.add_request(seq)
        for computed in (3, 6):
            batch = scheduler.schedule()
            self.assertEqual(batch.query_lens, [3])
            self.assertEqual(batch.sample_indices, [])
            scheduler.update(batch, [])
            self.assertEqual(seq.num_computed_tokens, computed)
            self.assertEqual(seq.output_token_ids, [])
        batch = scheduler.schedule()
        self.assertEqual(batch.sample_indices, [0])
        scheduler.update(batch, [20])
        batch = scheduler.schedule()
        self.assertEqual(batch.query_lens, [1])
        self.assertEqual(scheduler.update(batch, [21]), [seq])
        self.assertEqual(seq.output_token_ids, [20, 21])
        self.assertEqual(pool.status()["active"], 0)

    def test_completed_prefix_is_reused_and_final_token_is_recomputed(self):
        scheduler, pool = self.make_scheduler()
        prompt = list(range(9))
        scheduler.add_request(Sequence(0, prompt, SamplingParams(max_tokens=1)))
        scheduler.update(scheduler.schedule(), [20])
        self.assertEqual(pool.num_cached_blocks, 2)
        seq = Sequence(1, prompt, SamplingParams(max_tokens=1))
        scheduler.add_request(seq)
        batch = scheduler.schedule()
        self.assertEqual(seq.num_computed_tokens, 8)
        self.assertEqual(batch.query_lens, [1])
        self.assertEqual(scheduler.prefix_cache.hit_tokens, 8)
        scheduler.update(batch, [20])
        self.assertEqual(pool.status(), {"total": 12, "free": 10, "active": 0, "cached": 2})

    def test_active_prefix_sharing_balances_references(self):
        scheduler, pool = self.make_scheduler()
        prompt = list(range(9))
        first = Sequence(0, prompt, SamplingParams(max_tokens=2))
        scheduler.add_request(first)
        scheduler.update(scheduler.schedule(), [20])
        shared = first.block_table.blocks[:2]
        second = Sequence(1, prompt, SamplingParams(max_tokens=1))
        scheduler.add_request(second)
        batch = scheduler.schedule()
        self.assertEqual(second.block_table.blocks[:2], shared)
        self.assertEqual([pool.get_block(b).ref_cnt for b in shared], [2, 2])
        scheduler.update(batch, [21, 20])
        self.assertEqual([pool.get_block(b).ref_cnt for b in shared], [0, 0])
        self.assertEqual(pool.status()["active"], 0)
        self.assertEqual(pool.num_cached_blocks, 2)

    def test_cached_capacity_is_evicted_without_stale_hits(self):
        scheduler, pool = self.make_scheduler(blocks=2)
        old = [1, 2, 3, 4]
        scheduler.add_request(Sequence(0, old, SamplingParams(max_tokens=1)))
        scheduler.update(scheduler.schedule(), [20])
        self.assertEqual(pool.num_free_blocks, 1)
        self.assertEqual(pool.num_cached_blocks, 1)
        scheduler.add_request(Sequence(1, [5, 6, 7, 8, 9], SamplingParams(max_tokens=1)))
        batch = scheduler.schedule()
        self.assertTrue(batch)
        self.assertIsNone(pool.get_cached(chain_hash(old, 4)[0]))
        scheduler.update(batch, [20])
        self.assertEqual(pool.status()["active"], 0)

    def test_failed_admission_releases_matched_prefix_references(self):
        scheduler, pool = self.make_scheduler(blocks=3)
        first = Sequence(0, list(range(9)), SamplingParams(max_tokens=2))
        scheduler.add_request(first)
        scheduler.update(scheduler.schedule(), [20])
        shared = first.block_table.blocks[:2]
        waiting = Sequence(1, list(range(8)) + [99], SamplingParams(max_tokens=1))
        scheduler.add_request(waiting)
        batch = scheduler.schedule()
        self.assertEqual(batch.seqs, [first])
        self.assertIsNone(waiting.block_table)
        self.assertEqual(waiting.num_computed_tokens, 0)
        self.assertEqual([pool.get_block(b).ref_cnt for b in shared], [1, 1])
        scheduler.abort_all()
        self.assertEqual(pool.status()["active"], 0)

    def test_prefix_caching_with_preemption_completes_without_leaks(self):
        scheduler, pool = self.make_scheduler(blocks=3)
        seqs = [Sequence(i, [10 * i + j for j in range(4)], SamplingParams(max_tokens=5))
                for i in range(2)]
        for seq in seqs:
            scheduler.add_request(seq)
        for _ in range(128):
            if not scheduler.has_unfinished():
                break
            batch = scheduler.schedule()
            tokens = [100 + batch.seqs[i].seq_id * 10 + batch.seqs[i].num_output_tokens
                      for i in batch.sample_indices]
            scheduler.update(batch, tokens)
        self.assertFalse(scheduler.has_unfinished())
        self.assertGreater(sum(seq.preempt_count for seq in seqs), 0)
        self.assertEqual([seq.output_token_ids for seq in seqs],
                         [[100, 101, 102, 103, 104], [110, 111, 112, 113, 114]])
        self.assertEqual(pool.status()["active"], 0)
        self.assertEqual(pool.num_free_blocks + pool.num_cached_blocks, pool.num_blocks)


class TestStage3Completion(unittest.TestCase):
    def make_llm(self):
        llm = LLM.__new__(LLM)
        llm.device = SimpleNamespace(torch_device=torch.device("cpu"))
        llm.dtype = torch.float32
        llm.config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=4,
                                     eos_token_ids=(2,))
        llm.engine_config = SimpleNamespace(max_model_len=16)
        llm.model = lambda *args: torch.zeros((1, 8))
        llm.sampler = SimpleNamespace(sample=lambda *args, **kwargs: 2)
        return llm

    def test_eos_can_be_ignored_while_explicit_stop_tokens_remain(self):
        llm = self.make_llm()
        normal = llm._make_sequence(0, [10], SamplingParams(stop_token_ids=(3,)))
        ignored = llm._make_sequence(1, [10], SamplingParams(ignore_eos=True, stop_token_ids=(3,)))
        self.assertEqual(normal.sampling_params.stop_token_ids, (2, 3))
        self.assertEqual(ignored.sampling_params.stop_token_ids, (3,))

    def test_naive_stop_and_length_finish_once(self):
        llm = self.make_llm()
        for stop, expected_ids, reason in (((2,), [], FinishReason.STOP),
                                           ((), [2, 2], FinishReason.LENGTH)):
            with self.subTest(reason=reason):
                seq = Sequence(0, [10], SamplingParams(max_tokens=2, stop_token_ids=stop))
                llm._generate_naive(seq)
                self.assertEqual(seq.output_token_ids, expected_ids)
                self.assertEqual(seq.finish_reason, reason)


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class TestStage3CUDA(unittest.TestCase):
    @torch.inference_mode()
    def test_fused_norm_and_swiglu_match_unfused_ops(self):
        from infercraft.layers.linear import swiglu
        from infercraft.layers.norm import RMSNorm, rms_norm

        generator = torch.Generator().manual_seed(31)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn((11, 128), generator=generator).to(device="cuda", dtype=dtype)
                residual = torch.randn((11, 128), generator=generator).to(device="cuda", dtype=dtype)
                norm = RMSNorm(128, 1e-6).to(device="cuda", dtype=dtype)
                for previous in (None, residual):
                    got = norm(x, previous)
                    summed = x if previous is None else x + previous
                    if previous is not None:
                        got, saved = got
                        torch.testing.assert_close(saved, summed, rtol=0, atol=0)
                    torch.testing.assert_close(got, rms_norm(summed, norm.weight, norm.eps))
                packed = torch.randn((11, 256), generator=generator).to(device="cuda", dtype=dtype)
                torch.testing.assert_close(swiglu(packed), swiglu(packed, fused=False))

    @torch.inference_mode()
    def test_negative_padding_slot_does_not_write_kv(self):
        from infercraft.attention.base import AttentionMetadata
        from infercraft.attention.paged_triton import TritonPagedAttentionBackend

        # The first slot is a guard immediately before the cache view. A write
        # through slot=-1 would corrupt it even if CUDA reports no memory fault.
        k = torch.ones((17, 1, 64), device="cuda")
        v = torch.full_like(k, 2.)
        cache = SimpleNamespace(block_size=16,
                                k_cache=lambda _: k[1:].reshape(1, 16, 1, 64),
                                v_cache=lambda _: v[1:].reshape(1, 16, 1, 64))
        meta = AttentionMetadata(
            query_len=torch.ones(1, device="cuda", dtype=torch.int32),
            seq_len=torch.ones(1, device="cuda", dtype=torch.int32),
            query_start_loc=torch.arange(2, device="cuda", dtype=torch.int32),
            slot_mapping=torch.full((1,), -1, device="cuda", dtype=torch.long),
            block_table=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
            max_query_len=1, max_seq_len=1,
        )
        q = torch.zeros((1, 1, 64), device="cuda")
        TritonPagedAttentionBackend(1, 1, 64).forward(q, q, q, meta, layer_idx=0, kv_cache=cache)
        torch.testing.assert_close(k, torch.ones_like(k), rtol=0, atol=0)
        torch.testing.assert_close(v, torch.full_like(v, 2.), rtol=0, atol=0)

    @torch.inference_mode()
    def test_graph_padding_buckets_and_fusion_preserve_generation(self):
        from infercraft.attention.paged_triton import TritonPagedAttentionBackend
        from infercraft.engine.graph import DecodeGraphRunner
        from infercraft.engine.model_runner import ModelRunner
        from infercraft.engine.sampler import Sampler
        from infercraft.kv_cache.paged_pool import PagedKVCachePool
        from infercraft.models.qwen3 import Qwen3ForCausalLM

        cfg = ModelConfig(arch="qwen3", hidden_size=128, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                          intermediate_size=256, vocab_size=256, rms_norm_eps=1e-6,
                          rope_theta=10000., max_position_embeddings=512,
                          tie_word_embeddings=False, dtype="float32")
        runner = ModelRunner.__new__(ModelRunner)
        runner.device = Device(DeviceType.CUDA)
        runner.config = EngineConfig(model_path="unused", model=cfg, dtype="float32",
                                     cache=CacheConfig(num_gpu_blocks=64),
                                     max_num_seqs=4, max_model_len=512)
        # Initialize directly on CUDA so the merged and split projections keep
        # sharing their loaded weight storage, as in from_pretrained().
        with torch.random.fork_rng(devices=[0]), torch.device("cuda"):
            torch.manual_seed(31)
            runner.model = Qwen3ForCausalLM(cfg, torch.device("cuda"), torch.float32).eval()
        runner.model.attn_backend = TritonPagedAttentionBackend(2, 1, 64)
        runner.kv_cache = PagedKVCachePool(2, 64, 16, 1, 64, torch.float32, torch.device("cuda"))
        runner.sampler = Sampler(torch.device("cuda"))
        graphs = DecodeGraphRunner(runner.model, runner.kv_cache, 4, 512)

        def generate(prompts, graph, fused, budget=256):
            runner.graph_runner = graphs if graph else None
            runner.model.set_fused_ops(fused)
            pool = BlockPool(64, 16)
            scheduler = Scheduler(4, budget, pool, enable_prefix_caching=True)
            seqs = [Sequence(i, ids, SamplingParams(max_tokens=6)) for i, ids in enumerate(prompts)]
            try:
                for seq in seqs:
                    scheduler.add_request(seq)
                for _ in range(128):
                    if not scheduler.has_unfinished():
                        break
                    batch = scheduler.schedule()
                    self.assertTrue(batch)
                    scheduler.update(batch, runner.run(batch))
                self.assertFalse(scheduler.has_unfinished())
                self.assertEqual(pool.status()["active"], 0)
                return [seq.output_token_ids for seq in seqs]
            finally:
                scheduler.abort_all()

        for prompts in ([list(range(129)), [10] * 15, [20] * 17],
                        [[1, 2], [3, 4, 5], [6, 7, 8, 9]], [[1, 2]]):
            with self.subTest(lengths=list(map(len, prompts))):
                expected = generate(prompts, graph=False, fused=True)
                self.assertEqual(generate(prompts, graph=True, fused=True), expected)
                self.assertEqual(generate(prompts, graph=False, fused=False, budget=8), expected)
        self.assertGreater(graphs.replay_count, 0)
        self.assertIn((4, 128), graphs.graphs)
        self.assertIn((4, 256), graphs.graphs)
        self.assertIn((1, 128), graphs.graphs)
