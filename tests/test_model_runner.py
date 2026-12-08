"""Packing and sampling need neither CUDA nor downloaded model weights."""

import unittest
from unittest.mock import Mock, patch

import torch

from infercraft.config import CacheConfig, DeviceType, EngineConfig, ModelConfig
from infercraft.device import Device
from infercraft.engine.protocol import SamplingParams
from infercraft.engine.sampler import Sampler
from infercraft.engine.sequence import Sequence
from infercraft.kv_cache.block import BlockTable


class TestModelRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from infercraft.engine.model_runner import ModelRunner
        from infercraft.engine.scheduler import Batch

        cls.runner_type, cls.batch_type = ModelRunner, Batch

    def make_runner(self):
        # Bypass only weight loading and GPU allocation, not the methods under test.
        runner = self.runner_type.__new__(self.runner_type)
        runner.device = Device(DeviceType.CPU)
        runner.sampler = Sampler(torch.device("cpu"), 0)
        runner.graph_runner = None
        return runner

    def make_mixed_batch(self):
        decode = Sequence(0, [10, 11, 12], output_token_ids=[13], num_computed_tokens=3,
                          block_table=BlockTable(4, blocks=[7]))
        prefill = Sequence(1, [20, 21, 22, 23, 24],
                           block_table=BlockTable(4, blocks=[2, 9]))
        batch = self.batch_type()
        batch.append(decode, 1)
        batch.append(prefill, 5)
        return batch

    def test_engine_dtype_override_controls_model_and_kv_storage(self):
        model_config = ModelConfig(
            arch="qwen3", hidden_size=128, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            intermediate_size=256, vocab_size=32, rms_norm_eps=1e-6,
            rope_theta=10000., max_position_embeddings=32,
            tie_word_embeddings=False, dtype="bfloat16",
        )
        config = EngineConfig(
            model_path="unused", model=model_config, dtype="float32",
            cache=CacheConfig(block_size=4, num_gpu_blocks=2),
        )
        # No CUDA allocation: only model loading and physical tensor allocation
        # are mocked. The actual constructor must propagate the engine override.
        with (
            patch("infercraft.engine.model_runner.Qwen3ForCausalLM.from_pretrained") as load_model,
            patch("infercraft.engine.model_runner.PagedKVCachePool") as make_cache,
        ):
            runner = self.runner_type(config, Device(DeviceType.CUDA))
        load_model.assert_called_once_with("unused", torch.device("cuda:0"), torch.float32)
        make_cache.assert_called_once_with(2, 2, 4, 1, 64, torch.float32, torch.device("cuda:0"))
        self.assertIs(runner.kv_cache, make_cache.return_value)

    def test_mixed_batch_packing_and_page_padding(self):
        ids, positions, meta = self.make_runner().prepare_inputs(self.make_mixed_batch())
        self.assertEqual(ids.tolist(), [13, 20, 21, 22, 23, 24])
        self.assertEqual(positions.tolist(), [3, 0, 1, 2, 3, 4])
        self.assertEqual(meta.query_len.tolist(), [1, 5])
        self.assertEqual(meta.seq_len.tolist(), [4, 5])
        self.assertEqual(meta.query_start_loc.tolist(), [0, 1, 6])
        self.assertEqual(meta.slot_mapping.tolist(), [31, 8, 9, 10, 11, 36])
        self.assertEqual(meta.block_table.tolist(), [[7, 0], [2, 9]])
        self.assertEqual(meta.max_query_len, 5)
        self.assertEqual(meta.max_seq_len, 5)
        self.assertEqual(meta.num_tokens, 6)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(positions.dtype, torch.long)
        self.assertEqual(meta.block_table.dtype, torch.int32)

    def test_recompute_slices_logical_tokens_including_existing_outputs(self):
        seq = Sequence(0, [10, 11, 12], output_token_ids=[20, 21], num_computed_tokens=2,
                       preempt_count=1, block_table=BlockTable(4, blocks=[7, 2]))
        batch = self.batch_type()
        batch.append(seq, 2)
        ids, positions, meta = self.make_runner().prepare_inputs(batch)
        self.assertEqual(ids.tolist(), [12, 20])
        self.assertEqual(positions.tolist(), [2, 3])
        self.assertEqual(meta.seq_len.tolist(), [4])
        self.assertEqual(meta.slot_mapping.tolist(), [30, 31])
        self.assertEqual(batch.sample_indices, [])

    def test_single_token_prompt_is_valid_input(self):
        seq = Sequence(0, [42], block_table=BlockTable(4, blocks=[3]))
        batch = self.batch_type()
        batch.append(seq, 1)
        ids, positions, meta = self.make_runner().prepare_inputs(batch)
        self.assertEqual(ids.tolist(), [42])
        self.assertEqual(positions.tolist(), [0])
        self.assertEqual(meta.seq_len.tolist(), [1])
        self.assertEqual(meta.slot_mapping.tolist(), [12])

    def test_execute_passes_the_model_forward_contract(self):
        runner = self.make_runner()
        runner.kv_cache = object()
        recorded = {}
        expected = torch.arange(12, dtype=torch.float32).reshape(2, 6)

        def model(input_ids, positions, kv_cache, attn_meta=None):
            recorded.update(ids=input_ids, positions=positions, cache=kv_cache, meta=attn_meta)
            return expected

        runner.model = model
        got = runner.execute(self.make_mixed_batch())
        self.assertIs(got, expected)
        self.assertEqual(recorded["ids"].tolist(), [13, 20, 21, 22, 23, 24])
        self.assertIs(recorded["cache"], runner.kv_cache)
        self.assertEqual(recorded["meta"].query_start_loc.tolist(), [0, 1, 6])

    def test_greedy_sampling_preserves_request_order(self):
        batch = self.make_mixed_batch()
        logits = torch.tensor([[1., 7., 0.], [9., 0., 1.]])
        self.assertEqual(self.make_runner().sample(logits, batch), [1, 0])

    def test_partial_recompute_rows_are_not_sampled(self):
        batch = self.make_mixed_batch()
        batch.sample_indices = [1]
        logits = torch.tensor([[1., 7., 0.], [9., 0., 1.]])
        runner = self.make_runner()
        self.assertEqual(runner.sample(logits, batch), [0])
        batch.sample_indices = []
        self.assertEqual(runner.sample(logits, batch), [])

    def test_run_combines_execution_and_sampling(self):
        runner = self.make_runner()
        batch = self.make_mixed_batch()
        runner.execute = Mock(return_value=torch.tensor([[1., 7.], [9., 0.]]))
        self.assertEqual(runner.run(batch), [1, 0])
        runner.execute.assert_called_once_with(batch)

    def test_seeded_sampling_is_independent_of_batch_order(self):
        def trace(reverse):
            runner = self.make_runner()
            seqs = [Sequence(i, [10], SamplingParams(temperature=1., seed=seed))
                    for i, seed in enumerate((123, 456))]
            ordered = list(reversed(seqs)) if reverse else seqs
            batch = self.batch_type()
            for seq in ordered:
                batch.append(seq, 1)
            result = {0: [], 1: []}
            for _ in range(12):
                tokens = runner.sample(torch.zeros(2, 16), batch)
                for seq, token in zip(ordered, tokens):
                    result[seq.seq_id].append(token)
            return result

        forward, backward = trace(False), trace(True)
        self.assertEqual(forward, backward)
        self.assertNotEqual(forward[0], forward[1], "不同 seed 应产生不同采样轨迹")
        self.assertGreater(len(set(forward[0])), 1, "概率采样不能退化为固定 argmax")
