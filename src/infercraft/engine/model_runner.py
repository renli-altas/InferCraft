"""将调度批拼成扁平张量，执行分页前向并为到达末尾的请求采样。"""

from __future__ import annotations

import torch

from ..attention.base import AttentionMetadata
from ..attention.paged_triton import TritonPagedAttentionBackend
from ..config import DeviceType, EngineConfig
from ..device import Device
from ..kv_cache.block_pool import BlockPool
from ..kv_cache.paged_pool import PagedKVCachePool
from ..models.qwen3 import Qwen3ForCausalLM
from .sampler import Sampler
from .scheduler import Batch
from .graph import DecodeGraphRunner

class ModelRunner:
    def __init__(self, config: EngineConfig, device: Device) -> None:
        if device.type is not DeviceType.CUDA:
            raise ValueError("Triton 分页执行器需要 CUDA")
        self.config = config
        self.device = device
        cfg, cache = config.model, config.cache
        if cache.block_size <= 0:
            raise ValueError(f"cache.block_size 必须为正，got {cache.block_size}")
        if not 0 < cache.gpu_memory_utilization <= 1:
            raise ValueError(f"cache.gpu_memory_utilization 必须在 (0, 1] 内，got {cache.gpu_memory_utilization}")

        dtype = getattr(torch, config.dtype)
        torch_device = device.torch_device
        backend = TritonPagedAttentionBackend(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        self.model = Qwen3ForCausalLM.from_pretrained(config.model_path, torch_device, dtype)
        self.model.set_fused_ops(config.enable_fused_ops)
        self.model.attn_backend = backend
        num_blocks = cache.num_gpu_blocks
        if num_blocks is None:
            bytes_per_token = cache.block_size * PagedKVCachePool.bytes_per_token(
                cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, dtype.itemsize
            )
            free, total = device.memory_info()

            reusable = torch.cuda.memory_reserved(torch_device) - torch.cuda.memory_allocated(torch_device)
            budget = free + reusable - int(total * (1 - cache.gpu_memory_utilization))
            blocks_per_seq = (config.max_model_len -1 + cache.block_size - 1) // cache.block_size
            num_blocks = min(budget // bytes_per_token, blocks_per_seq * config.max_num_seqs)
        if num_blocks <= 0:
            raise ValueError(f"计算得到的 num_blocks={num_blocks} 不合理，请检查 cache.gpu_memory_utilization={cache.gpu_memory_utilization}")

        self.block_pool = BlockPool(num_blocks, cache.block_size)
        self.kv_cache = PagedKVCachePool(
            cfg.num_hidden_layers, num_blocks, cache.block_size,
            cfg.num_key_value_heads, cfg.head_dim, dtype, torch_device,
        )
        self.sampler = Sampler(torch_device, config.seed)
        self.graph_runner = DecodeGraphRunner(
            self.model, self.kv_cache, config.max_num_seqs, config.max_model_len
        )if config.enable_cuda_graph else None

    def prepare_inputs(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
        """构建 RoPE 位置、物理槽位、请求页表以及扁平批边界。"""
        input_ids: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        starts = [0]
        seq_lens: list[int] = []
        tables: list[list[int]] = []
        max_decode_seq_len = 0
        for seq, query_len in zip(batch.seqs, batch.query_lens):
            start = seq.num_computed_tokens
            end = start + query_len
            table = seq.block_table
            assert table is not None
            if query_len == 1:
                input_ids.append(seq.all_token_ids[start] if end < seq.total_tokens else seq.last_token_id)
                max_decode_seq_len = max(max_decode_seq_len, end)
            else:
                input_ids.extend(seq.all_token_ids[start:end])
            positions.extend(range(start, end))
            slots.extend(table.slot_mapping(start, query_len))
            starts.append(starts[-1] + query_len)
            seq_lens.append(end)
            tables.append(table.blocks)

        max_blocks = max(map(len, tables))
        padded_tables = [pages + [0] * (max_blocks - len(pages)) for pages in tables]
        device = self.device.torch_device
        return (
            torch.tensor(input_ids, device=device, dtype=torch.long),
            torch.tensor(positions, device=device, dtype=torch.long),
            AttentionMetadata(
                query_len=torch.tensor(batch.query_lens, device=device, dtype=torch.int32),
                seq_len=torch.tensor(seq_lens, device=device, dtype=torch.int32),
                query_start_loc=torch.tensor(starts, device=device, dtype=torch.int32),
                slot_mapping=torch.tensor(slots, device=device, dtype=torch.long),
                block_table=torch.tensor(padded_tables, device=device, dtype=torch.int32),
                max_query_len=max(batch.query_lens),
                max_seq_len=max(seq_lens),
                max_decode_seq_len=max_decode_seq_len,
            ),
        )

    @torch.inference_mode()
    def execute(self, batch: Batch) -> torch.Tensor:
        """执行分页前向，返回扁平批的 logits。"""
        input_ids, positions, metadata = self.prepare_inputs(batch)
        if self.graph_runner is not None and metadata.max_query_len == 1:
            return self.graph_runner.run(input_ids, positions, metadata)
        return self.model(input_ids=input_ids, positions=positions, kv_cache=self.kv_cache, attn_meta=metadata)

    def sample(self, logits: torch.Tensor, batch:Batch) -> list[int]:
        indices = batch.sample_indices
        if not indices:
            return []
        if all(batch.seqs[i].sampling_params.is_greedy for i in indices):
            greedy_logits = logits if len(indices) == len(batch.seqs) else logits[indices]
            return greedy_logits.argmax(dim=-1).tolist()

        tokens = []
        for index in indices:
            seq = batch.seqs[index]
            params = seq.sampling_params
            if seq.generator is None and params.seed is not None and not params.is_greedy:
                seq.generator = torch.Generator(device=logits.device).manual_seed(params.seed)
            prev_ids = seq.all_token_ids if params.repetition_penalty != 1.0 else None
            tokens.append(self.sampler.sample(logits[index], params, prev_ids, generator=seq.generator))
        return tokens

    def run(self, batch: Batch) -> list[int]:
        return self.sample(self.execute(batch), batch)
