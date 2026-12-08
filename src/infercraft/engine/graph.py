from __future__ import annotations

from dataclasses import dataclass

import torch

from ..attention.base import AttentionMetadata

def batch_bucket(size:int, maxium:int)->int:
    if size <=0 or size > maxium:
        raise ValueError(f"size={size} 必须在 (0, {maxium}] 内")
    rounded = 1 << (size - 1).bit_length() if size <= 8 else ((size+15)//16)*16
    return min(rounded, maxium)

@dataclass
class CapturedDecode:
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    metadata: AttentionMetadata
    logits: torch.Tensor | None = None


class DecodeGraphRunner:
    def __init__(self,model,kv_cache,max_num_seqs:int,max_model_len:int):
        self.model = model
        self.kv_cache = kv_cache
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.graphs:dict[tuple[int,int],CapturedDecode] = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.replay_count = 0

    def _copy(self,entry,ids,positions,metadata):
        n = ids.numel()
        entry.input_ids.zero_()
        entry.positions.zero_()
        entry.metadata.seq_len.fill_(1)
        entry.metadata.slot_mapping.fill_(-1)
        entry.metadata.block_table.zero_()
        entry.input_ids[:n].copy_(ids)
        entry.positions[:n].copy_(positions)
        entry.metadata.seq_len[:n].copy_(metadata.seq_len)
        entry.metadata.slot_mapping[:n].copy_(metadata.slot_mapping)
        entry.metadata.block_table[:n, :metadata.block_table.shape[1]].copy_(metadata.block_table)

    @torch.inference_mode()
    def run(self, ids, positions, metadata):
        if metadata.max_query_len != 1:
            return self.model(ids, positions, self.kv_cache, metadata)
        batch = batch_bucket(ids.numel(), self.max_num_seqs)
        context = min(self.max_model_len, max(128, 1 << (metadata.max_seq_len - 1).bit_length()))
        key = batch, context
        entry = self.graphs.get(key)
        if entry is None:
            device = ids.device
            pages = (context + self.kv_cache.block_size - 1) // self.kv_cache.block_size
            static = AttentionMetadata(
                query_len=torch.ones(batch, device=device, dtype=torch.int32),
                seq_len=torch.ones(batch, device=device, dtype=torch.int32),
                query_start_loc=torch.arange(batch + 1, device=device, dtype=torch.int32),
                slot_mapping=torch.full((batch,), -1, device=device, dtype=torch.long),
                block_table=torch.zeros((batch, pages), device=device, dtype=torch.int32),
                max_query_len=1, max_seq_len=context, max_decode_seq_len=context,
            )
            entry = CapturedDecode(
                torch.cuda.CUDAGraph(), torch.zeros(batch, device=device, dtype=torch.long),
                torch.zeros(batch, device=device, dtype=torch.long), static,
            )
            self._copy(entry, ids, positions, metadata)
            # Warm Triton specializations on a side stream before capture. Both
            # warmup and capture rewrite only this batch's private pending slots.
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.model(entry.input_ids, entry.positions, self.kv_cache, static)
            torch.cuda.current_stream(device).wait_stream(stream)
            with torch.cuda.graph(entry.graph, pool=self.pool, stream=stream):
                entry.logits = self.model(entry.input_ids, entry.positions, self.kv_cache, static)
            self.graphs[key] = entry
        else:
            self._copy(entry, ids, positions, metadata)
        entry.graph.replay()
        self.replay_count += 1
        return entry.logits[:ids.numel()]
