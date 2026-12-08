"""Triton 分页注意力（阶段 2 要你实现）。

两个 kernel，职责不同：

- **prefill**：q 长度为 T、历史长度 S，按 ``block_tables`` 分段 gather KV，
  再加因果掩码（注意跨请求边界：本请求的 q 不能看到同批其它请求的 token）；
- **decode**：q 长度为 1，历史长度 S。这是 split-K 的典型场景——把 S 切成若干
  段并行算，最后归约（否则单 CTA 串行走完整个历史，短 kernel 越到长上下文越慢）。

参考：nano-vllm `layers/attention.py`（最精简）、FlashInfer 的 decode 设计文档。
"""


from __future__ import annotations

import torch

from .base import AttentionBackend, AttentionMetadata, KVCachePool

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _store_kv(k,v,kcache,vcache,slots,WIDTH:tl.constexpr,TILE:tl.constexpr):
        token = tl.program_id(0)
        col = tl.program_id(1) * TILE + tl.arange(0, TILE)
        slot = tl.load(slots + token)
        k_ptr = kcache + slot * WIDTH + col
        v_ptr = vcache + slot * WIDTH + col
        k_tile = tl.load(k + token * WIDTH + col, mask=col < WIDTH, other=0)
        v_tile = tl.load(v + token * WIDTH + col, mask=col < WIDTH, other=0)
        # CUDA Graph pads inactive requests with slot=-1.
        tl.store(k_ptr, k_tile, mask=(slot >= 0) & (col < WIDTH))
        tl.store(v_ptr, v_tile, mask=(slot >= 0) & (col < WIDTH))

    @triton.jit
    def _kv_offsets(Tables, seq, key_pos, valid, kv_head,
                    PAGE:tl.constexpr, TABLE_WIDTH:tl.constexpr,
                    KV_HEADS:tl.constexpr, WIDTH:tl.constexpr):
        pages = tl.load(Tables + seq * TABLE_WIDTH + key_pos // PAGE, valid, other=0)
        slots = pages.to(tl.int64)*PAGE + key_pos%PAGE
        return (slots*KV_HEADS + kv_head)[:,None] * WIDTH+ tl.arange(0, WIDTH)[None,:]

    @triton.jit
    def _prefill(Q,KC,VC,Lens,Starts,Tables,Out,
                HEADS:tl.constexpr, KV_HEADS:tl.constexpr, D:tl.constexpr,
                PAGE:tl.constexpr, TABLE_WIDTH:tl.constexpr,
                SCALE:tl.constexpr, M:tl.constexpr, N:tl.constexpr):
        tile,head,seq = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start = tl.load(Starts + seq)
        q_len = tl.load(Starts + seq + 1) - start
        if q_len > 1 and tile * M < q_len:
            seq_len = tl.load(Lens + seq)
            q_row = tile * M + tl.arange(0, M)
            q_pos = seq_len - q_len + q_row
            q_offsets = ((start + q_row) * HEADS + head)[:, None] * D + tl.arange(0, D)[None, :]
            q = tl.load(Q + q_offsets, q_row[:, None] < q_len, other=0)
            kv_head = head // (HEADS // KV_HEADS)
            row_max = tl.full((M,), float("-inf"), tl.float32)
            row_sum = tl.full((M,), 0, tl.float32)
            acc = tl.full((M, D), 0, tl.float32)
            key_end = tl.minimum(seq_len, seq_len - q_len + (tile + 1) * M)

            for offset in range(0, key_end, N):
                key_pos = offset + tl.arange(0, N)
                valid = key_pos < key_end
                kv_offsets = _kv_offsets(Tables, seq, key_pos, valid, kv_head,
                                         PAGE, TABLE_WIDTH, KV_HEADS, D)
                k = tl.load(KC + kv_offsets, valid[:, None], other=0)
                v = tl.load(VC + kv_offsets, valid[:, None], other=0)
                scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
                scores = tl.where(valid[None, :] & (key_pos[None, :] <= q_pos[:, None]),
                                  scores, float("-inf"))
                new_max = tl.maximum(row_max, tl.max(scores, axis=1))
                alpha = tl.exp2(row_max - new_max)
                p = tl.exp2(scores - new_max[:, None])
                row_sum = row_sum * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
                row_max = new_max

            # 先求准确舍入的倒数再相乘，避免近似除法改变 BF16 中点的舍入方向。
            tl.store(Out + q_offsets, acc * tl.div_rn(1., row_sum[:, None]), q_row[:, None] < q_len)

    @triton.jit
    def _decode(Q, KC, VC, Lens, Starts, Tables, Out, Partial, Maxima, Sums,
                HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr, SPLITS: tl.constexpr,
                SCALE: tl.constexpr, N: tl.constexpr):
        seq, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start = tl.load(Starts + seq)
        if tl.load(Starts + seq + 1) - start == 1:
            length = tl.load(Lens + seq)
            if split * N < length:
                kv_head = head // (HEADS // KV_HEADS)
                key_pos = split * N + tl.arange(0, N)
                valid = key_pos < length
                kv_offsets = _kv_offsets(Tables, seq, key_pos, valid, kv_head,
                                         PAGE, TABLE_WIDTH, KV_HEADS, D)
                dim = tl.arange(0, D)
                q_offsets = (start * HEADS + head) * D + dim
                q = tl.load(Q + q_offsets).to(tl.float32)
                k = tl.load(KC + kv_offsets, valid[:, None], other=0).to(tl.float32)
                v = tl.load(VC + kv_offsets, valid[:, None], other=0).to(tl.float32)
                scores = tl.sum(k * q[None, :], axis=1) * SCALE
                scores = tl.where(valid, scores, float("-inf"))
                max_score = tl.max(scores, axis=0)
                p = tl.exp2(scores - max_score)
                total = tl.sum(p, axis=0)
                acc = tl.sum(p[:, None] * v, axis=0)
                if SPLITS == 1:
                    tl.store(Out + q_offsets, acc / total)
                else:
                    part = (seq * HEADS + head) * SPLITS + split
                    tl.store(Partial + part * D + dim, acc)
                    tl.store(Maxima + part, max_score)
                    tl.store(Sums + part, total)

    @triton.jit
    def _merge_decode(Partial, Maxima, Sums, Lens, Starts, Out,
                      HEADS: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
                      N: tl.constexpr, S: tl.constexpr):
        seq, head = tl.program_id(0), tl.program_id(1)
        start = tl.load(Starts + seq)
        if tl.load(Starts + seq + 1) - start == 1:
            length = tl.load(Lens + seq)
            split = tl.arange(0, S)
            valid = (split < SPLITS) & (split * N < length)
            part = (seq * HEADS + head) * SPLITS + split
            local_max = tl.load(Maxima + part, valid, other=float("-inf"))
            weight = tl.exp2(local_max - tl.max(local_max, axis=0))
            total = tl.sum(weight * tl.load(Sums + part, valid, other=0), axis=0)
            dim = tl.arange(0, D)
            acc = tl.load(Partial + part[:, None] * D + dim[None, :], valid[:, None], other=0)
            out = tl.sum(acc * weight[:, None], axis=0) / total
            tl.store(Out + (start * HEADS + head) * D + dim, out)
class TritonPagedAttentionBackend(AttentionBackend):

    def __init__(self,num_heads:int, num_kv_heads:int,head_dim:int) -> None:
        if(num_heads % num_kv_heads != 0):
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttentionMetadata,
        *,
        layer_idx: int,
        kv_cache: KVCachePool,
    ) -> torch.Tensor:
        """
        Args:
            q: [num_tokens, num_heads, head_dim]
            k: [num_tokens, num_kv_heads, head_dim]
            v: [num_tokens, num_kv_heads, head_dim]
            meta: 注意力元数据
            layer_idx: 当前层的索引
            kv_cache: KV 缓存池

        Returns:
            输出张量，形状为 [num_tokens, num_heads * head_dim]
        """

        if q.device.type != "cuda":
            raise ValueError("TritonPagedAttentionBackend only supports CUDA devices.")

        with torch.cuda.device(q.device):
            heads, kv_heads, head_dim = self.num_heads, self.num_kv_heads, self.head_dim
            kc, vc = kv_cache.k_cache(layer_idx), kv_cache.v_cache(layer_idx)
            q,k,v = q.contiguous(), k.contiguous(), v.contiguous()
            width = kv_heads * head_dim
            _store_kv[(meta.num_tokens,triton.cdiv(width, 256))](
                k,v,kc,vc,meta.slot_mapping, width, 256
            )
            out = torch.empty_like(q)
            batch_size = meta.seq_len.numel()
            lens,starts,tables = meta.seq_len, meta.query_start_loc, meta.block_table
            page,table_width = kv_cache.block_size, tables.shape[1]
            scale = 1.4426950408889634 / (head_dim ** 0.5)

            if meta.is_prefill:
                M,N = 16, 32
                _prefill[(triton.cdiv(meta.max_query_len, M), heads, batch_size)](
                    q, kc, vc, lens, starts, tables, out,
                    heads, kv_heads, head_dim, page, table_width, scale, M, N,
                )

            decode_len = meta.max_seq_len if meta.max_decode_seq_len is None else meta.max_decode_seq_len
            if decode_len != 0:
                splits_size = 128
                splits = triton.cdiv(decode_len, splits_size)
                partial = maxima = sums = None
                if splits > 1:
                    partial = torch.empty((batch_size, heads, splits, head_dim), device=q.device, dtype=torch.float32)
                    maxima = torch.empty_like(partial[..., 0], memory_format=torch.contiguous_format)
                    sums = torch.empty_like(maxima)
                _decode[(batch_size, heads, splits)](
                    q, kc, vc, lens, starts, tables, out, partial, maxima, sums,
                    heads, kv_heads, head_dim, page, table_width, splits,
                    scale, splits_size
                )
                if splits > 1:
                    _merge_decode[(batch_size, heads)](
                        partial, maxima, sums, lens, starts, out,
                        heads, head_dim, splits, splits_size, triton.next_power_of_2(splits)
                    )

        return out.flatten(1)

    @property
    def supported_head_dims(self) -> tuple[int, ...]:
        """返回支持的 head_dim 列表。"""
        return (64, 128, 256)
