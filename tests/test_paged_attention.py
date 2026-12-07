"""Independent SDPA oracle and real Triton kernel checks (no model weights).

Metadata follows attention/base.py. Do not add aliases or patch the backend to
hide interface errors: failures here should expose those errors directly.
"""

import importlib.util
import math
import random
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from infercraft.attention.base import AttentionMetadata
from infercraft.kv_cache.paged_pool import PagedKVCachePool


def reference_attention(q, k, v):
    """CPU float32 SDPA, with an explicit mask aligned to the end of history."""
    query_len, heads, _ = q.shape
    seq_len, kv_heads, _ = k.shape
    q = q.float().cpu().transpose(0, 1).unsqueeze(0)
    k = k.float().cpu().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1).unsqueeze(0)
    v = v.float().cpu().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1).unsqueeze(0)
    query_positions = seq_len - query_len + torch.arange(query_len)
    mask = torch.arange(seq_len)[None, :] <= query_positions[:, None]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    return out.squeeze(0).transpose(0, 1).contiguous()


def make_case(query_lens, seq_lens, *, heads=4, kv_heads=2, dim=64,
              dtype=torch.bfloat16, device="cuda:0"):
    """Scatter only historical KV; the kernel must store all current query KV.

    Page zero is reserved as poison for padded page-table entries. Every real
    request uses shuffled physical pages, independent of BlockTable's methods.
    """
    page = 16
    counts = [math.ceil(length / page) for length in seq_lens]
    pages = list(range(1, sum(counts) + 1))
    random.Random(2026).shuffle(pages)
    pool = PagedKVCachePool(2, len(pages) + 1, page, kv_heads, dim, dtype, torch.device(device))
    pool.k.fill_(37)
    pool.v.fill_(-41)
    generator = torch.Generator().manual_seed(123)

    def randn(shape):
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    qs, ks, vs, expected, slots, all_slots, tables = [], [], [], [], [], [], []
    starts = [0]
    page_offset = 0
    for query_len, seq_len, count in zip(query_lens, seq_lens, counts):
        assert 0 < query_len <= seq_len
        table = pages[page_offset:page_offset + count]
        page_offset += count
        tables.append(table + [0] * (max(counts) - count))
        physical_slots = [table[pos // page] * page + pos % page for pos in range(seq_len)]
        all_slots.append(physical_slots)
        history_len = seq_len - query_len
        q = randn((query_len, heads, dim))
        k = randn((seq_len, kv_heads, dim))
        v = randn((seq_len, kv_heads, dim))
        pool.k_cache(0).flatten(0, 1)[physical_slots[:history_len]] = k[:history_len]
        pool.v_cache(0).flatten(0, 1)[physical_slots[:history_len]] = v[:history_len]
        expected.append(reference_attention(q, k, v))
        qs.append(q)
        ks.append(k[history_len:])
        vs.append(v[history_len:])
        slots.extend(physical_slots[history_len:])
        starts.append(starts[-1] + query_len)

    meta = AttentionMetadata(
        query_len=torch.tensor(query_lens, dtype=torch.int32, device=device),
        seq_len=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
        block_table=torch.tensor(tables, dtype=torch.int32, device=device),
        max_query_len=max(query_lens), max_seq_len=max(seq_lens),
    )
    return SimpleNamespace(q=torch.cat(qs), k=torch.cat(ks), v=torch.cat(vs), meta=meta,
                           pool=pool, expected=torch.cat(expected), all_slots=all_slots,
                           heads=heads, kv_heads=kv_heads, dim=dim)


class TestSDPAOracle(unittest.TestCase):
    def test_decode_can_see_all_history(self):
        q, k = torch.zeros(1, 2, 4), torch.zeros(4, 1, 4)
        v = torch.arange(4, dtype=torch.float32)[:, None, None].expand(4, 1, 4)
        torch.testing.assert_close(reference_attention(q, k, v), torch.full_like(q, 1.5))

    def test_chunked_prefill_mask_is_aligned_after_history(self):
        q, k = torch.zeros(2, 2, 4), torch.zeros(4, 1, 4)
        v = torch.arange(4, dtype=torch.float32)[:, None, None].expand(4, 1, 4)
        expected = torch.tensor([1., 1.5])[:, None, None].expand(2, 2, 4)
        torch.testing.assert_close(reference_attention(q, k, v), expected)

    def test_fixture_has_disjoint_noncontiguous_slots_and_padded_pages(self):
        case = make_case([2, 1], [17, 33], device="cpu", dtype=torch.float32)
        self.assertEqual(case.meta.query_start_loc.tolist(), [0, 2, 3])
        self.assertEqual(case.meta.block_table[0, -1].item(), 0)
        self.assertFalse(set(case.all_slots[0]) & set(case.all_slots[1]))
        self.assertNotIn(0, [slot // 16 for slots in case.all_slots for slot in slots])
        self.assertEqual(case.expected.shape, (3, 4, 64))
        self.assertTrue(torch.isfinite(case.expected).all())


class TestPagedAttentionContract(unittest.TestCase):
    def test_backend_implements_abstract_interface(self):
        from infercraft.attention.paged_triton import TritonPagedAttentionBackend

        backend = TritonPagedAttentionBackend(4, 2, 64)
        self.assertIn(64, backend.supported_head_dims)

    def test_invalid_gqa_ratio_is_rejected(self):
        from infercraft.attention.paged_triton import TritonPagedAttentionBackend

        with self.assertRaises(ValueError):
            TritonPagedAttentionBackend(3, 2, 64)


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
@unittest.skipUnless(importlib.util.find_spec("triton") is not None, "需要 Triton")
class TestPagedAttention(unittest.TestCase):
    def forward(self, case):
        from infercraft.attention.paged_triton import TritonPagedAttentionBackend

        backend = TritonPagedAttentionBackend(case.heads, case.kv_heads, case.dim)
        with torch.inference_mode():
            out = backend.forward(case.q, case.k, case.v, case.meta,
                                  layer_idx=0, kv_cache=case.pool)
        torch.cuda.synchronize()
        self.assertEqual(out.shape[0], case.q.shape[0])
        self.assertEqual(out.numel(), case.q.numel())
        return out.reshape_as(case.q)

    def assert_case(self, case):
        before_k, before_v = case.pool.k.clone(), case.pool.v.clone()
        got = self.forward(case)
        self.assertTrue(torch.isfinite(got).all(), "所有有效 query 都必须产生有限输出")
        tolerance = 2e-2 if case.q.dtype == torch.bfloat16 else 2e-4
        torch.testing.assert_close(got.float().cpu(), case.expected,
                                   atol=tolerance, rtol=tolerance)
        flat_k, flat_v = case.pool.k_cache(0).flatten(0, 1), case.pool.v_cache(0).flatten(0, 1)
        slots = case.meta.slot_mapping
        torch.testing.assert_close(flat_k[slots], case.k, atol=0, rtol=0)
        torch.testing.assert_close(flat_v[slots], case.v, atol=0, rtol=0)
        untouched = torch.ones(flat_k.shape[0], dtype=torch.bool, device=flat_k.device)
        untouched[slots] = False
        torch.testing.assert_close(flat_k[untouched], before_k[0].flatten(0, 1)[untouched], atol=0, rtol=0)
        torch.testing.assert_close(flat_v[untouched], before_v[0].flatten(0, 1)[untouched], atol=0, rtol=0)
        torch.testing.assert_close(case.pool.k[1], before_k[1], atol=0, rtol=0)
        torch.testing.assert_close(case.pool.v[1], before_v[1], atol=0, rtol=0)

    def test_prefill_page_boundaries_including_single_token_prompt(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                lengths = [1, 15, 16, 17, 33]
                self.assert_case(make_case(lengths, lengths, dtype=dtype))

    def test_decode_page_and_split_boundaries(self):
        lengths = [1, 15, 16, 17, 127, 128, 129, 257]
        self.assert_case(make_case([1] * len(lengths), lengths))

    def test_chunked_prefill_with_existing_history(self):
        self.assert_case(make_case([2, 17, 33], [17, 33, 65]))

    def test_mixed_prefill_decode_and_recomputation(self):
        self.assert_case(make_case([17, 1, 3, 1], [17, 257, 33, 1]))

    def test_mha_gqa_and_head_dimensions(self):
        for heads, kv_heads, dim in ((4, 4, 64), (4, 2, 128), (4, 1, 256)):
            with self.subTest(heads=heads, kv_heads=kv_heads, dim=dim):
                self.assert_case(make_case([3, 1], [17, 129], heads=heads, kv_heads=kv_heads, dim=dim))

    def test_unused_pages_and_tail_slots_cannot_affect_outputs(self):
        case = make_case([3, 1], [17, 129])
        first = self.forward(case).clone()
        flat_k, flat_v = case.pool.k_cache(0).flatten(0, 1), case.pool.v_cache(0).flatten(0, 1)
        unused = torch.ones(flat_k.shape[0], dtype=torch.bool, device=flat_k.device)
        for slots in case.all_slots:
            unused[slots] = False
        flat_k[unused] = -1000
        flat_v[unused] = 1000
        torch.testing.assert_close(self.forward(case), first, atol=0, rtol=0)

    def test_other_request_kv_cannot_affect_this_request(self):
        case = make_case([3, 1], [17, 33])
        first = self.forward(case)[:3].clone()
        # Change both stored history and current KV for request 1 only.
        case.pool.k_cache(0).flatten(0, 1)[case.all_slots[1]] = 11
        case.pool.v_cache(0).flatten(0, 1)[case.all_slots[1]] = -13
        case.k[3:] = 11
        case.v[3:] = -13
        torch.testing.assert_close(self.forward(case)[:3], first, atol=0, rtol=0)
