"""Reproduce stage 2 parity failures without changing production kernels.

From the repository root:
    .venv/bin/python benchmarks/diagnose_stage2.py parity --dtype float32
    .venv/bin/python benchmarks/diagnose_stage2.py scan --output /tmp/stage2-scan.json
    .venv/bin/python benchmarks/diagnose_stage2.py parity --backend sdpa --linears request
    .venv/bin/python benchmarks/diagnose_stage2.py scan --snapshot /tmp/stage2.pt
    .venv/bin/python benchmarks/diagnose_stage2.py probe --snapshot /tmp/stage2.pt --key-tile 64 --normalizer recip_rn
    .venv/bin/python benchmarks/diagnose_stage2.py hf-control --dtype bfloat16
    .venv/bin/python benchmarks/diagnose_stage2.py hf-compare --backend sdpa
    .venv/bin/python benchmarks/diagnose_stage2.py hf-compare --isolate-attention

The scan supplies identical Q/K/V to every candidate and returns the SDPA result
between layers when collecting inputs. This prevents earlier errors from
contaminating the first-divergence comparison. Candidates are experiments, not
performance benchmarks or production fallbacks.

The parity mode retains exact-token comparison as a diagnostic. Use FP32 for
the accepted strict criterion; BF16 exact-token failures are reproducibility
measurements. Accepted BF16 checks run via:
    RUN_SLOW=1 .venv/bin/python -m unittest tests.parity.test_stability_stage2_bf16 -v
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from infercraft.attention.base import AttentionMetadata
from infercraft.attention.naive import NaiveKVCache, sdpa_attention
from infercraft.attention.paged_triton import TritonPagedAttentionBackend, _kv_offsets
from infercraft.config import DeviceType, EngineConfig
from infercraft.device import Device
from infercraft.engine.model_runner import ModelRunner
from infercraft.engine.protocol import SamplingParams
from infercraft.engine.scheduler import Scheduler
from infercraft.engine.sequence import Sequence
from infercraft.kv_cache.block_pool import BlockPool
from infercraft.kv_cache.paged_pool import PagedKVCachePool


@triton.jit
def _probe_prefill(Q, KC, VC, Lens, Starts, Tables, Out,
                   HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                   PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr, SCALE: tl.constexpr,
                   M: tl.constexpr, N: tl.constexpr,
                   SCORE_MODE: tl.constexpr, NORMALIZER: tl.constexpr,
                   SUM_MODE: tl.constexpr, ALLOW_DECODE: tl.constexpr):
    tile, head, seq = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Starts + seq)
    q_len = tl.load(Starts + seq + 1) - start
    if (q_len > 1 or ALLOW_DECODE) and tile * M < q_len:
        length = tl.load(Lens + seq)
        rows = tile * M + tl.arange(0, M)
        positions = length - q_len + rows
        dims = tl.arange(0, D)
        offsets = ((start + rows) * HEADS + head)[:, None] * D + dims[None, :]
        q = tl.load(Q + offsets, rows[:, None] < q_len, other=0)
        kv_head = head // (HEADS // KV_HEADS)
        row_max = tl.full((M,), float('-inf'), tl.float32)
        row_sum = tl.full((M,), 0., tl.float32)
        acc = tl.full((M, D), 0., tl.float32)
        key_end = tl.minimum(length, length - q_len + (tile + 1) * M)
        for offset in range(0, key_end, N):
            keys = offset + tl.arange(0, N)
            valid = keys < key_end
            kv_offsets = _kv_offsets(Tables, seq, keys, valid, kv_head,
                                     PAGE, TABLE_WIDTH, KV_HEADS, D)
            k = tl.load(KC + kv_offsets, valid[:, None], other=0)
            v = tl.load(VC + kv_offsets, valid[:, None], other=0)
            scores = tl.dot(q, tl.trans(k), input_precision='ieee')
            if SCORE_MODE == 0:
                scores = scores * SCALE
            scores = tl.where(valid[None, :] & (keys[None, :] <= positions[:, None]),
                              scores, float('-inf'))
            new_max = tl.maximum(row_max, tl.max(scores, axis=1))
            if SCORE_MODE == 0:
                alpha = tl.exp2(row_max - new_max)
                p = tl.exp2(scores - new_max[:, None])
            elif SCORE_MODE == 1:
                alpha = tl.exp2((row_max - new_max) * SCALE)
                p = tl.exp2((scores - new_max[:, None]) * SCALE)
            else:
                alpha = tl.exp2((row_max - new_max) * SCALE)
                p = tl.exp2(tl.fma(scores, SCALE, -new_max[:, None] * SCALE))
            if SUM_MODE == 0:
                p_sum = tl.sum(p, axis=1)
            elif SUM_MODE == 3:
                p_sum = tl.sum(p.to(tl.float64), axis=1).to(tl.float32)
            else:
                partial = tl.full((M, 4), 0., tl.float32)
                for group in tl.static_range(N // 8):
                    columns = tl.broadcast_to((group * 8 + 2 * tl.arange(0, 4))[None, :], (M, 4))
                    first = tl.gather(p, columns, axis=1)
                    second = tl.gather(p, columns + 1, axis=1)
                    if SUM_MODE == 1:
                        partial = partial + first
                        partial = partial + second
                    else:
                        partial = partial + (first + second)
                p_sum = tl.sum(partial, axis=1)
            row_sum = row_sum * alpha + p_sum
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision='ieee')
            row_max = new_max
        if NORMALIZER == 0:
            out = acc / row_sum[:, None]
        elif NORMALIZER == 1:
            out = tl.div_rn(acc, row_sum[:, None])
        else:
            out = acc * tl.div_rn(1., row_sum[:, None])
        tl.store(Out + offsets, out, rows[:, None] < q_len)


@dataclass(frozen=True)
class Variant:
    query_tile: int = 16
    key_tile: int = 32
    score: str = 'scaled'
    normalizer: str = 'fastdiv'
    fusion: bool = True
    warps: int = 4
    sum_mode: int = 0
    decode_mma: bool = False
    decode_vector: str = 'original'


# Keep this aligned with production; scan verifies the mirror bit for bit.
PRODUCTION_VARIANT = Variant(normalizer='recip_rn')


@triton.jit
def _probe_decode_vector(Q, KC, VC, Lens, Starts, Tables, Out,
                         HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                         PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr,
                         SCALE: tl.constexpr, ROUND_P: tl.constexpr):
    seq, head = tl.program_id(0), tl.program_id(1)
    start = tl.load(Starts + seq)
    if tl.load(Starts + seq + 1) - start == 1:
        length = tl.load(Lens + seq)
        keys = tl.arange(0, 128)
        dims = tl.arange(0, D)
        valid = keys < length
        offsets = _kv_offsets(Tables, seq, keys, valid, head // (HEADS // KV_HEADS),
                               PAGE, TABLE_WIDTH, KV_HEADS, D)
        q_raw = tl.load(Q + (start * HEADS + head) * D + dims)
        q = q_raw.to(tl.float32)
        k = tl.load(KC + offsets, valid[:, None], 0).to(tl.float32)
        v = tl.load(VC + offsets, valid[:, None], 0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * SCALE
        scores = tl.where(valid, scores, float('-inf'))
        p = tl.exp2(scores - tl.max(scores, axis=0))
        denominator = tl.sum(p, axis=0)
        if ROUND_P:
            weights = p.to(q_raw.dtype).to(tl.float32)
        else:
            weights = p
        numerator = tl.sum(weights[:, None] * v, axis=0)
        tl.store(Out + (start * HEADS + head) * D + dims,
                 numerator * tl.div_rn(1., denominator))


class ProbeBackend(TritonPagedAttentionBackend):
    def __init__(self, config, variant):
        super().__init__(config.num_attention_heads, config.num_key_value_heads, config.head_dim)
        self.variant = variant

    def forward(self, q, k, v, meta, *, layer_idx, kv_cache):
        # Preserve production KV stores and decode; overwrite only prefill output.
        # Running both kernels deliberately makes this unsuitable for timing.
        out = super().forward(q, k, v, meta, layer_idx=layer_idx, kv_cache=kv_cache)
        if meta.is_prefill or self.variant.decode_mma:
            var = self.variant
            _probe_prefill[(triton.cdiv(meta.max_query_len, var.query_tile),
                            self.num_heads, meta.seq_len.numel())](
                q.contiguous(), kv_cache.k_cache(layer_idx), kv_cache.v_cache(layer_idx),
                meta.seq_len, meta.query_start_loc, meta.block_table, out,
                self.num_heads, self.num_kv_heads, self.head_dim, kv_cache.block_size,
                meta.block_table.shape[1], 1.4426950408889634 / self.head_dim**0.5,
                var.query_tile, var.key_tile,
                ('scaled', 'subtract', 'fma').index(var.score),
                ('fastdiv', 'div_rn', 'recip_rn').index(var.normalizer),
                var.sum_mode,
                var.decode_mma,
                enable_fp_fusion=var.fusion, num_warps=var.warps,
            )
        if self.variant.decode_vector != 'original':
            if meta.max_seq_len > 128:
                raise ValueError('the diagnostic vector decode supports at most 128 KV tokens')
            _probe_decode_vector[(meta.seq_len.numel(), self.num_heads)](
                q.contiguous(), kv_cache.k_cache(layer_idx), kv_cache.v_cache(layer_idx),
                meta.seq_len, meta.query_start_loc, meta.block_table, out,
                self.num_heads, self.num_kv_heads, self.head_dim, kv_cache.block_size,
                meta.block_table.shape[1], 1.4426950408889634 / self.head_dim**0.5,
                self.variant.decode_vector == 'quantized',
            )
        return out


class ReferencePagedBackend:
    def forward(self, q, k, v, meta, *, layer_idx, kv_cache):
        kc, vc = kv_cache.k_cache(layer_idx).flatten(0, 1), kv_cache.v_cache(layer_idx).flatten(0, 1)
        kc.index_copy_(0, meta.slot_mapping, k)
        vc.index_copy_(0, meta.slot_mapping, v)
        starts = meta.query_start_loc.tolist()
        outputs = []
        for i, length in enumerate(meta.seq_len.tolist()):
            pos = torch.arange(length, device=q.device)
            slots = meta.block_table[i, pos // kv_cache.block_size].long() * kv_cache.block_size
            slots = slots + pos % kv_cache.block_size
            query = q[starts[i]:starts[i+1]]
            key, value = kc[slots], vc[slots]
            query_len = len(query)
            if query_len == length or query_len == 1:
                result = sdpa_attention(query, key, value, is_causal=query_len > 1)
            else:
                repeat = q.shape[1] // k.shape[1]
                key, value = [x.repeat_interleave(repeat, dim=1).transpose(0, 1).unsqueeze(0)
                              for x in (key, value)]
                mask = pos[None, :] <= (length-query_len+torch.arange(query_len, device=q.device))[:, None]
                result = F.scaled_dot_product_attention(
                    query.transpose(0, 1).unsqueeze(0), key, value, attn_mask=mask
                ).squeeze(0).transpose(0, 1)
            outputs.append(result.flatten(1))
        return torch.cat(outputs)


@triton.jit
def _one_tile_stats(Q, K, V, Raw, Prob, Den, Acc, OutFP,
                    T: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
                    D: tl.constexpr, BASE: tl.constexpr, M: tl.constexpr,
                    N: tl.constexpr, SCALE: tl.constexpr, NORMALIZER: tl.constexpr):
    head = tl.program_id(0)
    rows = BASE + tl.arange(0, M)
    keys = tl.arange(0, N)
    dims = tl.arange(0, D)
    end = tl.minimum(T, BASE + M)
    q = tl.load(Q + ((rows[:, None] * HEADS + head) * D + dims[None, :]), rows[:, None] < T, 0)
    offsets = ((keys[:, None] * KV_HEADS + head // (HEADS // KV_HEADS)) * D + dims[None, :])
    k = tl.load(K + offsets, keys[:, None] < end, 0)
    v = tl.load(V + offsets, keys[:, None] < end, 0)
    raw = tl.dot(q, tl.trans(k), input_precision='ieee')
    scores = raw * SCALE
    scores = tl.where((keys[None, :] < end) & (keys[None, :] <= rows[:, None]), scores, float('-inf'))
    p = tl.exp2(scores - tl.max(scores, axis=1)[:, None])
    den = tl.sum(p, axis=1)
    acc = tl.dot(p.to(v.dtype), v, input_precision='ieee')
    if NORMALIZER == 0:
        normalized = acc / den[:, None]
    elif NORMALIZER == 1:
        normalized = tl.div_rn(acc, den[:, None])
    else:
        normalized = acc * tl.div_rn(1., den[:, None])
    matrix_offsets = (head * M + tl.arange(0, M)[:, None]) * N + keys[None, :]
    tl.store(Raw + matrix_offsets, raw)
    tl.store(Prob + matrix_offsets, p)
    tl.store(Den + head * M + tl.arange(0, M), den)
    tl.store(Acc + (head * M + tl.arange(0, M)[:, None]) * D + dims[None, :], acc)
    tl.store(OutFP + (head * M + tl.arange(0, M)[:, None]) * D + dims[None, :], normalized)


@torch.inference_mode()
def probe(args):
    if args.snapshot is None:
        raise ValueError('probe requires the --snapshot produced by scan')
    captures = torch.load(args.snapshot, map_location='cpu', weights_only=False)
    _, q_cpu, k_cpu, v_cpu, meta, ref = captures[args.length][args.layer]
    q, k, v = [tensor.cuda().contiguous() for tensor in (q_cpu, k_cpu, v_cpu)]
    t, heads, dim = q.shape
    m, n = args.query_tile, args.key_tile
    base = args.token // m * m
    if not (0 <= args.token < t and 0 <= args.head < heads and 0 <= args.channel < dim):
        raise ValueError('probe token/head/channel index is out of range')
    if min(t, base + m) > n:
        raise ValueError('the one-tile probe requires key_tile >= the end of the selected query tile')
    raw = torch.empty(heads, m, n, device='cuda', dtype=torch.float32)
    p = torch.empty_like(raw)
    den = torch.empty(heads, m, device='cuda', dtype=torch.float32)
    acc = torch.empty(heads, m, dim, device='cuda', dtype=torch.float32)
    normalized_values = torch.empty_like(acc)
    _one_tile_stats[(heads,)](q, k, v, raw, p, den, acc, normalized_values, t, heads,
                              k.shape[1], dim, base, m, n, 1.4426950408889634 / dim**0.5,
                              ('fastdiv', 'div_rn', 'recip_rn').index(args.normalizer))
    row, head, channel = args.token-base, args.head, args.channel
    p32 = torch.zeros(t, dtype=torch.float32)
    p32[:min(n, t)] = p[head, row, :min(n, t)].cpu()
    numerator = acc[head, row, channel].item()
    denominator = den[head, row].item()
    normalized = normalized_values[head, row, channel].cpu()
    meta_cuda = replace(meta, **{
        key: value.cuda() for key, value in vars(meta).items() if isinstance(value, torch.Tensor)
    })
    pool = PagedKVCachePool(1, int(meta.block_table.max().item())+1, 16,
                            k.shape[1], dim, q.dtype, q.device)
    config = types.SimpleNamespace(num_attention_heads=heads, num_key_value_heads=k.shape[1], head_dim=dim)
    actual = ProbeBackend(config, Variant(m, n, normalizer=args.normalizer)).forward(
        q, k, v, meta_cuda, layer_idx=0, kv_cache=pool
    ).reshape_as(q)[args.token, head, channel].item()
    stored = normalized.to(q.dtype).item()
    if actual != stored:
        raise AssertionError(f'instrumentation changed the selected output: {stored} != {actual}')

    # Flash's debug probabilities require nonzero dropout. Take abs() to remove
    # dropout signs and inspect only the pre-dropout probabilities. Report the
    # debug output separately: it is not the reference used in parity checks.
    repeat = heads // k.shape[1]
    flash = torch.ops.aten._scaled_dot_product_flash_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.repeat_interleave(repeat, dim=1).transpose(0, 1).unsqueeze(0),
        v.repeat_interleave(repeat, dim=1).transpose(0, 1).unsqueeze(0), 1e-7, True, True,
    )
    flash_p = flash[-1][0, head, args.token, :t].abs().cpu()
    quantized = p32.to(q.dtype)
    changed = (quantized != flash_p).nonzero().flatten().tolist()
    values = v_cpu[:, head//repeat, channel].double()
    scores64 = k_cpu[:, head//repeat].double() @ q_cpu[args.token, head].double() / math.sqrt(dim)
    scores64[args.token+1:] = -torch.inf
    exact_p = (scores64-scores64.max()).exp()
    report = {
        'location': {'length': t, 'layer': args.layer, 'token': args.token, 'head': head, 'channel': channel},
        'triton_numerator': numerator, 'triton_denominator': denominator,
        'normalizer': args.normalizer, 'dtype': str(q.dtype),
        'triton_normalized_fp32': normalized.item(), 'stored_output': stored,
        'reference': ref.reshape_as(q_cpu)[args.token, head, channel].item(),
        'flash_debug_output': flash[0][0, head, args.token, channel].item(),
        'probability_mismatches': [{'key': i, 'triton': quantized[i].item(), 'flash_debug': flash_p[i].item()}
                                   for i in changed],
        'numerator_from_triton_p_fp64': (quantized.double()*values).sum().item(),
        'numerator_from_flash_debug_p_fp64': (flash_p.double()*values).sum().item(),
        'probability_sum_fp64': p32.double().sum().item(),
        'mathematical_fp64_output': (exact_p*values).sum().item()/exact_p.sum().item(),
    }
    midpoint = (stored + report['reference'])/2
    if stored != report['reference']:
        report['bf16_midpoint'] = midpoint
        report['distance_to_midpoint'] = normalized.item()-midpoint
    print(json.dumps(report), flush=True)
    return report


def request_linears(model):
    """Control experiment: reproduce each request's original GEMM shape."""
    context = {'lens': None}
    original = model.forward

    def forward(this, input_ids, positions, kv_cache, attn_meta=None):
        previous = context['lens']
        context['lens'] = attn_meta.query_len.tolist() if attn_meta is not None else None
        try:
            return original(input_ids, positions, kv_cache, attn_meta)
        finally:
            context['lens'] = previous

    model.forward = types.MethodType(forward, model)
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            def linear(this, x, head=(name == 'lm_head')):
                lens = context['lens']
                if head and lens is not None:
                    pieces = x.split(1)
                elif lens is not None and len(lens) > 1:
                    pieces = x.split(lens)
                else:
                    return F.linear(x, this.weight, this.bias)
                return torch.cat([F.linear(part, this.weight, this.bias) for part in pieces])
            module.forward = types.MethodType(linear, module)


def make_runner(args):
    config = EngineConfig.from_model_dir(args.model, max_model_len=256, max_num_seqs=4)
    config = replace(config, dtype=args.dtype,
                     cache=replace(config.cache, num_gpu_blocks=64))
    runner = ModelRunner(config, Device(DeviceType.CUDA))
    from transformers import AutoTokenizer
    base = AutoTokenizer.from_pretrained(args.model, local_files_only=True)(
        'PagedAttention 的核心思想是什么？')['input_ids']
    return runner, [base, base[:1], (base*5)[:33]]


def batch_for(runner, prompts):
    scheduler = Scheduler(4, 256, BlockPool(64, runner.config.cache.block_size))
    for i, ids in enumerate(prompts):
        scheduler.add_request(Sequence(i, ids, SamplingParams(max_tokens=32)))
    return scheduler, scheduler.schedule()


@torch.inference_mode()
def scan(runner, prompts, args):
    captures = {}
    for ids in (prompts[0], prompts[2]):
        records = []

        class Capture:
            def forward(self, q, k, v, meta, *, layer_idx, kv_cache):
                ref = sdpa_attention(q, k, v, is_causal=True).flatten(1)
                records.append((layer_idx, q.clone(), k.clone(), v.clone(), meta, ref))
                return ref

        runner.model.attn_backend = Capture()
        scheduler, batch = batch_for(runner, [ids])
        runner.execute(batch)
        scheduler.abort_all()
        captures[len(ids)] = records
    if args.snapshot:
        torch.save(captures, args.snapshot)

    variants = [Variant(), PRODUCTION_VARIANT]
    for m, n, warps in ((16, 64, 4), (32, 64, 4), (64, 64, 4), (128, 64, 4), (128, 64, 8)):
        variants.append(Variant(m, n, normalizer='recip_rn', warps=warps))
    for score in ('scaled', 'subtract', 'fma'):
        for fusion in (True, False):
            variants.append(Variant(128, 64, score, 'recip_rn', fusion, 4))
    variants.extend([Variant(128, 64, normalizer='fastdiv'), Variant(128, 64, normalizer='div_rn')])
    for m in (16, 128):
        for sum_mode in (1, 2, 3):
            variants.append(Variant(m, 64, normalizer='recip_rn', sum_mode=sum_mode))
    variants = list(dict.fromkeys(variants))
    results = []
    production = TritonPagedAttentionBackend(runner.config.model.num_attention_heads,
                                            runner.config.model.num_key_value_heads,
                                            runner.config.model.head_dim)
    for var in variants:
        backend = ProbeBackend(runner.config.model, var)
        result = {'variant': asdict(var), 'cases': {}}
        try:
            for length, records in captures.items():
                count, max_delta, first, mirror_diff = 0, 0., None, 0
                for layer, q, k, v, meta, ref in records:
                    got = backend.forward(q, k, v, meta, layer_idx=layer, kv_cache=runner.kv_cache)
                    if not torch.isfinite(got).all():
                        raise AssertionError(f'nonfinite output: length={length}, layer={layer}')
                    delta = (got.float()-ref.float()).abs()
                    count += delta.count_nonzero().item()
                    max_delta = max(max_delta, delta.max().item())
                    if first is None and delta.count_nonzero().item():
                        pos, head, channel = delta.reshape_as(q).nonzero()[0].tolist()
                        first = {'layer': layer, 'token': pos, 'head': head, 'channel': channel,
                                 'got': got.reshape_as(q)[pos, head, channel].item(),
                                 'ref': ref.reshape_as(q)[pos, head, channel].item()}
                    if var == PRODUCTION_VARIANT:
                        original = production.forward(q, k, v, meta, layer_idx=layer, kv_cache=runner.kv_cache)
                        mirror_diff += (got != original).count_nonzero().item()
                result['cases'][length] = {'different_elements': count, 'max_delta': max_delta,
                                          'first': first}
                if var == PRODUCTION_VARIANT:
                    result['cases'][length]['different_from_production'] = mirror_diff
                    if mirror_diff:
                        raise AssertionError('diagnostic baseline does not reproduce production')
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


@torch.inference_mode()
def parity(runner, prompts, args):
    model, cfg, device, dtype = runner.model, runner.config.model, runner.device.torch_device, getattr(torch, args.dtype)
    expected = []
    references = []
    for ids in prompts:
        cache = NaiveKVCache(cfg.num_hidden_layers, len(ids)+32, cfg.num_key_value_heads,
                             cfg.head_dim, device, dtype)
        logits = model(torch.tensor(ids, device=device), torch.arange(len(ids), device=device), cache)
        references.append(logits[0].clone())
        output = []
        for step in range(32):
            token = logits[0].argmax().item()
            output.append(token)
            if step < 31:
                logits = model(torch.tensor([token], device=device),
                               torch.tensor([len(ids)+step], device=device), cache)
        expected.append(output)
    if args.linears == 'request':
        request_linears(model)
    if args.backend == 'sdpa':
        model.attn_backend = ReferencePagedBackend()
    elif args.backend == 'probe':
        model.attn_backend = ProbeBackend(cfg, Variant(args.query_tile, args.key_tile, args.score,
                                                       args.normalizer, not args.no_fusion, args.warps,
                                                       args.sum_mode, args.decode_mma, args.decode_vector))
    results = []
    scheduler, batch = batch_for(runner, prompts)
    try:
        got = runner.execute(batch)
        errors = [(got[i]-ref).abs().max().item() for i, ref in enumerate(references)]
        results.append({'case': 'prefill_logits', 'max_deltas': errors, 'pass': max(errors) < 2e-2})
    finally:
        scheduler.abort_all()
    for name, ids_list, expected_ids, blocks, staggered in (
        ('single', prompts[:1], expected[:1], 64, False),
        ('batch', prompts, expected, 64, False),
        ('join', prompts, expected, 64, True),
        ('preempt', [prompts[0]]*3, [expected[0]]*3, 4, False),
    ):
        pool = BlockPool(blocks, runner.config.cache.block_size)
        scheduler = Scheduler(4, 256, pool)
        seqs = [Sequence(i, list(ids), SamplingParams(max_tokens=32)) for i, ids in enumerate(ids_list)]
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
                scheduler.update(batch, runner.run(batch))
        assert not scheduler.has_unfinished(), 'scheduler did not terminate in 512 rounds'
        assert pool.status()['free'] == blocks and pool.status()['active'] == pool.status()['cached'] == 0
        preemptions = sum(seq.preempt_count for seq in seqs)
        assert name != 'preempt' or preemptions > 0, 'preemption path not exercised'
        mismatches = []
        for seq, ref in zip(seqs, expected_ids):
            if seq.output_token_ids != ref:
                index = next((i for i, pair in enumerate(zip(seq.output_token_ids, ref)) if pair[0] != pair[1]),
                             min(len(seq.output_token_ids), len(ref)))
                mismatches.append({'request': seq.seq_id, 'first_token': index,
                                   'got': seq.output_token_ids, 'expected': ref})
        results.append({'case': name, 'pass': not mismatches, 'preemptions': preemptions,
                        'mismatches': mismatches})
    for result in results:
        print(json.dumps(result), flush=True)
    return results


@torch.inference_mode()
def hf_control(args):
    """Check whether the unmodified HF reference is itself batch invariant."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer('PagedAttention 的核心思想是什么？')['input_ids']
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation='sdpa', local_files_only=True
    ).cuda().eval()
    one = torch.tensor([ids], device='cuda')
    batch = one.expand(3, -1).contiguous()
    single_logits = model(one, attention_mask=torch.ones_like(one),
                          use_cache=False, logits_to_keep=1).logits[0, -1].float()
    batch_logits = model(batch, attention_mask=torch.ones_like(batch),
                         use_cache=False, logits_to_keep=1).logits[:, -1].float()
    top_ids = single_logits.topk(3).indices.tolist()
    kwargs = dict(max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    single_tokens = model.generate(one, attention_mask=torch.ones_like(one), **kwargs)[0, len(ids):].tolist()
    batch_tokens = model.generate(batch, attention_mask=torch.ones_like(batch), **kwargs)[:, len(ids):].tolist()
    results = {
        'implementation': model.config._attn_implementation,
        'prompt_length': len(ids), 'batch_size': len(batch),
        'prefill_max_deltas': [(row-single_logits).abs().max().item() for row in batch_logits],
        'single_argmax': single_logits.argmax().item(),
        'batch_argmax': batch_logits.argmax(-1).tolist(),
        'single_top': {str(i): single_logits[i].item() for i in top_ids},
        'batch_top': {str(i): batch_logits[0, i].item() for i in top_ids},
        'single_tokens': single_tokens, 'batch_tokens': batch_tokens,
        'batch_equals_single': [tokens == single_tokens for tokens in batch_tokens],
        'batch_invariant': all(tokens == single_tokens for tokens in batch_tokens),
    }
    print(json.dumps(results), flush=True)
    return results


@torch.inference_mode()
def hf_compare(args):
    """Teacher-force identical tokens into HF and InferCraft at the same batch size."""
    from transformers import AutoModelForCausalLM

    runner, prompts = make_runner(args)
    if args.backend == 'sdpa':
        runner.model.attn_backend = ReferencePagedBackend()
    elif args.backend == 'probe':
        runner.model.attn_backend = ProbeBackend(runner.config.model, Variant(
            args.query_tile, args.key_tile, args.score, args.normalizer,
            not args.no_fusion, args.warps, args.sum_mode, args.decode_mma, args.decode_vector,
        ))
    attention_accuracy = []
    if args.isolate_attention:
        candidate = runner.model.attn_backend
        reference_backend = ReferencePagedBackend()

        class IsolateAttention:
            def forward(self, q, k, v, meta, *, layer_idx, kv_cache):
                got = candidate.forward(q, k, v, meta, layer_idx=layer_idx, kv_cache=kv_cache)
                ref = reference_backend.forward(q, k, v, meta, layer_idx=layer_idx, kv_cache=kv_cache)
                # Inspect the first decode step. Return reference outputs at every
                # layer and step so the candidate never contaminates later inputs.
                if meta.max_query_len == 1 and meta.seq_len[0].item() == len(prompts[0])+1:
                    length = int(meta.seq_len[0].item())
                    pos = torch.arange(length, device=q.device)
                    slots = meta.block_table[0, pos // kv_cache.block_size].long()*kv_cache.block_size
                    slots += pos % kv_cache.block_size
                    key = kv_cache.k_cache(layer_idx).flatten(0, 1)[slots].double().cpu()
                    value = kv_cache.v_cache(layer_idx).flatten(0, 1)[slots].double().cpu()
                    query = q[:1].double().cpu()
                    repeat = query.shape[1] // key.shape[1]
                    key, value = [x.repeat_interleave(repeat, dim=1) for x in (key, value)]
                    scores = torch.einsum('thd,shd->hts', query, key)/math.sqrt(query.shape[-1])
                    ideal = torch.einsum('hts,shd->thd', scores.softmax(-1), value)
                    actual = got.reshape_as(q)[:1].cpu()
                    baseline = ref.reshape_as(q)[:1].cpu()
                    attention_accuracy.append({
                        'layer': layer_idx, 'elements': ideal.numel(),
                        'candidate_vs_rounded_fp64': (actual != ideal.to(q.dtype)).count_nonzero().item(),
                        'sdpa_vs_rounded_fp64': (baseline != ideal.to(q.dtype)).count_nonzero().item(),
                        'candidate_absolute_error_sum': (actual.double()-ideal).abs().sum().item(),
                        'sdpa_absolute_error_sum': (baseline.double()-ideal).abs().sum().item(),
                    })
                return ref

        runner.model.attn_backend = IsolateAttention()
    hf = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation='sdpa', local_files_only=True
    ).cuda().eval()
    scheduler, batch = batch_for(runner, [prompts[0]]*3)
    inputs = torch.tensor([prompts[0]]*3, device='cuda')
    past = None
    records = []
    total_length = len(prompts[0])
    for step in range(32):
        reference = hf(inputs, attention_mask=torch.ones(3, total_length, device='cuda', dtype=torch.long),
                       cache=past, use_cache=True, logits_to_keep=1)
        past = reference.past_key_values
        ref = reference.logits[:, -1].float()
        got = runner.execute(batch)
        delta = (got-ref).abs()
        ref_tokens, got_tokens = ref.argmax(-1), got.argmax(-1)
        margins = ref.topk(2).values
        row = {
            'step': step, 'max_delta': delta.max().item(),
            'rms_delta': (got-ref).square().mean().sqrt().item(),
            'reference_argmax': ref_tokens.tolist(), 'got_argmax': got_tokens.tolist(),
            'reference_margins': (margins[:, 0]-margins[:, 1]).tolist(),
            'equal': torch.equal(ref_tokens, got_tokens),
        }
        if not row['equal']:
            print('SAME_BATCH_DIVERGENCE', json.dumps(row), flush=True)
        records.append(row)
        # Advance both implementations with HF tokens even when our argmax differs.
        # This compares the same prefixes rather than unrelated generated continuations.
        scheduler.update(batch, ref_tokens.tolist())
        if step < 31:
            inputs = ref_tokens[:, None]
            total_length += 1
            batch = scheduler.schedule()
    assert not scheduler.has_unfinished()
    assert scheduler.block_pool.status()['free'] == scheduler.block_pool.num_blocks
    report = {'batch_size': 3, 'prompt_length': len(prompts[0]), 'steps': records,
              'layer_outputs_forced_to_sdpa': args.isolate_attention,
              'argmax_matches': sum(row['equal'] for row in records),
              'worst_logits_delta': max(row['max_delta'] for row in records)}
    if attention_accuracy:
        totals = {key: sum(row[key] for row in attention_accuracy)
                  for key in attention_accuracy[0] if key != 'layer'}
        totals['candidate_mean_absolute_error'] = totals['candidate_absolute_error_sum']/totals['elements']
        totals['sdpa_mean_absolute_error'] = totals['sdpa_absolute_error_sum']/totals['elements']
        report['isolated_decode_accuracy'] = {'layers': attention_accuracy, 'totals': totals}
        print('ISOLATED_DECODE_ACCURACY', json.dumps(totals), flush=True)
    print('SAME_BATCH_SUMMARY', json.dumps({key: value for key, value in report.items()
                                         if key not in ('steps', 'isolated_decode_accuracy')}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('scan', 'parity', 'probe', 'hf-control', 'hf-compare'))
    parser.add_argument('--model', default='models/Qwen/Qwen3-0.6B')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--backend', choices=('triton', 'sdpa', 'probe'), default='triton')
    parser.add_argument('--linears', choices=('batched', 'request'), default='batched')
    parser.add_argument('--query-tile', type=int, choices=(16, 32, 64, 128), default=16)
    parser.add_argument('--key-tile', type=int, choices=(32, 64, 128), default=32)
    parser.add_argument('--score', choices=('scaled', 'subtract', 'fma'), default='scaled')
    parser.add_argument('--normalizer', choices=('fastdiv', 'div_rn', 'recip_rn'), default='fastdiv')
    parser.add_argument('--warps', type=int, choices=(4, 8), default=4)
    parser.add_argument('--no-fusion', action='store_true')
    parser.add_argument('--decode-mma', action='store_true', help='also run decode through the matrix attention probe')
    parser.add_argument('--decode-vector', choices=('original', 'recip', 'quantized'), default='original')
    parser.add_argument('--isolate-attention', action='store_true',
                        help='feed SDPA layer outputs while measuring first-decode kernel error against FP64')
    parser.add_argument('--sum-mode', type=int, choices=(0, 1, 2, 3), default=0,
                        help='0: tree; 1: sequential pairs; 2: grouped pairs; 3: FP64 sum')
    parser.add_argument('--snapshot', type=Path, help='save scan Q/K/V and references for numerical probes')
    parser.add_argument('--length', type=int, default=33)
    parser.add_argument('--layer', type=int, default=2)
    parser.add_argument('--token', type=int, default=15)
    parser.add_argument('--head', type=int, default=10)
    parser.add_argument('--channel', type=int, default=98)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.decode_mma and args.decode_vector != 'original':
        parser.error('--decode-mma and --decode-vector are alternative experiments')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    if args.mode == 'probe':
        result = probe(args)
    elif args.mode == 'hf-control':
        result = hf_control(args)
    elif args.mode == 'hf-compare':
        result = hf_compare(args)
    else:
        runner, prompts = make_runner(args)
        result = scan(runner, prompts, args) if args.mode == 'scan' else parity(runner, prompts, args)
    report = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              'results': result}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    if args.mode == 'parity' and not all(row['pass'] for row in result):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
