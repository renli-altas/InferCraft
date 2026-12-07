"""BF16 stage 2 baseline, using the production Runner and Scheduler directly.

Run from the repository root with .venv/bin/python benchmarks/bench_throughput.py.
JSON retains every warmup/sample; tokenization and model loading are not timed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median, quantiles
import subprocess
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
import transformers
import triton

from infercraft.config import DeviceType, EngineConfig
from infercraft.device import Device
from infercraft.engine.model_runner import ModelRunner
from infercraft.engine.protocol import FinishReason, SamplingParams
from infercraft.engine.scheduler import Scheduler
from infercraft.engine.sequence import Sequence
from infercraft.kv_cache.block_pool import BlockPool
from infercraft.llm import LLM


PROMPT = "PagedAttention 的核心思想是什么？"


def distribution(values):
    cuts = quantiles(values, n=20, method="inclusive")
    return dict(p05=cuts[0], p50=median(values), p95=cuts[-1],
                min=min(values), max=max(values))


def fingerprint(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def memory_metrics():
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


@torch.inference_mode()
def run_paged(runner, prompts, arrival_steps, *, max_tokens, num_blocks):
    # New host ownership map over the runner's existing physical cache storage.
    pool = BlockPool(num_blocks, runner.config.cache.block_size)
    scheduler = Scheduler(runner.config.max_num_seqs, 4096, pool)
    params = SamplingParams(temperature=0., max_tokens=max_tokens)
    seqs = [Sequence(i, list(ids), params) for i, ids in enumerate(prompts)]
    arrivals, first, finished = {}, {}, {}
    completed = []
    steps = mixed_steps = max_batch = peak_blocks = computed_tokens = 0
    first_step_seconds = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        for step in range(10000):
            for seq, arrival_step in zip(seqs, arrival_steps):
                if arrival_step == step:
                    arrivals[seq.seq_id] = perf_counter()
                    scheduler.add_request(seq)
            if len(completed) == len(seqs):
                break
            batch = scheduler.schedule()
            if not batch:
                if scheduler.has_unfinished():
                    raise RuntimeError("scheduler made no progress")
                continue
            peak_blocks = max(peak_blocks, num_blocks - pool.num_free_blocks)
            max_batch = max(max_batch, len(batch.seqs))
            steps += 1
            computed_tokens += batch.num_batched_tokens
            # Existing-output requests can coexist with newly admitted requests.
            if any(s.num_output_tokens for s in batch.seqs) and any(
                not s.num_output_tokens for s in batch.seqs
            ):
                mixed_steps += 1
            # Greedy sampling's .tolist() already synchronizes the model result.
            done = scheduler.update(batch, runner.run(batch))
            now = perf_counter()
            if first_step_seconds is None:
                first_step_seconds = now - start
            for seq in batch.seqs:
                if seq.num_output_tokens and seq.seq_id not in first:
                    first[seq.seq_id] = now
            for seq in done:
                finished[seq.seq_id] = now
                completed.append(seq.seq_id)
        else:
            raise RuntimeError("10000 steps exceeded")
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert sorted(completed) == list(range(len(seqs))), completed
        assert all(s.num_output_tokens == max_tokens for s in seqs)
        assert all(s.finish_reason is FinishReason.LENGTH for s in seqs)
        assert all(s.block_table is None for s in seqs)
        assert pool.status() == dict(total=num_blocks, free=num_blocks, active=0, cached=0)
        result = {
            "elapsed_seconds": elapsed,
            "output_tokens": sum(s.num_output_tokens for s in seqs),
            "output_tokens_per_second": len(seqs) * max_tokens / elapsed,
            "ttft_ms": [(first[i] - arrivals[i]) * 1000 for i in range(len(seqs))],
            "request_latency_ms": [(finished[i] - arrivals[i]) * 1000
                                   for i in range(len(seqs))],
            "steps": steps, "mixed_steps": mixed_steps, "max_batch_size": max_batch,
            "preemptions": sum(s.preempt_count for s in seqs),
            "computed_tokens": computed_tokens, "peak_active_blocks": peak_blocks,
            "pool_after": pool.status(),
            "output_sha256": fingerprint([s.output_token_ids for s in seqs]),
            **memory_metrics(),
        }
        if not any(arrival_steps):
            assert first_step_seconds is not None
            # Only report separate phases if the entire cohort prefills together.
            if len(first) == len(seqs) and all(t == first[0] for t in first.values()):
                decode_seconds = elapsed - first_step_seconds
                result.update(prefill_ms=first_step_seconds * 1000,
                              decode_seconds=decode_seconds,
                              decode_tokens=(max_tokens - 1) * len(seqs),
                              decode_tokens_per_second=(max_tokens - 1) * len(seqs) / decode_seconds)
        return result
    finally:
        scheduler.abort_all()


def measure(name, run, warmups, samples):
    warmup_rows, rows = [], []
    for i in range(warmups + samples):
        row = run()
        (warmup_rows if i < warmups else rows).append(row)
        phase = "warmup" if i < warmups else "sample"
        print(f"{name} {phase} {i + 1 if i < warmups else i - warmups + 1:02d}: "
              f"{row['output_tokens_per_second']:.2f} tok/s, "
              f"{row['elapsed_seconds'] * 1000:.2f} ms", flush=True)
    summary = {
        "output_tokens_per_second": distribution([r["output_tokens_per_second"] for r in rows]),
        "aggregate_output_tokens_per_second": sum(r["output_tokens"] for r in rows)
                                                / sum(r["elapsed_seconds"] for r in rows),
        "request_latency_ms": distribution([v for r in rows for v in r["request_latency_ms"]]),
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rows),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rows),
        "distinct_output_fingerprints": len({r["output_sha256"] for r in rows}),
    }
    if all("ttft_ms" in row for row in rows):
        summary["ttft_ms"] = distribution([v for r in rows for v in r["ttft_ms"]])
    for key in ("prefill_ms", "decode_tokens_per_second"):
        if all(key in row for row in rows):
            summary[key] = distribution([r[key] for r in rows])
    if all("decode_seconds" in r for r in rows):
        summary["aggregate_decode_tokens_per_second"] = (
            sum(r["decode_tokens"] for r in rows) / sum(r["decode_seconds"] for r in rows)
        )
    return dict(summary=summary, warmups=warmup_rows, samples=rows)


def command_output(args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen/Qwen3-0.6B")
    parser.add_argument("--num-seqs", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/stage2.json"))
    args = parser.parse_args()
    if min(args.num_seqs) < 1 or args.warmups < 1 or args.samples < 2 or args.max_tokens < 2:
        parser.error("positive concurrency/warmups and at least two samples/output tokens required")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = tokenizer(PROMPT)["input_ids"]
    mixed = [base, base[:1], (base * 5)[:33]]
    max_seqs = max(max(args.num_seqs), 32)
    max_prompt = max(map(len, mixed))
    max_model_len = max(256, max_prompt + args.max_tokens)
    num_blocks = max(128, max_seqs * math.ceil((max_prompt + args.max_tokens - 1) / 16))
    cfg = EngineConfig.from_model_dir(args.model, max_model_len=max_model_len,
                                      max_num_seqs=max_seqs, dtype="bfloat16")
    cfg = replace(cfg, cache=replace(cfg.cache, num_gpu_blocks=num_blocks))
    report = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "arguments": {**vars(args), "output": str(args.output)},
        "environment": {
            "python": platform.python_version(), "pytorch": torch.__version__,
            "cuda_build": torch.version.cuda, "triton": triton.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
            "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted([*Path("src/infercraft").rglob("*.py"), Path(__file__)])
            },
            "nvidia_smi_before": command_output(["nvidia-smi"]),
            "git_head": command_output(["git", "rev-parse", "HEAD"]),
            "git_status": command_output(["git", "status", "--short"]),
        },
        "configuration": {
            "dtype": cfg.dtype, "block_size": cfg.cache.block_size,
            "num_gpu_blocks": num_blocks, "max_num_seqs": max_seqs,
            "max_model_len": max_model_len, "max_num_batched_tokens": 4096,
            "prompt": PROMPT, "base_prompt_token_ids": base,
            "mixed_prompt_lengths": list(map(len, mixed)),
            "eos_stopping": False,
        },
        "workloads": {},
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")

    # Same-day stage 1 control; no tokenizer/text decoding inside its timer.
    llm = LLM(args.model, device="cuda", dtype=torch.bfloat16, max_model_len=max_model_len)
    params = SamplingParams(temperature=0., max_tokens=args.max_tokens)

    def run_stage1():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        tokens, stats = llm._generate_one(base, params)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert len(tokens) == args.max_tokens, "stage 1 EOS stopped before the fixed output length"
        return dict(elapsed_seconds=elapsed, output_tokens=len(tokens),
                    output_tokens_per_second=len(tokens) / elapsed,
                    prefill_ms=stats.prefill_seconds * 1000,
                    decode_seconds=stats.decode_seconds, decode_tokens=len(tokens),
                    decode_tokens_per_second=stats.decode_tokens_per_second,
                    # Historical stage 1 stats do not time the first sampling operation.
                    request_latency_ms=[elapsed * 1000],
                    output_sha256=fingerprint([tokens]), **memory_metrics())

    report["workloads"]["stage1_single"] = measure(
        "stage1_single", run_stage1, args.warmups, args.samples)
    save()
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    runner = ModelRunner(cfg, Device(DeviceType.CUDA))
    report["configuration"]["kv_pool_mib"] = runner.kv_cache.total_bytes() / 2**20
    workloads = [(f"stage2_batch_{n}", [base] * n, [0] * n, num_blocks)
                 for n in args.num_seqs]
    workloads += [
        ("stage2_dynamic_32", [mixed[i % 3] for i in range(32)],
         [(i // 8) * 2 for i in range(32)], num_blocks),
        ("stage2_preemption_3", [base] * 3, [0] * 3,
         max(4, math.ceil((len(base) + args.max_tokens - 1) / 16))),
    ]
    for name, prompts, arrival_steps, blocks in workloads:
        result = measure(name, lambda: run_paged(
            runner, prompts, arrival_steps, max_tokens=args.max_tokens, num_blocks=blocks,
        ), args.warmups, args.samples)
        if "preemption" in name:
            assert all(r["preemptions"] > 0 for r in result["samples"])
        if "dynamic" in name:
            assert all(r["mixed_steps"] > 0 for r in result["samples"])
        report["workloads"][name] = dict(
            prompt_lengths=list(map(len, prompts)), arrival_steps=arrival_steps,
            logical_num_blocks=blocks, **result)
        save()
    report["environment"]["nvidia_smi_after"] = command_output(["nvidia-smi"])
    save()
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
