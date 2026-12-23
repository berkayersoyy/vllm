#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Subprocess-isolated A/B benchmark & numerical parity check on H200.

Runs Baseline (`VLLM_ENGINE_DIR` unset) vs Hardware Engine (`VLLM_ENGINE_DIR=<dir>`)
in separate fresh Python subprocesses so monkeypatches, compile caches, and CUDA
allocators never cross-contaminate.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PARITY_PROMPTS = [
    (
        "Explain how Tensor Cores accelerate FP8 matrix multiplication on Hopper "
        "GPUs in 3 concise bullet points."
    ),
    (
        "Write a Python function `top_k_routing(logits, k)` using PyTorch and "
        "explain its complexity."
    ),
    (
        "List the seven geographical regions of Turkey with one major city "
        "example for each region."
    ),
    (
        "Solve step by step: If 8 servers process 5,120 requests in 16 seconds "
        "at steady state, how many requests do 5 servers process in 24 seconds?"
    ),
]


def _run_worker(args: argparse.Namespace) -> int:
    import torch

    from vllm import LLM, SamplingParams

    mode = args.worker_mode
    t_init_start = time.perf_counter()
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_dtype": args.kv_cache_dtype,
        "async_scheduling": True,
    }
    if args.quantization and args.quantization != "none":
        llm_kwargs["quantization"] = args.quantization

    llm = LLM(**llm_kwargs)
    init_sec = time.perf_counter() - t_init_start

    # 1. Greedy parity & logprobs check
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=64, logprobs=1)
    greedy_outs = llm.generate(PARITY_PROMPTS, sp_greedy)
    parity_records = []
    for out in greedy_outs:
        comp = out.outputs[0]
        top_lps: list[float] = []
        if comp.logprobs:
            for step_lp in comp.logprobs[:16]:
                if step_lp:
                    first_tok = next(iter(step_lp.values()))
                    top_lps.append(round(float(first_tok.logprob), 5))
        parity_records.append(
            {
                "token_ids": list(comp.token_ids),
                "text_preview": comp.text[:160],
                "first_16_logprobs": top_lps,
            }
        )

    # Warmup steady-state decode
    _ = llm.generate(
        ["Warmup steady state generation."] * 8,
        SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True),
    )
    torch.accelerator.synchronize()

    # 2. Throughput & latency across batch sizes
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    base_prompt = (
        "Analyze the architectural trade-offs between dense feed-forward networks "
        "and fine-grained Mixture-of-Experts layers in modern large language models, "
        "focusing on memory bandwidth, arithmetic intensity, and routing overhead."
    )
    batch_metrics: dict[str, Any] = {}
    for bs in batch_sizes:
        prompts = [f"[Req {i}] {base_prompt}" for i in range(bs)]
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=args.output_len,
            ignore_eos=True,
        )
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        torch.accelerator.synchronize()
        elapsed = time.perf_counter() - t0

        out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        in_tokens = sum(len(o.prompt_token_ids) for o in outs)
        out_tps = out_tokens / max(elapsed, 1e-6)
        per_req_tps = out_tps / bs
        tpot_ms = (elapsed * 1000.0) / max(args.output_len, 1)
        batch_metrics[str(bs)] = {
            "elapsed_s": round(elapsed, 3),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "output_tok_s": round(out_tps, 1),
            "per_req_tok_s": round(per_req_tps, 2),
            "approx_step_ms": round(tpot_ms, 2),
        }

    payload = {
        "mode": mode,
        "engine_dir": os.environ.get("VLLM_ENGINE_DIR", ""),
        "init_seconds": round(init_sec, 2),
        "parity": parity_records,
        "batches": batch_metrics,
    }
    Path(args.worker_out).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def _spawn_run(
    label: str,
    args: argparse.Namespace,
    out_json: Path,
    extra_env: dict[str, str],
) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("VLLM_ENGINE_DIR", None)
    env.pop("VLLM_TUNED_CONFIG_FOLDER", None)
    env.update(extra_env)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-mode",
        label,
        "--worker-out",
        str(out_json),
        "--model",
        args.model,
        "--engine-dir",
        args.engine_dir,
        "--quantization",
        args.quantization,
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--tp",
        str(args.tp),
        "--batch-sizes",
        args.batch_sizes,
        "--output-len",
        str(args.output_len),
    ]
    print(f"\n=== Running [{label}] ===")
    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _print_comparison(base: dict[str, Any], opt: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("## vLLM Core Baseline vs Super Engine (`VLLM_ENGINE_DIR`) A/B Report")
    print("=" * 78)
    b_init = base["init_seconds"]
    o_init = opt["init_seconds"]
    init_sp = b_init / max(o_init, 1e-6)

    print("\n### Summary Table (Models on Top, Metrics on Left)")
    print("| Metric | Core Baseline | Super Engine (`VLLM_ENGINE_DIR`) | Speedup |")
    print("| :--- | ---: | ---: | ---: |")
    print(
        f"| **Startup / Init Time (s)** | {b_init:.2f} s | {o_init:.2f} s | "
        f"**{init_sp:.2f}x** |"
    )
    for bs, b_row in base["batches"].items():
        o_row = opt["batches"][bs]
        sp = o_row["output_tok_s"] / max(b_row["output_tok_s"], 1e-6)
        print(
            f"| **Batch {bs} Output Throughput (tok/s)** | "
            f"{b_row['output_tok_s']:,.1f} | {o_row['output_tok_s']:,.1f} | "
            f"**{sp:.2f}x** |"
        )
        print(
            f"| **Batch {bs} Step Latency (ms/step)** | "
            f"{b_row['approx_step_ms']:.2f} ms | {o_row['approx_step_ms']:.2f} ms | "
            f"**{sp:.2f}x** |"
        )

    print("\n### Greedy Output & Logprob Parity")
    # Note: MoE activation quant is upgraded from batch-wide per-tensor FP8 to
    # per-token FP8 in HW Engine (higher numerical accuracy), so minor divergence
    # after dozens of tokens can happen; check prefix match & logprob closeness.
    for i, (bp, op) in enumerate(zip(base["parity"], opt["parity"])):
        b_ids = bp["token_ids"]
        o_ids = op["token_ids"]
        common_prefix = 0
        for a, b in zip(b_ids, o_ids):
            if a != b:
                break
            common_prefix += 1
        n_lp = min(len(bp["first_16_logprobs"]), len(op["first_16_logprobs"]))
        mean_lp_diff = sum(
            abs(bp["first_16_logprobs"][j] - op["first_16_logprobs"][j])
            for j in range(n_lp)
        ) / max(n_lp, 1)
        print(
            f"- Prompt {i}: greedy prefix `{common_prefix}/{len(b_ids)}` tokens | "
            f"mean |Δ logprob| (first {n_lp} steps) = `{mean_lp_diff:.4f}`"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A/B benchmark: Baseline vLLM vs VLLM_ENGINE_DIR on H200"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine-dir", default="")
    parser.add_argument("--quantization", default="fp8")
    parser.add_argument("--kv-cache-dtype", default="fp8")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--batch-sizes", default="1,8,32,64,128")
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument(
        "--report-out",
        "--output-json",
        dest="report_out",
        default="ab_benchmark_report.json",
        help="Combined JSON report",
    )
    parser.add_argument(
        "--reuse-baseline",
        action="store_true",
        help="Reuse existing *_baseline.json if present instead of re-running baseline",
    )
    parser.add_argument("--worker-mode", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_mode is not None:
        return _run_worker(args)

    engine_dir = Path(args.engine_dir).expanduser().resolve()
    if not engine_dir.is_dir():
        raise SystemExit(
            f"Engine directory not found: {engine_dir}. Run `vllm-engine build` first."
        )

    out_path = Path(args.report_out).resolve()
    base_json = out_path.with_name(out_path.stem + "_baseline.json")
    opt_json = out_path.with_name(out_path.stem + "_hw_engine.json")

    if args.reuse_baseline and base_json.is_file():
        print(f"\n=== Reusing existing [baseline] from {base_json} ===")
        base_res = json.loads(base_json.read_text(encoding="utf-8"))
    else:
        base_res = _spawn_run("baseline", args, base_json, extra_env={})
    opt_res = _spawn_run(
        "hw_engine",
        args,
        opt_json,
        extra_env={"VLLM_ENGINE_DIR": str(engine_dir)},
    )

    combined = {"baseline": base_res, "hw_engine": opt_res}
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    _print_comparison(base_res, opt_res)
    print(f"\nSaved full JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
