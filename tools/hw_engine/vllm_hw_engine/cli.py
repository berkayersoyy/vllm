# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI for `vllm-engine` (`build`, `inspect`, `verify`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from vllm_hw_engine.env_utils import (
    EngineManifest,
    FeatureFlags,
    get_hardware_fingerprint,
    inspect_model_architecture,
)


def _cmd_build(args: argparse.Namespace) -> int:
    from vllm_hw_engine.builder import build_hardware_engine

    quant = None if args.quantization in (None, "", "none") else args.quantization
    manifest = build_hardware_engine(
        model_path=args.model,
        output_dir=args.output_dir,
        quantization=quant,
        tp_size=args.tensor_parallel_size,
        tune_profile=args.tune_profile,
        skip_moe_tune=args.skip_moe_tune,
        warmup_compile=args.warmup_compile,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        async_scheduling=not args.no_async_scheduling,
    )
    resolved_dir = Path(args.output_dir).resolve()
    print("\n[vllm-engine] Build complete. Activate at serve time via:")
    print(f"  VLLM_ENGINE_DIR={resolved_dir} vllm serve {args.model} ...")
    _ = manifest
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    manifest = EngineManifest.load(args.engine_dir)
    if manifest is None:
        print(
            f"Error: No valid engine_manifest.json found in {args.engine_dir}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from vllm_hw_engine.builder import verify_and_benchmark_fusions

    hw = get_hardware_fingerprint()
    arch = inspect_model_architecture(args.model)
    features = FeatureFlags()
    res = verify_and_benchmark_fusions(arch, features)
    print(
        json.dumps(
            {
                "hardware": hw,
                "model_arch": arch,
                "verified_features": asdict(features),
                "benchmarks": res,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-engine",
        description="Hardware-specific engine builder & autotuner for vLLM",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="Profile hardware, autotune MoE tiles, and build an engine directory",
    )
    p_build.add_argument("--model", required=True, help="Model path or HF repo ID")
    p_build.add_argument(
        "--output-dir", required=True, help="Output directory for engine artifacts"
    )
    p_build.add_argument(
        "--quantization",
        default="fp8",
        help="Online/offline quantization method (default: fp8; use 'none' for bf16)",
    )
    p_build.add_argument(
        "-tp",
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size (default: 1)",
    )
    p_build.add_argument(
        "--tune-profile",
        choices=("fast", "thorough"),
        default="fast",
        help="MoE tile search space depth (default: fast, ~3-5 min on H200)",
    )
    p_build.add_argument(
        "--skip-moe-tune",
        action="store_true",
        help="Skip MoE Triton tile autotuning",
    )
    p_build.add_argument(
        "--warmup-compile",
        action="store_true",
        help="Run a one-shot LLM warmup boot to populate torch.compile & startup_plan",
    )
    p_build.add_argument("--kv-cache-dtype", default="fp8")
    p_build.add_argument("--max-model-len", type=int, default=65536)
    p_build.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    p_build.add_argument("--no-async-scheduling", action="store_true")
    p_build.set_defaults(func=_cmd_build)

    p_inspect = sub.add_parser("inspect", help="Inspect a built engine directory")
    p_inspect.add_argument("engine_dir", help="Path to engine directory")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_verify = sub.add_parser(
        "verify", help="Run numerical parity & microbenchmarks for a model's shapes"
    )
    p_verify.add_argument("--model", required=True, help="Model path or HF repo ID")
    p_verify.set_defaults(func=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
