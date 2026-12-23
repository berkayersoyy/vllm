# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline hardware-specific engine builder & kernel autotuner (`vllm-engine build`)."""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from vllm_hw_engine import __version__
from vllm_hw_engine.env_utils import (
    SCHEMA_VERSION,
    EngineManifest,
    FeatureFlags,
    configure_engine_environment,
    get_hardware_fingerprint,
    inspect_model_architecture,
)

FAST_TOKEN_BUCKETS = [
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    1024,
    2048,
    4096,
]
THOROUGH_TOKEN_BUCKETS = [
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    8192,
]


def _bench_cuda_us(fn, warmup: int = 10, rep: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.accelerator.synchronize()
    return (start.elapsed_time(end) * 1000.0) / rep


def _candidate_w13_configs(
    num_tokens: int, top_k: int, thorough: bool
) -> list[dict[str, int]]:
    routed_rows = num_tokens * top_k
    if routed_rows <= 64:
        block_ms = [16, 32] if not thorough else [16, 32, 64]
    elif routed_rows <= 512:
        block_ms = [16, 32, 64]
    else:
        block_ms = [64, 128] if not thorough else [32, 64, 128]

    block_ns = [64, 128] if not thorough else [64, 128, 256]
    block_ks = [64, 128]
    warps_list = [4, 8]
    stages_list = [3, 4] if not thorough else [2, 3, 4, 5]
    group_ms = [8] if not thorough else [1, 8]

    candidates: list[dict[str, int]] = []
    for bm in block_ms:
        for bn in block_ns:
            for bk in block_ks:
                for nw in warps_list:
                    if bm * bn >= 128 * 256 and nw < 8:
                        continue
                    for ns in stages_list:
                        for gm in group_ms:
                            candidates.append(
                                {
                                    "BLOCK_SIZE_M": bm,
                                    "BLOCK_SIZE_N": bn,
                                    "BLOCK_SIZE_K": bk,
                                    "GROUP_SIZE_M": gm,
                                    "num_warps": nw,
                                    "num_stages": ns,
                                }
                            )
    return candidates


def _candidate_w2_configs(
    fixed_block_m: int, K_w2: int, thorough: bool
) -> list[dict[str, int]]:
    block_ns = [64, 128, 256] if thorough else [64, 128]
    block_ks = [k for k in ([64, 128] if not thorough else [32, 64, 128]) if K_w2 >= k]
    warps_list = [4, 8]
    stages_list = [3, 4] if not thorough else [2, 3, 4, 5]
    group_ms = [8] if not thorough else [1, 8]

    candidates: list[dict[str, int]] = []
    for bn in block_ns:
        for bk in block_ks:
            for nw in warps_list:
                if fixed_block_m * bn >= 128 * 256 and nw < 8:
                    continue
                for ns in stages_list:
                    for gm in group_ms:
                        candidates.append(
                            {
                                "BLOCK_SIZE_M": fixed_block_m,
                                "BLOCK_SIZE_N": bn,
                                "BLOCK_SIZE_K": bk,
                                "GROUP_SIZE_M": gm,
                                "num_warps": nw,
                                "num_stages": ns,
                            }
                        )
    return candidates


def verify_and_benchmark_fusions(
    arch: dict[str, Any],
    features: FeatureFlags,
) -> dict[str, Any]:
    """Validate numerical accuracy and measure speedups on the target GPU."""
    from vllm import _custom_ops as ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.platforms import current_platform
    from vllm_hw_engine.kernels import (
        ensure_custom_ops_registered,
        launch_gated_act_mul_token_quant,
    )

    ensure_custom_ops_registered()
    device = torch.device("cuda:0")
    fp8_dtype = current_platform.fp8_dtype()
    results: dict[str, Any] = {}

    hidden = arch["hidden_size"]
    inter = max(arch["intermediate_size"], 256)
    act_name = arch["hidden_activation"]
    is_gelu_tanh = "gelu" in act_name.lower()

    with set_current_vllm_config(VllmConfig()):
        # 1. Dense / MoE gated activation + per-token FP8 quant parity & speedup
        if inter % 16 == 0 and inter <= 16384:
            act_mod = (
                GeluAndMul(approximate="tanh") if is_gelu_tanh else SiluAndMul()
            ).to(device)
            x_chk = torch.randn((128, 2 * inter), device=device, dtype=torch.bfloat16)
            ref_act = act_mod(x_chk)
            ref_q, ref_s = ops.scaled_fp8_quant(
                ref_act, scale=None, use_per_token_if_dynamic=True
            )
            fused_q, fused_s = launch_gated_act_mul_token_quant(
                x_chk, is_gelu_tanh=is_gelu_tanh
            )
            ref_deq = ref_q.to(torch.float32) * ref_s
            fused_deq = fused_q.to(torch.float32) * fused_s
            cos = torch.nn.functional.cosine_similarity(
                ref_deq.flatten(), fused_deq.flatten(), dim=0
            ).item()
            max_abs = (ref_deq - fused_deq).abs().max().item()

            timings = {}
            for m in (1, 32, 256, 1024):
                xm = torch.randn((m, 2 * inter), device=device, dtype=torch.bfloat16)

                def _unfused(inp: torch.Tensor = xm):
                    y = act_mod(inp)
                    return ops.scaled_fp8_quant(
                        y, scale=None, use_per_token_if_dynamic=True
                    )

                def _fused(inp: torch.Tensor = xm):
                    return launch_gated_act_mul_token_quant(
                        inp, is_gelu_tanh=is_gelu_tanh
                    )

                t_base = _bench_cuda_us(_unfused)
                t_opt = _bench_cuda_us(_fused)
                timings[str(m)] = {
                    "unfused_us": round(t_base, 2),
                    "fused_us": round(t_opt, 2),
                    "speedup": round(t_base / max(t_opt, 1e-6), 2),
                }

            results["gated_act_fp8_token_quant"] = {
                "activation": "gelu_tanh" if is_gelu_tanh else "silu",
                "dim": inter,
                "cosine_similarity": round(cos, 7),
                "max_abs_dequant_diff": round(max_abs, 6),
                "timings": timings,
            }
            if cos < 0.9999:
                features.enable_dense_act_quant_fusion = False
                features.enable_moe_act_quant_fusion = False

        # 2. Gemma4-specific norm + router + post-FFN fusions
        is_gemma4 = "gemma4" in arch["text_model_type"].lower() or any(
            "Gemma4" in a for a in arch["architectures"]
        )
        if is_gemma4 and 0 < hidden <= 8192 and arch["num_experts"] > 0:
            eps = arch["rms_norm_eps"]
            norm_ff2 = RMSNorm(hidden, eps=eps).to(device=device, dtype=torch.bfloat16)
            norm_router = RMSNorm(hidden, eps=eps, has_weight=False).to(
                device=device, dtype=torch.bfloat16
            )
            nn_scale = torch.randn(hidden, device=device, dtype=torch.bfloat16)
            root_size = torch.tensor(hidden**-0.5, device=device, dtype=torch.float32)
            res = torch.randn((64, hidden), device=device, dtype=torch.bfloat16)

            ref_ff2 = norm_ff2(res)
            ref_router_in = (norm_router(res) * root_size.to(torch.bfloat16)) * nn_scale
            opt_ff2, opt_router_in = torch.ops.vllm.hw_gemma4_dual_rmsnorm_router_prep(
                res, norm_ff2.weight, nn_scale, root_size, eps
            )
            diff_ff2 = (ref_ff2.float() - opt_ff2.float()).abs().max().item()
            diff_router_in = (
                (ref_router_in.float() - opt_router_in.float()).abs().max().item()
            )

            t_nr_base = _bench_cuda_us(
                lambda: (
                    norm_ff2(res),
                    (norm_router(res) * root_size.to(torch.bfloat16)) * nn_scale,
                )
            )
            t_nr_opt = _bench_cuda_us(
                lambda: torch.ops.vllm.hw_gemma4_dual_rmsnorm_router_prep(
                    res, norm_ff2.weight, nn_scale, root_size, eps
                )
            )
            results["gemma4_dual_rmsnorm_router_prep"] = {
                "max_abs_diff_ff2": round(diff_ff2, 6),
                "max_abs_diff_router_in": round(diff_router_in, 6),
                "unfused_us_m64": round(t_nr_base, 2),
                "fused_us_m64": round(t_nr_opt, 2),
                "speedup_m64": round(t_nr_base / max(t_nr_opt, 1e-6), 2),
            }
            if max(diff_ff2, diff_router_in) > 5e-2:
                features.enable_gemma4_norm_router_fusion = False

            # Post-FFN 5-op epilogue parity & speedup
            norm1 = RMSNorm(hidden, eps=eps).to(device=device, dtype=torch.bfloat16)
            norm2 = RMSNorm(hidden, eps=eps).to(device=device, dtype=torch.bfloat16)
            norm_post = RMSNorm(hidden, eps=eps).to(device=device, dtype=torch.bfloat16)
            scalar = torch.tensor([0.85], device=device, dtype=torch.bfloat16)
            mlp_o = torch.randn((64, hidden), device=device, dtype=torch.bfloat16)
            moe_o = torch.randn((64, hidden), device=device, dtype=torch.bfloat16)

            def _post_ref():
                h1 = norm1(mlp_o)
                h2 = norm2(moe_o)
                hp = norm_post(h1 + h2)
                return (hp + res) * scalar

            def _post_opt():
                return torch.ops.vllm.hw_gemma4_post_ffn_merge(
                    mlp_o,
                    moe_o,
                    res,
                    norm1.weight,
                    norm2.weight,
                    norm_post.weight,
                    scalar,
                    eps,
                    eps,
                    eps,
                    True,
                )

            ref_post = _post_ref()
            opt_post = _post_opt()
            diff_post = (ref_post.float() - opt_post.float()).abs().max().item()
            t_p_base = _bench_cuda_us(_post_ref)
            t_p_opt = _bench_cuda_us(_post_opt)
            results["gemma4_post_ffn_merge"] = {
                "max_abs_diff": round(diff_post, 6),
                "unfused_us_m64": round(t_p_base, 2),
                "fused_us_m64": round(t_p_opt, 2),
                "speedup_m64": round(t_p_base / max(t_p_opt, 1e-6), 2),
            }
            if diff_post > 5e-2:
                features.enable_gemma4_post_ffn_fusion = False
        else:
            features.enable_gemma4_norm_router_fusion = False
            features.enable_gemma4_post_ffn_fusion = False

    _ = fp8_dtype
    return results


def autotune_moe_triton_configs(
    arch: dict[str, Any],
    tp_size: int,
    quantization: str | None,
    tuned_dir: Path,
    *,
    thorough: bool = False,
) -> dict[str, Any]:
    """Autotune W13 (`gate_up`) and W2 (`down`) Triton MoE configs for target GPU."""
    num_experts = arch["num_experts"]
    top_k = arch["top_k_experts"]
    hidden = arch["hidden_size"]
    moe_inter_global = arch["moe_intermediate_size"]
    if num_experts <= 0 or top_k <= 0 or moe_inter_global <= 0:
        return {"skipped": "Model has no MoE layers"}

    from vllm.model_executor.layers.fused_moe import fused_moe as fm_mod
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        get_config_file_name,
        invoke_fused_moe_triton_kernel,
    )
    from vllm.platforms import current_platform
    from vllm.triton_utils import tl

    moe_inter = moe_inter_global // max(tp_size, 1)
    use_fp8 = quantization in ("fp8", "fp8_ptpc")
    dtype_str = "fp8_w8a8" if use_fp8 else None
    fp8_dtype = current_platform.fp8_dtype()
    device = torch.device("cuda:0")

    w13_file = tuned_dir / get_config_file_name(num_experts, moe_inter, dtype_str, None)
    w2_file = tuned_dir / (w13_file.name.removesuffix(".json") + "_down.json")

    builtin_w13: dict[int, dict[str, int]] = {}
    builtin_cfg_path = (
        Path(fm_mod.__file__).resolve().parent / "configs" / w13_file.name
    )
    if builtin_cfg_path.is_file():
        raw_builtin = json.loads(builtin_cfg_path.read_text(encoding="utf-8"))
        raw_builtin.pop("triton_version", None)
        builtin_w13 = {int(k): v for k, v in raw_builtin.items()}

    print(
        f"[vllm-engine] Autotuning Triton MoE (E={num_experts}, top_k={top_k}, "
        f"H={hidden}, N_inter={moe_inter}, dtype={dtype_str or 'bf16'})..."
    )

    if use_fp8:
        w1 = torch.randn(
            (num_experts, 2 * moe_inter, hidden), device=device, dtype=torch.bfloat16
        ).to(fp8_dtype)
        w2 = torch.randn(
            (num_experts, hidden, moe_inter), device=device, dtype=torch.bfloat16
        ).to(fp8_dtype)
        w1_scale = torch.full((num_experts,), 0.01, device=device, dtype=torch.float32)
        w2_scale = torch.full((num_experts,), 0.01, device=device, dtype=torch.float32)
    else:
        w1 = torch.randn(
            (num_experts, 2 * moe_inter, hidden), device=device, dtype=torch.bfloat16
        )
        w2 = torch.randn(
            (num_experts, hidden, moe_inter), device=device, dtype=torch.bfloat16
        )
        w1_scale = None
        w2_scale = None

    buckets = THOROUGH_TOKEN_BUCKETS if thorough else FAST_TOKEN_BUCKETS
    default_cfg = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 4,
    }

    w13_tuned: dict[str, dict[str, int]] = {}
    w2_tuned: dict[str, dict[str, int]] = {}
    bucket_report: dict[str, Any] = {}

    for m in buckets:
        logits = torch.randn((m, num_experts), device=device, dtype=torch.float32)
        topk_weights, topk_ids = torch.topk(logits, k=top_k, dim=-1)
        topk_weights = torch.softmax(topk_weights, dim=-1).contiguous()
        topk_ids = topk_ids.to(torch.int32).contiguous()

        if use_fp8:
            a1 = torch.randn((m, hidden), device=device, dtype=torch.bfloat16).to(
                fp8_dtype
            )
            a1_scale = torch.full((m, 1), 0.01, device=device, dtype=torch.float32)
            a2 = torch.randn(
                (m * top_k, moe_inter), device=device, dtype=torch.bfloat16
            ).to(fp8_dtype)
            a2_scale = torch.full(
                (m * top_k, 1), 0.01, device=device, dtype=torch.float32
            )
        else:
            a1 = torch.randn((m, hidden), device=device, dtype=torch.bfloat16)
            a1_scale = None
            a2 = torch.randn(
                (m * top_k, moe_inter), device=device, dtype=torch.bfloat16
            )
            a2_scale = None

        c1 = torch.empty((m, top_k, 2 * moe_inter), device=device, dtype=torch.bfloat16)
        c3 = torch.empty((m, top_k, hidden), device=device, dtype=torch.bfloat16)

        def _bench_w13(
            cfg: dict[str, int],
            _t_ids: torch.Tensor = topk_ids,
            _m: int = m,
            _a1: torch.Tensor = a1,
            _a1_s: torch.Tensor | None = a1_scale,
            _c1: torch.Tensor = c1,
        ) -> float:
            s_ids, e_ids, n_pad = _prepare_expert_assignment(
                _t_ids,
                cfg,
                _m,
                top_k,
                num_experts,
                None,
                ignore_invalid_experts=False,
                weights_host_resident=False,
            )
            return _bench_cuda_us(
                lambda: invoke_fused_moe_triton_kernel(
                    _a1,
                    w1,
                    _c1,
                    _a1_s,
                    w1_scale,
                    None,
                    s_ids,
                    e_ids,
                    n_pad,
                    False,
                    top_k,
                    cfg,
                    compute_type=tl.bfloat16,
                    use_fp8_w8a8=use_fp8,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=use_fp8,
                    per_out_ch_quant=False,
                    block_shape=None,
                ),
                warmup=4,
                rep=12,
            )

        base_w13_us = _bench_w13(default_cfg)
        best_w13_cfg = dict(default_cfg)
        best_w13_us = base_w13_us

        w13_cands = _candidate_w13_configs(m, top_k, thorough)
        if builtin_w13:
            nearest_k = min(builtin_w13, key=lambda k: abs(k - m))
            w13_cands = [builtin_w13[nearest_k], *w13_cands]

        for cand in w13_cands:
            try:
                t_us = _bench_w13(cand)
                if t_us < best_w13_us:
                    best_w13_us = t_us
                    best_w13_cfg = dict(cand)
            except Exception:
                continue

        # Fix BLOCK_SIZE_M to best_w13_cfg["BLOCK_SIZE_M"] for W2 alignment safety.
        fixed_bm = best_w13_cfg["BLOCK_SIZE_M"]
        s_ids_w2, e_ids_w2, n_pad_w2 = _prepare_expert_assignment(
            topk_ids,
            best_w13_cfg,
            m,
            top_k,
            num_experts,
            None,
            ignore_invalid_experts=False,
            weights_host_resident=False,
        )

        def _bench_w2(
            cfg: dict[str, int],
            _a2: torch.Tensor = a2,
            _a2_s: torch.Tensor | None = a2_scale,
            _c3: torch.Tensor = c3,
            _tw: torch.Tensor = topk_weights,
            _s_ids: torch.Tensor = s_ids_w2,
            _e_ids: torch.Tensor = e_ids_w2,
            _n_pad: torch.Tensor = n_pad_w2,
        ) -> float:
            return _bench_cuda_us(
                lambda: invoke_fused_moe_triton_kernel(
                    _a2,
                    w2,
                    _c3,
                    _a2_s,
                    w2_scale,
                    _tw,
                    _s_ids,
                    _e_ids,
                    _n_pad,
                    True,
                    1,
                    cfg,
                    compute_type=tl.bfloat16,
                    use_fp8_w8a8=use_fp8,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=use_fp8,
                    per_out_ch_quant=False,
                    block_shape=None,
                ),
                warmup=4,
                rep=12,
            )

        base_w2_cfg = {**default_cfg, "BLOCK_SIZE_M": fixed_bm}
        base_w2_us = _bench_w2(base_w2_cfg)
        best_w2_cfg = dict(base_w2_cfg)
        best_w2_us = base_w2_us

        for cand in _candidate_w2_configs(fixed_bm, moe_inter, thorough):
            try:
                t_us = _bench_w2(cand)
                if t_us < best_w2_us:
                    best_w2_us = t_us
                    best_w2_cfg = dict(cand)
            except Exception:
                continue

        w13_tuned[str(m)] = best_w13_cfg
        w2_tuned[str(m)] = best_w2_cfg
        tot_base = base_w13_us + base_w2_us
        tot_best = best_w13_us + best_w2_us
        speedup = tot_base / max(tot_best, 1e-6)
        bucket_report[str(m)] = {
            "default_total_us": round(tot_base, 2),
            "tuned_total_us": round(tot_best, 2),
            "speedup": round(speedup, 3),
            "w13": best_w13_cfg,
            "w2": best_w2_cfg,
        }
        w13_desc = (
            f"{best_w13_cfg['BLOCK_SIZE_M']}x{best_w13_cfg['BLOCK_SIZE_N']}x"
            f"{best_w13_cfg['BLOCK_SIZE_K']}"
            f"(w{best_w13_cfg['num_warps']},s{best_w13_cfg['num_stages']})"
        )
        w2_desc = (
            f"{best_w2_cfg['BLOCK_SIZE_M']}x{best_w2_cfg['BLOCK_SIZE_N']}x"
            f"{best_w2_cfg['BLOCK_SIZE_K']}"
            f"(w{best_w2_cfg['num_warps']},s{best_w2_cfg['num_stages']})"
        )
        print(
            f"  M={m:5d} | default={tot_base:8.1f} us -> tuned={tot_best:8.1f} us "
            f"({speedup:.2f}x) | W13={w13_desc} W2={w2_desc}"
        )

    tuned_dir.mkdir(parents=True, exist_ok=True)
    w13_file.write_text(json.dumps(w13_tuned, indent=2) + "\n", encoding="utf-8")
    w2_file.write_text(json.dumps(w2_tuned, indent=2) + "\n", encoding="utf-8")
    torch.accelerator.empty_cache()

    return {
        "w13_config_file": w13_file.name,
        "w2_config_file": w2_file.name,
        "buckets": bucket_report,
    }


def warmup_compile_and_startup_plan(
    model_path: str,
    engine_dir: Path,
    *,
    quantization: str | None,
    kv_cache_dtype: str,
    tp_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    async_scheduling: bool,
) -> dict[str, Any]:
    """One-shot engine boot to populate compile, Triton & startup_plan caches."""
    import os

    from vllm import LLM, SamplingParams
    from vllm_hw_engine import ENV_ENGINE_DIR
    from vllm_hw_engine.plugin import register

    os.environ[ENV_ENGINE_DIR] = str(engine_dir)
    register()

    t0 = time.perf_counter()
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": tp_size,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "kv_cache_dtype": kv_cache_dtype,
        "safetensors_load_strategy": "prefetch",
        "async_scheduling": async_scheduling,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    _ = llm.generate(["Warmup hardware engine compile and CUDA graphs."], sp)
    elapsed = time.perf_counter() - t0
    del llm
    torch.accelerator.empty_cache()
    return {"warmup_boot_seconds": round(elapsed, 2)}


def build_hardware_engine(
    *,
    model_path: str,
    output_dir: str | Path,
    quantization: str | None = "fp8",
    tp_size: int = 1,
    tune_profile: str = "fast",
    skip_moe_tune: bool = False,
    warmup_compile: bool = False,
    kv_cache_dtype: str = "fp8",
    max_model_len: int = 65536,
    gpu_memory_utilization: float = 0.95,
    async_scheduling: bool = True,
) -> EngineManifest:
    engine_dir = Path(output_dir).expanduser().resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)

    features = FeatureFlags()
    if quantization not in ("fp8", "fp8_ptpc"):
        features.enable_moe_per_token_fp8 = False
        features.enable_dense_act_quant_fusion = False
        features.enable_moe_act_quant_fusion = False

    configure_engine_environment(engine_dir, asdict(features))

    hw = get_hardware_fingerprint()
    arch = inspect_model_architecture(model_path)
    print(
        f"[vllm-engine] Target GPU: {hw.get('device_name', 'CPU')} "
        f"(CC {hw.get('compute_capability', 'n/a')}, vLLM {hw.get('vllm_version')})"
    )
    print(
        f"[vllm-engine] Model: {arch['architectures']} | H={arch['hidden_size']} "
        f"I={arch['intermediate_size']} L={arch['num_hidden_layers']} "
        f"E={arch['num_experts']} top_k={arch['top_k_experts']} "
        f"MoE_I={arch['moe_intermediate_size']}"
    )

    kernel_benchmarks: dict[str, Any] = {}
    moe_summary: dict[str, Any] = {}
    if hw.get("cuda_available"):
        print("[vllm-engine] Verifying parity & benchmarking fused kernels...")
        kernel_benchmarks = verify_and_benchmark_fusions(arch, features)

        if not skip_moe_tune and arch["num_experts"] > 0:
            moe_summary = autotune_moe_triton_configs(
                arch=arch,
                tp_size=tp_size,
                quantization=quantization,
                tuned_dir=engine_dir / "tuned_configs",
                thorough=(tune_profile == "thorough"),
            )

    manifest = EngineManifest(
        schema_version=SCHEMA_VERSION,
        engine_version=__version__,
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        model_path=str(model_path),
        quantization=quantization,
        tp_size=tp_size,
        hardware=hw,
        model_arch=arch,
        features=asdict(features),
        kernel_benchmarks=kernel_benchmarks,
        moe_tuning_summary=moe_summary,
    )
    manifest_path = manifest.save(engine_dir)
    print(f"[vllm-engine] Saved engine manifest -> {manifest_path}")

    if warmup_compile and hw.get("cuda_available"):
        print(
            "[vllm-engine] Running one-shot warmup boot to pre-populate "
            "torch.compile, Triton, FlashInfer, and startup_plan caches..."
        )
        warmup_info = warmup_compile_and_startup_plan(
            model_path=model_path,
            engine_dir=engine_dir,
            quantization=quantization,
            kv_cache_dtype=kv_cache_dtype,
            tp_size=tp_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            async_scheduling=async_scheduling,
        )
        manifest.kernel_benchmarks["warmup_compile"] = warmup_info
        manifest.save(engine_dir)

    return manifest
