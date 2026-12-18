# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA Triton fused kernels and torch.compile-safe custom ops for vllm_hw_engine.

All kernels obey Model Runner V1/V2 steady-state invariants:
- Zero CPU/GPU synchronization (no .item(), no host tensor reads, no boolean indexing).
- Registered via `direct_register_custom_op` with exact `fake_impl` and
  `mutates_args=[]` for full `torch.compile` and `FULL_AND_PIECEWISE` CUDA graphs.
- Preserve exact intermediate BF16 rounding boundaries of vLLM's native CUDA kernels.
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_FP8_MIN, _FP8_MAX = get_fp8_min_max()
# Match `dynamic_per_token_scaled_fp8_quant` scale floor in csrc/quantization/fp8/.
_FP8_MIN_SCALING_FACTOR = 1.0 / (_FP8_MAX * 512.0)

_OPS_REGISTERED = False


def _choose_row_warps(cols: int) -> int:
    if cols <= 1024:
        return 4
    if cols <= 4096:
        return 8
    return 16


# ---------------------------------------------------------------------------
# 1. Fused GeluAndMul(approximate="tanh") + Dynamic Per-Token FP8 Quant
#    & Fused SiluAndMul + Dynamic Per-Token FP8 Quant (CUDA)
# ---------------------------------------------------------------------------


@triton.jit
def _gelu_tanh_elem(g):
    beta = 0.7978845608028654  # sqrt(2 / pi)
    kappa = 0.044715
    inner = beta * (g + kappa * g * g * g)
    return 0.5 * g * (1.0 + tl.extra.cuda.libdevice.tanh(inner))


@triton.jit
def _gated_act_mul_fp8_token_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_experts,
    d,
    stride_x,
    stride_q,
    fp8_max,
    min_scale,
    IS_GELU_TANH: tl.constexpr,
    HAS_MASK: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        expert = tl.load(topk_ids_ptr + row)
        if (expert < 0) | (expert >= num_experts):
            return
        if tl.load(expert_map_ptr + expert) < 0:
            return

    x_row = x_ptr + row * stride_x
    q_row = q_ptr + row * stride_q
    dt = x_ptr.dtype.element_ty

    o0 = tl.arange(0, B0)
    m0 = o0 < d
    g0 = tl.load(x_row + o0, mask=m0, other=0.0).to(tl.float32)
    u0 = tl.load(x_row + d + o0, mask=m0, other=0.0).to(tl.float32)
    if IS_GELU_TANH:
        a0 = _gelu_tanh_elem(g0).to(dt).to(tl.float32)
    else:
        a0 = (g0 * tl.sigmoid(g0)).to(dt).to(tl.float32)
    v0 = (a0 * u0).to(dt).to(tl.float32)
    amax = tl.max(tl.where(m0, tl.abs(v0), 0.0), axis=0)

    if B1 > 0:
        o1 = B0 + tl.arange(0, B1)
        m1 = o1 < d
        g1 = tl.load(x_row + o1, mask=m1, other=0.0).to(tl.float32)
        u1 = tl.load(x_row + d + o1, mask=m1, other=0.0).to(tl.float32)
        if IS_GELU_TANH:
            a1 = _gelu_tanh_elem(g1).to(dt).to(tl.float32)
        else:
            a1 = (g1 * tl.sigmoid(g1)).to(dt).to(tl.float32)
        v1 = (a1 * u1).to(dt).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.where(m1, tl.abs(v1), 0.0), axis=0))

    scale = tl.maximum(amax / fp8_max, min_scale)
    q0 = tl.clamp(v0 / scale, -fp8_max, fp8_max)
    tl.store(q_row + o0, q0.to(q_ptr.dtype.element_ty), mask=m0)
    if B1 > 0:
        q1 = tl.clamp(v1 / scale, -fp8_max, fp8_max)
        tl.store(q_row + o1, q1.to(q_ptr.dtype.element_ty), mask=m1)
    tl.store(scale_ptr + row, scale)


def launch_gated_act_mul_token_quant(
    x: torch.Tensor,
    *,
    is_gelu_tanh: bool,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.stride(-1) == 1 and x.size(1) % 2 == 0
    rows, d = x.size(0), x.size(1) // 2
    fp8_dtype = current_platform.fp8_dtype()
    q = torch.empty((rows, d), dtype=fp8_dtype, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows == 0:
        return q, scale

    has_mask = False
    ids = emap = x
    if topk_ids is not None and expert_map is not None:
        has_mask = True
        ids = topk_ids.reshape(-1)
        emap = expert_map
        if num_experts is None:
            num_experts = expert_map.numel()

    b0 = 1 << (d.bit_length() - 1)
    b1 = triton.next_power_of_2(d - b0) if d > b0 else 0
    _gated_act_mul_fp8_token_quant_kernel[(rows,)](
        x,
        q,
        scale,
        ids,
        emap,
        num_experts or 0,
        d,
        x.stride(0),
        q.stride(0),
        _FP8_MAX,
        _FP8_MIN_SCALING_FACTOR,
        IS_GELU_TANH=is_gelu_tanh,
        HAS_MASK=has_mask,
        B0=b0,
        B1=b1,
        num_warps=_choose_row_warps(d),
    )
    return q, scale


def _hw_gelu_tanh_mul_fp8_per_token_quant_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_gated_act_mul_token_quant(x, is_gelu_tanh=True)


def _hw_silu_mul_fp8_per_token_quant_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch_gated_act_mul_token_quant(x, is_gelu_tanh=False)


def _hw_gated_act_mul_fp8_per_token_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1] // 2
    return (
        torch.empty(
            (x.shape[0], d), dtype=current_platform.fp8_dtype(), device=x.device
        ),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


def cuda_gelu_tanh_mul_fp8_per_token_quant(
    x: torch.Tensor, linear: torch.nn.Module
) -> QuantizedActivation:
    orig_shape = x.shape[:-1] + (x.shape[-1] // 2,)
    q, scale = torch.ops.vllm.hw_gelu_tanh_mul_fp8_per_token_quant(
        x.view(-1, x.shape[-1])
    )
    return QuantizedActivation(
        data=q.view(orig_shape),
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=torch.Size(orig_shape),
        quant_key=kFp8DynamicTokenSym,
    )


def cuda_silu_mul_fp8_per_token_quant(
    x: torch.Tensor, linear: torch.nn.Module
) -> QuantizedActivation:
    orig_shape = x.shape[:-1] + (x.shape[-1] // 2,)
    q, scale = torch.ops.vllm.hw_silu_mul_fp8_per_token_quant(x.view(-1, x.shape[-1]))
    return QuantizedActivation(
        data=q.view(orig_shape),
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=torch.Size(orig_shape),
        quant_key=kFp8DynamicTokenSym,
    )


# ---------------------------------------------------------------------------
# 2. Gemma4 Dual-RMSNorm + Router Scale Prep Kernel
#    Computes both:
#      hidden_2    = rmsnorm(residual, ff2_weight, eps)
#      router_prep = (rmsnorm_noweight(residual, eps) * root_size) * router_scale
#    in a single HBM read of `residual` while preserving exact BF16 casts.
# ---------------------------------------------------------------------------


@triton.jit
def _gemma4_dual_rmsnorm_router_prep_kernel(
    res_ptr,
    ff2_w_ptr,
    router_scale_ptr,
    root_size_ptr,
    out_ff2_ptr,
    out_router_ptr,
    H,
    stride_res,
    stride_ff2,
    stride_router,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    dt = res_ptr.dtype.element_ty
    x = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / H
    rstd = tl.math.rsqrt(var + eps)
    normed = x * rstd

    w_ff2 = tl.load(ff2_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ff2_out = (normed * w_ff2).to(dt)
    tl.store(out_ff2_ptr + row * stride_ff2 + offs, ff2_out, mask=mask)

    # Match Gemma4Router.forward exact BF16 intermediate casts:
    #   x = self.norm(x)                 -> bf16
    #   x = x * self.root_size.to(bf16)  -> bf16
    #   x = x * self.scale.to(bf16)      -> bf16
    normed_dt = normed.to(dt).to(tl.float32)
    root_s = tl.load(root_size_ptr).to(dt).to(tl.float32)
    scaled_1 = (normed_dt * root_s).to(dt).to(tl.float32)
    r_scale = (
        tl.load(router_scale_ptr + offs, mask=mask, other=0.0).to(dt).to(tl.float32)
    )
    router_in = (scaled_1 * r_scale).to(dt)
    tl.store(out_router_ptr + row * stride_router + offs, router_in, mask=mask)


def _hw_gemma4_dual_rmsnorm_router_prep_impl(
    residual: torch.Tensor,
    ff2_weight: torch.Tensor,
    router_scale: torch.Tensor,
    root_size: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = residual.shape
    H = orig_shape[-1]
    res_2d = residual.view(-1, H)
    rows = res_2d.shape[0]
    out_ff2 = torch.empty_like(res_2d)
    out_router = torch.empty_like(res_2d)
    if rows == 0:
        return out_ff2.view(orig_shape), out_router.view(orig_shape)

    block_h = triton.next_power_of_2(H)
    _gemma4_dual_rmsnorm_router_prep_kernel[(rows,)](
        res_2d,
        ff2_weight,
        router_scale,
        root_size,
        out_ff2,
        out_router,
        H,
        res_2d.stride(0),
        out_ff2.stride(0),
        out_router.stride(0),
        eps,
        BLOCK_H=block_h,
        num_warps=_choose_row_warps(H),
    )
    return out_ff2.view(orig_shape), out_router.view(orig_shape)


def _hw_gemma4_dual_rmsnorm_router_prep_fake(
    residual: torch.Tensor,
    ff2_weight: torch.Tensor,
    router_scale: torch.Tensor,
    root_size: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


# ---------------------------------------------------------------------------
# 3. Gemma4 Post-FFN Triple-RMSNorm + Residual + LayerScalar Epilogue Fusion
#    Replaces 5 separate ops at the end of every Gemma4DecoderLayer:
#      h1 = post_feedforward_layernorm_1(mlp_out)
#      h2 = post_feedforward_layernorm_2(moe_out)
#      h  = post_feedforward_layernorm(h1 + h2)
#      out = (h + residual) * layer_scalar
# ---------------------------------------------------------------------------


@triton.jit
def _gemma4_post_ffn_merge_kernel(
    mlp_ptr,
    moe_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    wpost_ptr,
    scalar_ptr,
    out_ptr,
    H,
    stride_mlp,
    stride_moe,
    stride_res,
    stride_out,
    eps1,
    eps2,
    eps_post,
    HAS_SCALAR: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    dt = mlp_ptr.dtype.element_ty

    m = tl.load(mlp_ptr + row * stride_mlp + offs, mask=mask, other=0.0).to(tl.float32)
    rstd1 = tl.math.rsqrt(tl.sum(tl.where(mask, m * m, 0.0), axis=0) / H + eps1)
    w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h1 = (m * rstd1 * w1).to(dt).to(tl.float32)

    e = tl.load(moe_ptr + row * stride_moe + offs, mask=mask, other=0.0).to(tl.float32)
    rstd2 = tl.math.rsqrt(tl.sum(tl.where(mask, e * e, 0.0), axis=0) / H + eps2)
    w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h2 = (e * rstd2 * w2).to(dt).to(tl.float32)

    comb = (h1 + h2).to(dt).to(tl.float32)
    rstd_post = tl.math.rsqrt(
        tl.sum(tl.where(mask, comb * comb, 0.0), axis=0) / H + eps_post
    )
    wpost = tl.load(wpost_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    hpost = (comb * rstd_post * wpost).to(dt).to(tl.float32)

    res = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    out = (hpost + res).to(dt)
    if HAS_SCALAR:
        s = tl.load(scalar_ptr).to(dt).to(tl.float32)
        out = (out.to(tl.float32) * s).to(dt)

    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def _hw_gemma4_post_ffn_merge_impl(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps1: float,
    eps2: float,
    eps_post: float,
    apply_scalar: bool,
) -> torch.Tensor:
    orig_shape = mlp_out.shape
    H = orig_shape[-1]
    mlp_2d = mlp_out.view(-1, H)
    moe_2d = moe_out.view(-1, H)
    res_2d = residual.view(-1, H)
    rows = mlp_2d.shape[0]
    out_2d = torch.empty_like(mlp_2d)
    if rows == 0:
        return out_2d.view(orig_shape)

    block_h = triton.next_power_of_2(H)
    _gemma4_post_ffn_merge_kernel[(rows,)](
        mlp_2d,
        moe_2d,
        res_2d,
        w1,
        w2,
        w_post,
        layer_scalar,
        out_2d,
        H,
        mlp_2d.stride(0),
        moe_2d.stride(0),
        res_2d.stride(0),
        out_2d.stride(0),
        eps1,
        eps2,
        eps_post,
        HAS_SCALAR=apply_scalar,
        BLOCK_H=block_h,
        num_warps=_choose_row_warps(H),
    )
    return out_2d.view(orig_shape)


def _hw_gemma4_post_ffn_merge_fake(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps1: float,
    eps2: float,
    eps_post: float,
    apply_scalar: bool,
) -> torch.Tensor:
    return torch.empty_like(mlp_out)


def ensure_custom_ops_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    if not hasattr(torch.ops.vllm, "hw_gelu_tanh_mul_fp8_per_token_quant"):
        direct_register_custom_op(
            op_name="hw_gelu_tanh_mul_fp8_per_token_quant",
            op_func=_hw_gelu_tanh_mul_fp8_per_token_quant_impl,
            mutates_args=[],
            fake_impl=_hw_gated_act_mul_fp8_per_token_quant_fake,
        )
    if not hasattr(torch.ops.vllm, "hw_silu_mul_fp8_per_token_quant"):
        direct_register_custom_op(
            op_name="hw_silu_mul_fp8_per_token_quant",
            op_func=_hw_silu_mul_fp8_per_token_quant_impl,
            mutates_args=[],
            fake_impl=_hw_gated_act_mul_fp8_per_token_quant_fake,
        )
    if not hasattr(torch.ops.vllm, "hw_gemma4_dual_rmsnorm_router_prep"):
        direct_register_custom_op(
            op_name="hw_gemma4_dual_rmsnorm_router_prep",
            op_func=_hw_gemma4_dual_rmsnorm_router_prep_impl,
            mutates_args=[],
            fake_impl=_hw_gemma4_dual_rmsnorm_router_prep_fake,
        )
    if not hasattr(torch.ops.vllm, "hw_gemma4_post_ffn_merge"):
        direct_register_custom_op(
            op_name="hw_gemma4_post_ffn_merge",
            op_func=_hw_gemma4_post_ffn_merge_impl,
            mutates_args=[],
            fake_impl=_hw_gemma4_post_ffn_merge_fake,
        )
    _OPS_REGISTERED = True
