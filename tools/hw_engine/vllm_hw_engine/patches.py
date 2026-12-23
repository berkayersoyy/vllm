# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Targeted runtime hooks for vllm_hw_engine when VLLM_ENGINE_DIR is active."""

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

_PATCHED_TARGETS: set[str] = set()


def _is_enabled(features: dict[str, bool], name: str, default: bool = True) -> bool:
    return bool(features.get(name, default))


def _patch_online_fp8_linear_and_act_quant(features: dict[str, bool]) -> list[str]:
    applied: list[str] = []
    if not current_platform.is_cuda():
        return applied
    if not _is_enabled(features, "enable_dense_act_quant_fusion", True):
        return applied

    from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
    from vllm.model_executor.layers.fusion import fused_act_quant as faq
    from vllm.model_executor.layers.fusion.quant_activation import (
        expose_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.online import fp8 as online_fp8
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )
    from vllm_hw_engine.kernels import (
        cuda_gelu_tanh_mul_fp8_per_token_quant,
        cuda_silu_mul_fp8_per_token_quant,
        ensure_custom_ops_registered,
    )

    ensure_custom_ops_registered()

    if "fused_act_quant_cuda_token_fp8" not in _PATCHED_TARGETS:

        def _cuda_gelu_tanh_supported(act_fn, x: torch.Tensor, linear) -> bool:
            d = x.shape[-1] // 2
            return (
                getattr(act_fn, "approximate", None) == "tanh"
                and getattr(act_fn._forward_method, "__func__", None)
                is type(act_fn).forward_cuda
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.shape[-1] == 2 * d
                and d % 16 == 0
                and 0 < d <= 16384
            )

        def _cuda_silu_supported(act_fn, x: torch.Tensor, linear) -> bool:
            d = x.shape[-1] // 2
            return (
                getattr(act_fn._forward_method, "__func__", None)
                is type(act_fn).forward_cuda
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.shape[-1] == 2 * d
                and d % 16 == 0
                and 0 < d <= 16384
            )

        gelu_key = (GeluAndMul, kFp8DynamicTokenSym)
        silu_key = (SiluAndMul, kFp8DynamicTokenSym)
        faq._FUSED_ACT_QUANT[gelu_key] = cuda_gelu_tanh_mul_fp8_per_token_quant
        faq._FUSED_ACT_QUANT_SUPPORT[gelu_key] = _cuda_gelu_tanh_supported
        faq._FUSED_ACT_QUANT[silu_key] = cuda_silu_mul_fp8_per_token_quant
        faq._FUSED_ACT_QUANT_SUPPORT[silu_key] = _cuda_silu_supported
        _PATCHED_TARGETS.add("fused_act_quant_cuda_token_fp8")
        applied.append("fused_act_quant_cuda_token_fp8")

    if "online_fp8_expose_input_quant_key" not in _PATCHED_TARGETS:
        import vllm.envs as envs

        linear_cls = online_fp8.Fp8PerTensorOnlineLinearMethod
        orig_pwal = linear_cls.process_weights_after_loading

        def _patched_pwal(self, layer: torch.nn.Module) -> None:
            orig_pwal(self, layer)
            fp8_linear = getattr(self, "fp8_linear", None)
            if fp8_linear is not None and not envs.VLLM_BATCH_INVARIANT:
                expose_input_quant_key(layer, fp8_linear)

        linear_cls.process_weights_after_loading = _patched_pwal
        _PATCHED_TARGETS.add("online_fp8_expose_input_quant_key")
        applied.append("online_fp8_expose_input_quant_key")

    # Wire Qwen3MLP.forward to maybe_fused_act_quant (Gemma4MLP, LlamaMLP, and
    # Qwen3MoeMLP already call maybe_fused_act_quant in latest vLLM).
    if "qwen3_mlp_fused_act_quant" not in _PATCHED_TARGETS:
        try:
            from vllm.model_executor.models import qwen3

            def _qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
                gate_up, _ = self.gate_up_proj(x)
                x = faq.maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
                x, _ = self.down_proj(x)
                return x

            qwen3.Qwen3MLP.forward = _qwen3_mlp_forward
            _PATCHED_TARGETS.add("qwen3_mlp_fused_act_quant")
            applied.append("qwen3_mlp_fused_act_quant")
        except Exception:
            pass

    return applied


def _patch_online_fp8_moe_and_triton_experts(features: dict[str, bool]) -> list[str]:
    applied: list[str] = []
    if not current_platform.is_cuda():
        return applied

    from vllm.model_executor.layers.quantization.online import fp8 as online_fp8
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticTensorSym,
    )
    from vllm_hw_engine.kernels import (
        ensure_custom_ops_registered,
        launch_gated_act_mul_token_quant,
    )

    ensure_custom_ops_registered()

    if (
        _is_enabled(features, "enable_moe_per_token_fp8", True)
        and "online_fp8_moe_per_token" not in _PATCHED_TARGETS
    ):

        def _patched_moe_init(self, *, moe):
            self.per_act_token_quant = True
            online_fp8._Fp8OnlineMoEBase.__init__(
                self,
                weight_block_size=None,
                moe=moe,
                weight_key=kFp8StaticTensorSym,
                activation_key=kFp8DynamicTokenSym,
            )

        online_fp8.Fp8PerTensorOnlineMoEMethod.__init__ = _patched_moe_init
        _PATCHED_TARGETS.add("online_fp8_moe_per_token")
        applied.append("online_fp8_moe_per_token")

    use_fused_moe_act = _is_enabled(features, "enable_moe_act_quant_fusion", True)
    use_w2_tuned = _is_enabled(features, "enable_moe_w2_tuned_config", True)

    if (
        use_fused_moe_act or use_w2_tuned
    ) and "triton_experts_fastpath" not in _PATCHED_TARGETS:
        from vllm.model_executor.layers.fused_moe import get_config
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts import triton_moe as tm
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
            _weights_host_resident,
            get_moe_configs,
            invoke_fused_moe_triton_kernel,
            try_get_optimal_moe_config,
        )
        from vllm.model_executor.layers.fused_moe.utils import (
            _resize_cache,
            moe_kernel_quantize_input,
        )
        from vllm.triton_utils import tl

        orig_apply = tm.TritonExperts.apply

        def _patched_triton_experts_apply(
            self,
            output: torch.Tensor,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            global_num_experts: int,
            expert_map: torch.Tensor | None,
            a1q_scale: torch.Tensor | None,
            a2_scale: torch.Tensor | None,
            workspace13: torch.Tensor,
            workspace2: torch.Tensor,
            expert_tokens_meta,
            apply_router_weight_on_input: bool,
        ):
            can_fastpath = (
                self.quant_config.use_fp8_w8a8
                and self.per_act_token_quant
                and self.block_shape is None
                and a2_scale is None
                and not self.quantization_emulation
                and self._lora_context is None
                and self.activation_config.clamp_limit is None
                and activation in (MoEActivation.GELU_TANH, MoEActivation.SILU)
            )
            if not can_fastpath:
                return orig_apply(
                    self,
                    output=output,
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    a1q_scale=a1q_scale,
                    a2_scale=a2_scale,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=expert_tokens_meta,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                )

            if self.expects_unquantized_inputs:
                assert a1q_scale is None
                hidden_states, a1q_scale = moe_kernel_quantize_input(
                    hidden_states,
                    self.a1_scale,
                    self.quant_dtype,
                    self.per_act_token_quant,
                    self.block_shape,
                    quantization_emulation=False,
                )

            E, num_tokens, N, K, top_k_num = self.moe_problem_size(
                hidden_states, w1, w2, topk_ids
            )
            if global_num_experts == -1:
                global_num_experts = E

            dtype_name = self.quant_config.config_name(hidden_states.dtype)
            config = try_get_optimal_moe_config(
                w1.size(),
                w2.size(),
                top_k_num,
                dtype_name,
                num_tokens,
                block_shape=None,
            )

            compute_dtype = hidden_states.dtype
            if compute_dtype in (
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
                torch.int8,
            ):
                compute_type = tl.bfloat16
            elif compute_dtype == torch.float16:
                compute_type = tl.float16
            else:
                compute_type = tl.float32

            intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
            cache2_dim = self.adjust_N_for_activation(N, activation)
            intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

            hooked = self._uses_post_gemm2_hook(num_tokens)
            defer = (hooked or self.defer_finalize) and num_tokens > 0
            if defer and apply_router_weight_on_input:
                return orig_apply(
                    self,
                    output=output,
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    a1q_scale=a1q_scale,
                    a2_scale=a2_scale,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=expert_tokens_meta,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                )

            skip_invalid = expert_map is not None
            num_align_experts = (
                w1.shape[0] if expert_map is None else global_num_experts
            )
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                _prepare_expert_assignment(
                    topk_ids,
                    config,
                    num_tokens,
                    top_k_num,
                    num_align_experts,
                    expert_map,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    block_shape=None,
                    ignore_invalid_experts=skip_invalid,
                    weights_host_resident=_weights_host_resident(w1, w2),
                )
            )

            input_scale = a1q_scale if a1q_scale is not None else self.a1_scale
            weight_in_gemm1 = (
                apply_router_weight_on_input
                and self.router_weight_application()
                == tm.mk.RouterWeightApplication.GEMM1
            )

            invoke_fused_moe_triton_kernel(
                hidden_states,
                w1,
                intermediate_cache1,
                input_scale,
                self.w1_scale,
                topk_weights if weight_in_gemm1 else None,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                weight_in_gemm1,
                top_k_num,
                config,
                compute_type=compute_type,
                use_fp8_w8a8=True,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=True,
                per_out_ch_quant=self.per_out_ch_quant,
                block_shape=None,
                B_bias=self.w1_bias,
            )

            if use_fused_moe_act and intermediate_cache1.dtype == torch.bfloat16:
                qintermediate_cache2, a2q_scale = launch_gated_act_mul_token_quant(
                    intermediate_cache1.view(-1, N),
                    is_gelu_tanh=(activation == MoEActivation.GELU_TANH),
                    topk_ids=topk_ids if skip_invalid else None,
                    expert_map=expert_map if skip_invalid else None,
                    num_experts=num_align_experts,
                )
            else:
                intermediate_cache2 = _resize_cache(
                    workspace13, (num_tokens * top_k_num, cache2_dim)
                )
                self.activation(
                    activation, intermediate_cache2, intermediate_cache1.view(-1, N)
                )
                qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
                    intermediate_cache2,
                    None,
                    self.quant_dtype,
                    True,
                    None,
                    quantization_emulation=False,
                )

            down_config = config
            if use_w2_tuned and not get_config():
                down_configs = get_moe_configs(
                    E, cache2_dim, dtype_name, None, None, down_moe=True
                )
                if down_configs:
                    best_down = down_configs[
                        min(down_configs, key=lambda m: abs(m - num_tokens))
                    ]
                    # Keep BLOCK_SIZE_M aligned with _prepare_expert_assignment.
                    down_config = {
                        **best_down,
                        "BLOCK_SIZE_M": config["BLOCK_SIZE_M"],
                    }

            invoke_fused_moe_triton_kernel(
                qintermediate_cache2,
                w2,
                intermediate_cache3,
                a2q_scale,
                self.w2_scale,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                not defer
                and self._apply_router_weight_in_gemm2(apply_router_weight_on_input),
                1,
                down_config,
                compute_type=compute_type,
                use_fp8_w8a8=True,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=True,
                per_out_ch_quant=self.per_out_ch_quant,
                block_shape=None,
                B_bias=self.w2_bias,
            )

            if defer:
                routed = tm.route_major_moe_output(
                    intermediate_cache3, topk_weights, topk_ids, expert_map
                )
                if not hooked:
                    return routed
                self._run_post_gemm2_hook(routed, output)
            else:
                self._finalize_expert_output(
                    intermediate_cache3, output, topk_ids, expert_map
                )
            return None

        tm.TritonExperts.apply = _patched_triton_experts_apply
        _PATCHED_TARGETS.add("triton_experts_fastpath")
        applied.append("triton_experts_fastpath")

    return applied


def _patch_gemma4_decoder_layer(features: dict[str, bool]) -> list[str]:
    applied: list[str] = []
    if not current_platform.is_cuda():
        return applied

    fuse_norm_router = _is_enabled(features, "enable_gemma4_norm_router_fusion", True)
    fuse_post_ffn = _is_enabled(features, "enable_gemma4_post_ffn_fusion", True)
    if not (fuse_norm_router or fuse_post_ffn):
        return applied
    if "gemma4_decoder_fusions" in _PATCHED_TARGETS:
        return applied

    from vllm.model_executor.models import gemma4
    from vllm_hw_engine.kernels import ensure_custom_ops_registered

    ensure_custom_ops_registered()

    def _patched_gemma4_decoder_forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.input_layernorm(residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Keep pre_feedforward_layernorm untouched so RMSNormQuantFusionPass
        # continues fusing it with mlp.gate_up_proj dynamic per-token FP8 quant,
        # and share the residual RMSNorm prior to mlp when native norm is active.
        hidden_states, residual = self.pre_feedforward_layernorm(
            hidden_states, residual
        )
        hidden_states_2: torch.Tensor | None = None
        router_in: torch.Tensor | None = None
        if (
            self.enable_moe_block
            and getattr(self, "_share_router_norm", False)
            and self.pre_feedforward_layernorm_2 is not None
            and residual.dtype == self.pre_feedforward_layernorm_2.weight.dtype
        ):
            assert self.router is not None
            normed_residual = self.router.norm(residual)
            hidden_states_2 = normed_residual * self.pre_feedforward_layernorm_2.weight
            router_in = self.router.scale_normed(normed_residual)

        hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            assert self.post_feedforward_layernorm_1 is not None
            assert self.pre_feedforward_layernorm_2 is not None
            assert self.router is not None
            assert self.experts is not None
            assert self.post_feedforward_layernorm_2 is not None

            can_row_fuse = (
                residual.is_cuda
                and residual.dtype == torch.bfloat16
                and residual.is_contiguous()
                and 0 < residual.shape[-1] <= 8192
            )

            if router_in is not None and hidden_states_2 is not None:
                router_logits = self.router.project_scaled(router_in)
            elif fuse_norm_router and can_row_fuse:
                hidden_states_2, router_in = (
                    torch.ops.vllm.hw_gemma4_dual_rmsnorm_router_prep(
                        residual,
                        self.pre_feedforward_layernorm_2.weight,
                        self.router.scale,
                        self.router.root_size,
                        float(self.pre_feedforward_layernorm_2.variance_epsilon),
                    )
                )
                router_logits, _ = self.router.proj(router_in)
            else:
                hidden_states_2 = self.pre_feedforward_layernorm_2(residual)
                router_logits = self.router(residual)

            moe_out = self.experts(hidden_states_2, router_logits)

            has_ple = (
                per_layer_input is not None and self.per_layer_input_gate is not None
            )
            if (
                fuse_post_ffn
                and can_row_fuse
                and hidden_states.is_contiguous()
                and moe_out.is_contiguous()
                and self.layer_scalar.dtype == hidden_states.dtype
            ):
                hidden_states = torch.ops.vllm.hw_gemma4_post_ffn_merge(
                    hidden_states,
                    moe_out,
                    residual,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    float(self.post_feedforward_layernorm_1.variance_epsilon),
                    float(self.post_feedforward_layernorm_2.variance_epsilon),
                    float(self.post_feedforward_layernorm.variance_epsilon),
                    not has_ple,
                )
                if not has_ple:
                    return hidden_states, None
            else:
                hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
                hidden_states_2 = self.post_feedforward_layernorm_2(moe_out)
                hidden_states = hidden_states_1 + hidden_states_2
                hidden_states = self.post_feedforward_layernorm(hidden_states)
                hidden_states = hidden_states + residual
        else:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = hidden_states + residual

        if per_layer_input is not None and self.per_layer_input_gate is not None:
            assert self.per_layer_projection is not None
            assert self.post_per_layer_input_norm is not None
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            gated_per_layer = gate * per_layer_input
            per_layer_contribution = self.per_layer_projection(gated_per_layer)
            per_layer_contribution = self.post_per_layer_input_norm(
                per_layer_contribution
            )
            hidden_states = hidden_states + per_layer_contribution

        hidden_states = hidden_states * self.layer_scalar
        return hidden_states, None

    gemma4.Gemma4DecoderLayer.forward = _patched_gemma4_decoder_forward
    _PATCHED_TARGETS.add("gemma4_decoder_fusions")
    applied.append("gemma4_decoder_fusions")
    return applied


def _patch_ceph_safetensors_prefetch(features: dict[str, bool]) -> list[str]:
    applied: list[str] = []
    if not _is_enabled(features, "enable_ceph_prefetch", True):
        return applied
    if "ceph_safetensors_prefetch" in _PATCHED_TARGETS:
        return applied

    from vllm.model_executor.model_loader import default_loader, weight_utils

    orig_iter = weight_utils.safetensors_weights_iterator

    def _patched_safetensors_weights_iterator(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool,
        safetensors_load_strategy: str | None = None,
        local_expert_ids: set[int] | None = None,
        **kwargs: Any,
    ):
        if safetensors_load_strategy is None and hf_weights_files:
            try:
                fs_type = (weight_utils._get_fs_type(hf_weights_files) or "").lower()
                if "ceph" in fs_type or "fuse" in fs_type or "gluster" in fs_type:
                    total_b = weight_utils._get_checkpoints_size_bytes(hf_weights_files)
                    avail_b = weight_utils.get_available_memory()
                    if total_b <= 0.90 * avail_b:
                        safetensors_load_strategy = "prefetch"
                        logger.info(
                            "[vllm_hw_engine] Network/CEPH filesystem (%s) detected; "
                            "auto-enabling safetensors_load_strategy='prefetch'.",
                            fs_type,
                        )
            except Exception:
                pass
        return orig_iter(
            hf_weights_files,
            use_tqdm_on_load,
            safetensors_load_strategy=safetensors_load_strategy,
            local_expert_ids=local_expert_ids,
            **kwargs,
        )

    weight_utils.safetensors_weights_iterator = _patched_safetensors_weights_iterator
    if getattr(default_loader, "safetensors_weights_iterator", None) is orig_iter:
        default_loader.safetensors_weights_iterator = (
            _patched_safetensors_weights_iterator
        )
    _PATCHED_TARGETS.add("ceph_safetensors_prefetch")
    applied.append("ceph_safetensors_prefetch")
    return applied


def apply_runtime_patches(features: dict[str, bool] | None = None) -> list[str]:
    feats = features or {}
    applied: list[str] = []
    applied.extend(_patch_online_fp8_linear_and_act_quant(feats))
    applied.extend(_patch_online_fp8_moe_and_triton_experts(feats))
    applied.extend(_patch_gemma4_decoder_layer(feats))
    applied.extend(_patch_ceph_safetensors_prefetch(feats))
    return applied
