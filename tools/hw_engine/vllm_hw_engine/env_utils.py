# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware fingerprinting, model config inspection, and manifest management."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vllm_hw_engine import ENV_ENGINE_DIR, MANIFEST_FILENAME

SCHEMA_VERSION = 2


@dataclass
class FeatureFlags:
    enable_dense_act_quant_fusion: bool = True
    enable_moe_per_token_fp8: bool = True
    enable_moe_act_quant_fusion: bool = True
    enable_moe_w2_tuned_config: bool = True
    enable_gemma4_norm_router_fusion: bool = True
    enable_gemma4_post_ffn_fusion: bool = True
    enable_ceph_prefetch: bool = True
    enable_startup_plan: bool = True


@dataclass
class EngineManifest:
    schema_version: int
    engine_version: str
    created_at: str
    model_path: str
    quantization: str | None
    tp_size: int
    hardware: dict[str, Any]
    model_arch: dict[str, Any]
    features: dict[str, bool] = field(default_factory=dict)
    kernel_benchmarks: dict[str, Any] = field(default_factory=dict)
    moe_tuning_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, engine_dir: str | Path) -> Path:
        out_dir = Path(engine_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest_path

    @classmethod
    def load(cls, engine_dir: str | Path) -> EngineManifest | None:
        manifest_path = Path(engine_dir) / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return None
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION:
            return None
        return cls(**raw)


def get_hardware_fingerprint() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import vllm

        info["vllm_version"] = vllm.__version__
    except Exception:
        info["vllm_version"] = "unknown"

    try:
        import triton

        info["triton_version"] = triton.__version__
    except Exception:
        info["triton_version"] = "unknown"

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "device_name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "sm_arch": props.major * 10 + props.minor,
                "multi_processor_count": props.multi_processor_count,
                "total_memory_gib": round(props.total_memory / (1024**3), 2),
            }
        )
    return info


def inspect_model_architecture(model_path: str) -> dict[str, Any]:
    """Read HF config.json (locally or via transformers) without loading weights."""
    cfg_file = Path(model_path) / "config.json"
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    else:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        raw = hf_cfg.to_dict()

    architectures = raw.get("architectures", [])
    text_cfg = raw.get("text_config", raw)
    model_type = text_cfg.get("model_type") or raw.get("model_type", "unknown")

    num_experts = (
        text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or 0
    )
    top_k = (
        text_cfg.get("top_k_experts")
        or text_cfg.get("num_experts_per_tok")
        or text_cfg.get("top_k")
        or 0
    )
    moe_inter = (
        text_cfg.get("moe_intermediate_size")
        or text_cfg.get("expert_intermediate_size")
        or 0
    )
    hidden_act = (
        text_cfg.get("hidden_activation") or text_cfg.get("hidden_act") or "silu"
    )

    return {
        "architectures": architectures,
        "root_model_type": raw.get("model_type", model_type),
        "text_model_type": model_type,
        "hidden_size": int(text_cfg.get("hidden_size", 0)),
        "intermediate_size": int(text_cfg.get("intermediate_size", 0)),
        "num_hidden_layers": int(text_cfg.get("num_hidden_layers", 0)),
        "num_experts": int(num_experts),
        "top_k_experts": int(top_k),
        "moe_intermediate_size": int(moe_inter),
        "shared_expert_intermediate_size": int(
            text_cfg.get("shared_expert_intermediate_size", 0) or 0
        ),
        "hidden_activation": str(hidden_act),
        "rms_norm_eps": float(text_cfg.get("rms_norm_eps", 1e-6)),
        "hidden_size_per_layer_input": int(
            text_cfg.get("hidden_size_per_layer_input", 0) or 0
        ),
        "use_double_wide_mlp": bool(text_cfg.get("use_double_wide_mlp", False)),
        "num_kv_shared_layers": int(text_cfg.get("num_kv_shared_layers", 0) or 0),
    }


def resolve_engine_dir() -> Path | None:
    raw = os.environ.get(ENV_ENGINE_DIR, "").strip()
    if not raw:
        return None
    path = Path(os.path.expanduser(raw)).resolve()
    return path if path.is_dir() else None


def configure_engine_environment(
    engine_dir: Path,
    features: dict[str, bool] | None = None,
) -> dict[str, str]:
    """Wire vLLM / Triton / FlashInfer cache & tuned-config paths into engine_dir."""
    feats = features or {}
    tuned_dir = engine_dir / "tuned_configs"
    vllm_cache = engine_dir / "vllm_cache"
    triton_cache = engine_dir / "triton_cache"
    flashinfer_cache = engine_dir / "flashinfer_cache"

    for d in (tuned_dir, vllm_cache, triton_cache, flashinfer_cache):
        d.mkdir(parents=True, exist_ok=True)

    applied: dict[str, str] = {}

    def _set_default(key: str, val: str) -> None:
        os.environ[key] = val
        applied[key] = val

    _set_default("VLLM_TUNED_CONFIG_FOLDER", str(tuned_dir))
    if "VLLM_CACHE_ROOT" not in os.environ:
        _set_default("VLLM_CACHE_ROOT", str(vllm_cache))
    if "TRITON_CACHE_DIR" not in os.environ:
        _set_default("TRITON_CACHE_DIR", str(triton_cache))
    if "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" not in os.environ:
        _set_default("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(flashinfer_cache))
    if (
        feats.get("enable_startup_plan", True)
        and "VLLM_ENABLE_STARTUP_PLAN" not in os.environ
    ):
        _set_default("VLLM_ENABLE_STARTUP_PLAN", "1")

    # Refresh vllm.envs cache if already frozen, and clear MoE config cache.
    try:
        import vllm.envs as envs

        if envs._is_envs_cache_enabled():
            envs.disable_envs_cache()
            envs.enable_envs_cache()
    except Exception:
        pass

    try:
        from vllm.model_executor.layers.fused_moe.fused_moe import get_moe_configs

        get_moe_configs.cache_clear()
    except Exception:
        pass

    return applied
