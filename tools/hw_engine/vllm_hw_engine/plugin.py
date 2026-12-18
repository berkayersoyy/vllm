# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM `vllm.general_plugins` entrypoint gated by `VLLM_ENGINE_DIR`."""

from __future__ import annotations

import logging

from vllm_hw_engine import ENV_ENGINE_DIR
from vllm_hw_engine.env_utils import (
    EngineManifest,
    configure_engine_environment,
    resolve_engine_dir,
)

logger = logging.getLogger(__name__)

_PLUGIN_ACTIVATED = False


def register() -> None:
    """Entrypoint loaded by `vllm.plugins.load_general_plugins()` in every process.

    Strictly a no-op when `VLLM_ENGINE_DIR` is unset so standard vLLM deployments
    experience zero behavioral change.
    """
    global _PLUGIN_ACTIVATED
    if _PLUGIN_ACTIVATED:
        return

    engine_dir = resolve_engine_dir()
    if engine_dir is None:
        return

    manifest = EngineManifest.load(engine_dir)
    features = manifest.features if manifest is not None else {}

    applied_env = configure_engine_environment(engine_dir, features)

    from vllm_hw_engine.patches import apply_runtime_patches

    applied_patches = apply_runtime_patches(features)
    _PLUGIN_ACTIVATED = True

    logger.info(
        "[vllm_hw_engine] Activated hardware engine profile from %s=%s "
        "(patches=%s, env=%s)",
        ENV_ENGINE_DIR,
        engine_dir,
        ",".join(applied_patches) if applied_patches else "none",
        ",".join(f"{k}={v}" for k, v in applied_env.items()),
    )
