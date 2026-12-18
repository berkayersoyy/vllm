# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional hardware-specific engine builder and runtime plugin for vLLM."""

__version__ = "0.2.0"

ENV_ENGINE_DIR = "VLLM_ENGINE_DIR"
MANIFEST_FILENAME = "engine_manifest.json"

__all__ = [
    "ENV_ENGINE_DIR",
    "MANIFEST_FILENAME",
    "__version__",
]
