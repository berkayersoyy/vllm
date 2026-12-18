# `vllm-hw-engine`: Optional Hardware-Specific Engine Builder & Plugin for vLLM

`vllm-hw-engine` provides an **opt-in TensorRT-LLM-style offline build + runtime profile workflow** for vLLM (`latest` / `v0.35+`) with **zero C++/CUDA rebuilds** and **zero impact when `VLLM_ENGINE_DIR` is unset**.

## What It Optimizes

1. **CUDA Fused Gated-Activation + Per-Token FP8 Quantization (`GeluAndMul` & `SiluAndMul`)**:
   - Registers `torch.compile`-safe Triton kernels (`hw_gelu_tanh_mul_fp8_per_token_quant`, `hw_silu_mul_fp8_per_token_quant`) into vLLM's `QuantizedActivation` / `_FUSED_ACT_QUANT` producer registry on CUDA (`~3x` faster than unfused activation + `scaled_fp8_quant`).
   - Exposes `input_quant_key` on `Fp8PerTensorOnlineLinearMethod` (`--quantization fp8`) and wires `Qwen3MLP` alongside `Gemma4MLP` / `LlamaMLP` / `Qwen3MoeMLP`.
2. **Online FP8 MoE Per-Token Dynamic Quantization + Single-Kernel MoE Act+Quant**:
   - Upgrades `Fp8PerTensorOnlineMoEMethod` from batch-wide `kFp8DynamicTensorSym` to per-token `kFp8DynamicTokenSym` (`TritonExperts`), eliminating batch-wide scale cross-talk and collapsing 4 intermediate launches (`activation`, `topk_ids >= 0`, `masked_amax_scale`, `scaled_fp8_quant`) into 1 fused kernel for both `GELU_TANH` and `SILU`.
3. **Hardware-Specific Dual-Stage (`W13` + `W2`) Triton MoE Autotuning**:
   - Benchmarks both `W13` (`gate_up`) and `W2` (`down`) across token buckets on the target GPU, writing exact `get_config_file_name(...)` `.json` and `_down.json` configs while pre-warming Triton cubins to prevent runtime JIT spikes.
4. **Gemma 4 Layer-Norm, Router & Post-FFN Epilogue Fusions**:
   - Fuses `pre_feedforward_layernorm_2(residual)` + `router.norm(residual) * root_size * router.scale` into a single HBM read while leaving `pre_feedforward_layernorm` untouched for `RMSNormQuantFusionPass`.
   - Fuses the 5-op post-FFN epilogue (`post_feedforward_layernorm_1`, `post_feedforward_layernorm_2`, `+`, `post_feedforward_layernorm`, `(h + residual) * layer_scalar`) into 1 single-pass Triton custom op.
5. **Startup & Storage Acceleration**:
   - Auto-enables multi-threaded `safetensors_load_strategy="prefetch"` on CEPH / FUSE network filesystems and persists `VLLM_ENABLE_STARTUP_PLAN=1`, `torch.compile`, Triton, and FlashInfer caches inside `$VLLM_ENGINE_DIR`.

## Quickstart (NVIDIA H200)

```bash
# 1. Install plugin into existing vLLM environment (no C++ build, no extra deps)
pip install -e tools/hw_engine --no-deps

# 2. Build hardware-specific engine profile (~3-5 min for MoE tuning; add --warmup-compile for full cache warmup)
vllm-engine build \
  --model google/gemma-4-26B-A4B-it \
  --output-dir ./engines/gemma4-26b-h200-fp8 \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.95 \
  --warmup-compile

# 3. Serve with your unchanged production command + VLLM_ENGINE_DIR
VLLM_ENGINE_DIR=./engines/gemma4-26b-h200-fp8 \
vllm serve google/gemma-4-26B-A4B-it \
  --served-model-name gemma-4-26B-A4B-it \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.95 \
  --enable-auto-tool-choice \
  --reasoning-parser gemma4 \
  --tool-call-parser gemma4 \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --chat-template-content-format openai \
  --async-scheduling
```
