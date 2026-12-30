# tensor.sdr

Functional, zero-boilerplate Deep Learning framework for **Sidra**.

- **Plain ADTs as Models**: `data Linear { weight: Tensor, bias: Option Tensor } : Params, StateDict` — zero `Mk*`, zero proc-macros, zero `.grad` / `zero_grad()`.
- **Local-Tape Reverse-Mode AD & Activation Checkpointing**: `valueAndGrad(model, lossFn)`, `customVjp` hook, and `checkpoint(x, fn)` for $O(\sqrt{L})$ activation memory.
- **Shape-Agnostic, Scalar-Lifted JIT Kernel Fusion (`src/jit.sdr`)**: `jit1` / `jit2` / `jit3` trace elementwise chains into a compact DAG, lift all scalar constants into a runtime buffer, and emit a single fused Metal MSL (or CUDA NVRTC) kernel cached by topology signature — **0 recompilations when shape or scalar hyperparameters change**.
- **Zero-C macOS Stack (Pure Sidra CPU + Metal/MPS GPU)**:
  - **CPU (`src/cpu.sdr` + `src/backend.sdr`)**: 0 lines of C! All elementwise, N-D broadcasting, reductions, norms, activations, RoPE, PRNG, and fused AdamW kernels are written in pure Sidra; GEMM/BGEMM calls `cblas_sgemm` directly via `extern noalloc` (Apple Accelerate on macOS / OpenBLAS on Linux).
  - **Apple GPU (`src/metal.sdr`)**: 0 lines of C / Objective-C! Direct ARM64 `objc_msgSend` into Apple Metal + `MPSMatrixMultiplication` + runtime-compiled MSL compute shaders + Unified Memory (`MTLResourceStorageModeShared`) + deferred `MTLCommandBuffer` batching.
  - **CUDA (`native/cuda.cu`)**: Optional NVIDIA GPU backend (`cublasSgemm` / `cublasSgemmStridedBatched` + single-launch multi-tensor fused AdamW + CUDA kernels, auto-detected when `nvcc` is on `PATH`).
- **Optimizers**: Pure functional `AdamW` and `Muon` (5-step Newton-Schulz orthogonalization for 2D matrices).
- **HuggingFace Interoperability**: Pure-Sidra `safetensors` reader/writer + `StateDict` auto-deriving (`Named` field paths match `LlamaForCausalLM` 1-to-1) + `config.json` exporter.

## Quickstart

```sh
sidra test
```

## Example

```sidra
use tensor.tensor.{Cpu, fromI32List, crossEntropy}
use tensor.ad.valueAndGrad
use tensor.nn.{LMConfig, rngNew, initCausalLM, causalLMFwd}
use tensor.optim.{defaultMuon, muonInit, muonStep}
use tensor.safetensors.saveSafetensors

let cfg = LMConfig {
    vocabSize: 16, hiddenSize: 32, intermediateSize: 64,
    numLayers: 2, numHeads: 4, rmsNormEps: 1.0e-5, ropeTheta: 10000.0,
    device: Cpu,
};
let (lm0, _) = initCausalLM(cfg, rngNew(42));
let (loss, grads) = valueAndGrad(lm0, (m) -> crossEntropy(causalLMFwd(m, inp), tgt));
let (lm1, st1) = muonStep(defaultMuon(0.03), muonInit(lm0), lm0, grads);
let _ = saveSafetensors("model.safetensors", lm1);
```

## Multi-Backend Auto-Detection

`tensor.sdr` declares platform and toolchain rules via `[[target.native.when]]` in `sidra.toml` — downstream apps just add `tensor` to `[deps]` and run `sidra build` / `sidra test` with zero manual flags:

- **macOS**: automatically enables Apple Accelerate (`cblas_sgemm` + `vDSP`).
- **Linux (CPU)**: automatically detects `openblas` via `pkg-config`, falling back to portable cache-tiled C11.
- **Linux (NVIDIA GPU)**: automatically detects `nvcc` on `PATH`, compiles `native/cuda.cu`, and links `cudart` + `cublas` (disable with `SIDRA_DISABLE_TOOL=nvcc`).
