# tensor.sdr — Architecture & Engineering Rules

## Branch, Worktree & Pull Request Workflow (No Direct Push to `main`)

`main` is protected on GitHub and gated by `Test (linux-x86_64)`. `Test (darwin-arm64)` runs automatically on `push` to `main`, `workflow_dispatch`, PRs touching `native/**`/`src/metal.sdr`/`src/backend.sdr`/`sidra.toml`, or PRs labeled `run-macos`.

1. **Never edit or commit directly on `main` in `~/code/tensor.sdr`**:
   - Keep `~/code/tensor.sdr` strictly on clean `main` (`git pull --ff-only`).
   - Always open an isolated `git worktree` on a feature/fix branch (`git -C ~/code/tensor.sdr worktree add -b <type>/<topic> <workspace>/tensor-wt origin/main`).
2. **Open a Pull Request & wait for CI before merging**:
   - Push your branch (`git push -u origin <branch>`), open a PR via `gh pr create`, and merge only after `Test (linux-x86_64)` (and `Test (darwin-arm64)` when triggered) succeeds.
   - Do not self-merge breaking public API changes without user review.

## Design Philosophy
- **Pure Sidra first**: CPU kernels (`src/cpu.sdr`), Apple Metal + MPS (`src/metal.sdr`), reverse-mode AD (`src/tensor.sdr`, `src/ad.sdr`), JIT fusion (`src/jit.sdr`), optimizers (`src/optim.sdr`), and Safetensors I/O (`src/safetensors.sdr`) are written in pure Sidra without C glue.
- **Keep `tensor.sdr` domain-agnostic**: Do not put model- or task-specific custom kernels (e.g. RWKV-7 recurrence scans) into `tensor.sdr`. Downstream projects should build custom ops on top of `customVjp` and `tensor.cuda` / `tensor.metal`.
- **Declarative native builds**: Use `[[target.native.when]]` in `sidra.toml` for platform/toolchain rules (`os`, `tool`, `pkg_config`). Never add hardware-specific logic to the `sidra` compiler.
- **No dead C glue**: Avoid C vtables or redundant header files in `native/`.

## Critical Pitfalls & Rules

### 1. FFI `extern noalloc` for Async GPU Launches
- In Sidra, plain `extern "sym"` wraps every call in `_setjmp` + `gc_enter_blocking`/`gc_leave_blocking`.
- Every **asynchronous** CUDA kernel launch or lightweight query in `src/cuda.sdr` **must** use `extern noalloc "sdr_cu_*"`; otherwise hundreds of microsecond-scale launches per training step burn significant CPU overhead.
- Reserve plain `extern` only for genuinely blocking calls (`sdr_cu_sync`, `sdr_cu_h2d`, `sdr_cu_d2h`, reductions with D2H readback like `sdr_cu_sum_all` / `sdr_cu_sum_sq` / `sdr_cu_ce_f` / `sdr_cu_ce_b`, and host-side `sdr_cu_randn`).

### 2. CUDA `block_reduce_*` Trailing `__syncthreads()`
- In `native/cuda.cu`, `block_reduce_sum` and `block_reduce_max` use static `__shared__ float sh[256]`.
- Both helpers **must** end with `__syncthreads()` after reading `float res = sh[0]` and before returning.
- Without the trailing barrier, back-to-back calls inside the same kernel (`k_rms_b`, `k_ln_b`, `k_sm_f`, `k_ce_fwd_loss`) let fast warps overwrite `sh[tid]` for the second reduction before slow warps read `sh[0]` from the first, causing silent data races and NaN by step 2.

### 3. Apple Metal ARM64 ABI, MSL & Unified Memory
- `MTLSize` is 24 bytes (> 16B), so AAPCS64 passes it **indirectly by pointer** (`sys.ffi.withStack(24, ...)` / `local stackBytes(24)` `local Ptr`), never as 3 integer register arguments to `objc_msgSend`.
- Metal tensors use Unified Memory (`MTLResourceStorageModeShared = 0`) with deferred `MTLCommandBuffer` batching. Any CPU read/write on a Metal tensor **must** call `syncDevice(dev)` first to commit and wait for pending GPU work.
- In MSL shader strings, `half` is a reserved keyword (16-bit float) — never name local variables `half`.

### 4. JIT Fusion Backend Safety (`src/jit.sdr`)
- `jit1` / `jit2` / `jit3` support CPU (single-pass fused), Apple Metal (runtime MSL), and NVIDIA CUDA (runtime `dlopen("libnvrtc.so")` + `libcuda.so.1` PTX compilation with graceful fallback to eager if `libnvrtc` is unavailable).
- Keep JIT topology signatures **shape-agnostic and scalar-value-agnostic** (lift all scalar constants into `tr.scalars`, pass `numel` at runtime).
- In `src/ops.sdr`, route JIT-traceable ops through `tryJitBin` / `tryJitUnary` rather than duplicating eager + `customVjp` blocks.

### 5. Cross-Platform Static `extern` Stubs
- Because Sidra currently resolves `extern "sym"` statically without indirect function-pointer calls:
  - `native/cuda_weak_stubs.c` provides `__attribute__((weak))` no-op fallbacks for `sdr_cu_*` when `nvcc` is absent; `native/cuda.cu` overrides them with strong definitions when `nvcc` is present.
  - `native/metal_stubs_linux.c` is compiled **only** on Linux (`[[target.native.when]] os = "linux"`) to satisfy link-time Metal/ObjC symbols.
- Whenever adding, removing, or changing the signature of any `sdr_cu_*` symbol, update **all three** files together: `native/cuda.cu`, `native/cuda_weak_stubs.c`, and `src/cuda.sdr`.

### 6. CUDA Async Memory Pool, Uninitialized Allocations & Tensor Cores
- `allocTensorOn` on CUDA allocates from the default async memory pool (`cudaMallocAsync` / `cudaFreeAsync`, `ReleaseThreshold = UINT64_MAX`) **without zero-filling**. Any op that accumulates into an output buffer (e.g., `catAxis` or custom atomic kernels) **must** use `zerosOn` or `cudaZero` (`cudaMemsetAsync`), never assume `allocTensorOn` is zeroed.
- Never call synchronous `cudaMemset` in `native/cuda.cu` — always use `cudaMemsetAsync(..., 0)`.
- `cublasSgemm` enables `CUBLAS_TF32_TENSOR_OP_MATH` by default; `setCudaBf16(true)` switches GEMM/BGEMM to `cublasGemmEx` with `CUBLAS_COMPUTE_32F_FAST_16BF` (keeping FP32 buffers/accumulators).

### 7. Sidra Language Gotchas
- `Int` literals are 32-bit; express 64-bit constants via `Int64` conversions or keep 64-bit RNG bit-mixing in C/CUDA.
- Lambda parameters that access record fields need explicit type annotations (e.g. `(g: Tensor) -> ...`).

## Verification
- Run `~/.sidra/bin/sidra test` on macOS (verifies CPU, broadcasting, gradcheck, AdamW, Muon, HF Safetensors, Metal/MPS, JIT fusion zero-recompile, and activation checkpointing).
- When modifying `native/cuda.cu`, also verify on a CUDA host (`nvcc` available) that `sidra test` compiles and runs cleanly.

## 纯 Sidra 工程铁律

- **纯 Sidra 铁律**：本仓库业务逻辑一律用纯 Sidra（`.sdr`）编写，只允许最小平台宿主胶水（如系统/Web/Metal/Audio API 桥接）；严禁绕道用 TS/JS/Swift/Python 等写业务逻辑。若 Sidra 语言或标准库对目标平台支持不足，优先补齐 Sidra 自身能力而非在下游绕道。
- **Verify 规范**：可判定不变量优先用 `sidra verify`（`verified def`）覆盖并接入热路径单一事实来源；严禁手写脱离生产迁移函数的独立纸面 `*_protocol.sdr` 模型。
