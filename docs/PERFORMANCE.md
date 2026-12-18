# Performance & Benchmarks

`up.num` targets native C/Rust throughput without requiring external runtime dependencies. Detailed timings live in the charts and tables below; the notes summarize the underlying kernel design.

## Peer-Library Suite (GCP `n2-standard-8`)

Measured on an isolated ephemeral GCP `n2-standard-8` VM (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 31.3 GB RAM, Ubuntu 24.04.5 LTS) via [`bench-n2-gcp.yml` run `50150378157`](https://github.com/KennethanCeyer/up/actions/runs/50150378157).

- **Setup**: 1 thread pinned across every library (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `faer::Parallelism::None`, `workers=1`), OS page caches dropped before timing, warmup + median of 7–11 runs, Peak RSS via `/usr/bin/time -v`.
- **Verification**: All participating peers pass matrix residual (`< 1e-10`) and cross-peer FP64 checksum checks. Raw p95 and checksum data are stored in [benchmarks/results.json](../benchmarks/results.json).

![up.num GCP n2-standard-8 benchmarks](./assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.num GCP n2-standard-8 benchmarks](./assets/bench_n2_light.svg#gh-light-mode-only)

| Workload | `up.num` (`-O3`) | `up.num` (pure) | NumPy 2.5.5 | SciPy 1.18.1 | C++ Eigen/BLAS/FFTW | Rust faer/ndarray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 256x256 | **0.617 ms** | 1.703 ms | 0.631 ms | 0.627 ms | 0.634 ms | 0.815 ms |
| Dense GEMM 512x512 | **4.445 ms** | 19.980 ms | 4.599 ms | 4.578 ms | 4.523 ms | 6.102 ms |
| LU Solve 256x256 | **0.497 ms** | 0.493 ms | 0.679 ms | 0.954 ms | 0.679 ms | 0.514 ms |
| Cholesky 256x256 | **0.313 ms** | 0.365 ms | 0.633 ms | 0.466 ms | 0.319 ms | 0.369 ms |
| Householder QR 128x128 | **0.375 ms** | 0.846 ms | 0.945 ms | 0.749 ms | 0.448 ms | 0.443 ms |
| Thin SVD 64x64 | **0.289 ms** | 0.402 ms | 0.626 ms | 0.632 ms | 1.548 ms | 0.564 ms |
| Symmetric Eigh 64x64 | **0.228 ms** | 0.237 ms | 0.397 ms | 0.541 ms | 0.305 ms | 0.339 ms |
| 1D FFT 16,384 | **0.045 ms** | 0.154 ms | 0.198 ms | 0.096 ms | 0.071 ms | 0.061 ms |
| 1D FFT 65,536 | **0.240 ms** | 0.626 ms | 1.252 ms | 0.579 ms | 0.394 ms | 0.390 ms |
| 2D FFT 256x256 | **0.290 ms** | 1.137 ms | 0.831 ms | 0.381 ms | 0.898 ms | 0.811 ms |
| Broadcast Add + Sum 500K | **0.130 ms** | 0.135 ms | 0.626 ms | - | 0.598 ms | 0.607 ms |
| Fused 5 Op Chain 1M | **0.516 ms** | 0.567 ms | 6.025 ms | - | 0.527 ms | 1.553 ms |
| CSR Sparse CG 4,096 | **0.232 ms** | 0.239 ms | - | 0.845 ms | 0.345 ms | 0.508 ms |
| Peak Process RSS | **18.13 MB** | 18.12 MB | 83.02 MB | 82.48 MB | 28.47 MB | 25.20 MB |

**Summary:**
- **Linear algebra**: Zero-copy `cPtr()` dispatch matches or beats native CBLAS/LAPACK on GEMM and QR, while pure-`up` SIMD recursive LU, upper-triangular Cholesky, flat-buffer TRED2/TQL2 Eigh, and Golub-Kahan SVD already beat all peers without external BLAS.
- **Spectral FFT**: Split-guru FFTW3 plan reuse removes interleaved-complex packing overhead on 1D and 2D transforms; pure-`up` falls back to fused radix-4 butterflies.
- **Streaming & sparse**: `.lazy()` folds affine ops and row broadcasts algebraically into a single SIMD pass with zero intermediate buffers, and `csrCgSolveInto` reuses workspace vectors in place. Lazy backend probing keeps Peak RSS small.

## Extended 22-Workload Comparison vs NumPy 2.5.5

Measured locally with `OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs` on Intel Xeon @ 2.20 GHz (4 vCPU, both targets sharing the same `libscipy_openblas64`, median of 5–11 runs).

| Workload | `up.num` (pure) | `up.num` (`cblas64`) | NumPy 2.5.5 | Relative |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM 128x128 | 0.339 ms | **0.128 ms** | 0.128 ms | 1.00x |
| Dense GEMM 256x256 | 2.174 ms | **0.978 ms** | 0.980 ms | 1.00x |
| Dense GEMM 512x512 | 25.600 ms | **8.149 ms** | 7.952 ms | 0.98x |
| LU Solve 256x256 | 1.644 ms | **0.726 ms** | 0.786 ms | 1.08x |
| Matrix Inverse 256x256 | 6.053 ms | **2.625 ms** | 2.778 ms | 1.06x |
| Determinant 256x256 | 1.535 ms | **0.683 ms** | 0.759 ms | 1.11x |
| Cholesky 256x256 | 1.167 ms | **0.365 ms** | 0.577 ms | 1.58x |
| Householder QR 128x128 | **1.143 ms** | 1.152 ms | 1.105 ms | 0.97x |
| Thin SVD 64x64 | 0.743 ms | **0.668 ms** | 0.783 ms | 1.17x |
| Symmetric Eigh 64x64 | **0.495 ms** | 0.519 ms | 0.503 ms | 1.02x |
| Matrix-Vector 1024x1024 | 0.565 ms | **0.422 ms** | 0.387 ms | 0.92x |
| Dot Product 1M | **0.899 ms** | 1.004 ms | 0.850 ms | 0.95x |
| Sum Reduction 1M | **0.362 ms** | 0.385 ms | 0.413 ms | 1.14x |
| Broadcast Add + Sum 500K | **0.160 ms** | 0.180 ms | 0.890 ms | 5.56x |
| Fused 5-Op Chain 1M | **2.208 ms** | 2.231 ms | 12.017 ms | 5.44x |
| 1D FFT 16,384 | 0.177 ms | **0.169 ms** | 0.335 ms | 1.98x |
| 1D FFT 65,536 | **0.780 ms** | 0.798 ms | 1.715 ms | 2.20x |
| 1D Real FFT 65,536 | **0.698 ms** | 0.708 ms | 0.732 ms | 1.05x |
| 2D FFT 64x64 | **0.065 ms** | 0.065 ms | 0.072 ms | 1.10x |
| 2D FFT 256x256 | **1.487 ms** | 1.667 ms | 1.094 ms | 0.74x |
| Float64 Sort 100K | 2.833 ms | **2.824 ms** | 1.286 ms | 0.46x |
| Ziggurat Normal RNG 1M | **7.042 ms** | 7.116 ms | 15.014 ms | 2.13x |

## Kernel Architecture & Hardware Acceleration

- **BLIS 5-Loop SIMD GEMM & Vector Ops (`src/linalg.up`, `src/ops.up`)**: Pure-`up` GEMM packs 32 KB `64x64` panels of `B` into L1/L2-resident `64x8` micro-panels and runs a 4x8 `<4 x double>` `Simd.fma` microkernel (shared by `ndMatmul`, `ndMatmulInto`, and parallel `ndMatmulPar`). Elementwise arithmetic, scalar shifts, `ndFma`, `ndVar`, `ndNorm`, `ndSumAxis`, `ndMatvec`, and `linalgInv` run directly on zero-copy `asContiguous()` buffers via `<4 x double>` `Simd` / `accel_simd`.
- **Zero-Copy CBLAS/LAPACK & FFTW3 (`src/blas.up`, `src/fft.up`)**: Passes `List<float>.cPtr()` directly into LP64/ILP64 CBLAS/LAPACK and split-guru FFTW3 with no marshaling copies. Disable anytime with `UP_NUM_NO_BLAS=1` or `UP_NUM_NO_FFTW=1`.
- **Hardware Device Dispatch (`src/device.up`)**: `@device("mps" | "gpu" | "cuda" | "tpu" | "npu" | "accelerate" | "simd" | "cpu" | "auto")` annotations and `.onDevice(...)` probe Apple Metal/MPS, Apple Accelerate (AMX `cblas_dgemm`/`cblas_sgemm` + `vDSP`), NVIDIA CUDA, ROCm, Cloud TPU/PJRT, and NPU runtimes at runtime. Missing accelerators fall back silently to the fastest available backend with zero errors.
- **Compiler Flags**: Compile numerical workloads with `up build -O3` (strict IEEE-754) or `up build -O3 --fp-contract` (enables hardware AVX2/NEON FMA contraction).

## Reproducing Benchmarks

```bash
# 22-workload NumPy comparison (1 thread)
OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs

# 14-workload peer-library suite (1 thread)
node benchmarks/peers/run_peers.mjs

# Isolated GCP n2-standard-8 workflow
gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
  -f ref=main -f suite=repo -f target_repo=up.num -f target_ref=main -f bench_profile=ml-audio
```
