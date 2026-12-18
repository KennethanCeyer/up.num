# Performance & Benchmarks

`up.num` targets C/Rust throughput without requiring external runtime dependencies. Detailed timings live in the charts and tables below; the notes summarize the underlying kernel design.

## Peer-Library Suite (GCP `n2-standard-8`)

Measured on an isolated ephemeral GCP `n2-standard-8` VM (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 31.3 GB RAM, Ubuntu 24.04.5 LTS, `up 0.4.1`) via [`bench-n2-gcp.yml` run `50242655070`](https://github.com/KennethanCeyer/up/actions/runs/50242655070).

- **Setup**: 1 thread pinned across every library (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `faer::Parallelism::None`, `workers=1`), OS page caches dropped before timing, warmup + median of 7–11 runs, Peak RSS via `/usr/bin/time -v`.
- **Verification**: All participating peers pass matrix residual (`< 1e-10`) and cross-peer FP64 checksum checks. Raw p95 and checksum data are stored in [benchmarks/results.json](../benchmarks/results.json).

![up.num GCP n2-standard-8 benchmarks](./assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.num GCP n2-standard-8 benchmarks](./assets/bench_n2_light.svg#gh-light-mode-only)

| Workload | `up.num` (`-O3`) | `up.num` (pure) | NumPy 2.5.5 | SciPy 1.18.1 | C++ Eigen/BLAS/FFTW | Rust faer/ndarray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 256x256 | **0.599 ms** | 0.826 ms | 0.632 ms | 0.625 ms | 0.628 ms | 0.826 ms |
| Dense GEMM 512x512 | **4.272 ms** | 7.951 ms | 4.383 ms | 4.454 ms | 4.426 ms | 5.927 ms |
| LU Solve 256x256 | **0.486 ms** | 0.486 ms | 0.676 ms | 0.998 ms | 0.676 ms | 0.507 ms |
| Cholesky 256x256 | 0.308 ms | 0.308 ms | 0.621 ms | 0.459 ms | 0.322 ms | **0.307 ms** |
| Householder QR 128x128 | **0.366 ms** | 0.835 ms | 0.927 ms | 0.741 ms | 0.456 ms | 0.429 ms |
| Thin SVD 64x64 | **0.286 ms** | 0.320 ms | 0.619 ms | 0.613 ms | 1.544 ms | 0.552 ms |
| Symmetric Eigh 64x64 | **0.225 ms** | 0.224 ms | 0.389 ms | 0.539 ms | 0.315 ms | 0.332 ms |
| 1D FFT 16,384 | **0.044 ms** | 0.151 ms | 0.201 ms | 0.095 ms | 0.070 ms | 0.053 ms |
| 1D FFT 65,536 | **0.253 ms** | 0.677 ms | 1.146 ms | 0.615 ms | 0.399 ms | 0.372 ms |
| 2D FFT 256x256 | **0.280 ms** | 1.122 ms | 0.780 ms | 0.346 ms | 0.902 ms | 0.841 ms |
| Broadcast Add + Sum 500K | **0.112 ms** | 0.121 ms | 0.566 ms | - | 0.597 ms | 0.595 ms |
| Fused 5 Op Chain 1M | **0.484 ms** | 0.526 ms | 4.976 ms | - | 0.555 ms | 1.217 ms |
| CSR Sparse CG 4,096 | **0.231 ms** | 0.228 ms | - | 0.916 ms | 0.345 ms | 0.504 ms |
| Peak Process RSS | **18.08 MB** | 18.02 MB | 83.11 MB | 82.47 MB | 28.45 MB | 25.30 MB |

**Summary:**
- **Linear algebra**: Zero-copy `cPtr()` dispatch leads on GEMM and QR; pure-`up` BLIS 4x8 SIMD matches Rust `faer` on 256x256 GEMM (`0.826 ms`) with zero external BLAS, and pure-`up` LU, Cholesky, Eigh, and SVD stay competitive with or ahead of every peer.
- **Spectral FFT**: Split-guru FFTW3 plan reuse removes interleaved-complex packing overhead on 1D and 2D transforms; pure-`up` falls back to fused radix-4 butterflies.
- **Streaming & sparse**: `.lazy()` folds affine ops and row broadcasts algebraically into a single SIMD pass with zero intermediate buffers, and `csrCgSolveInto` reuses workspace vectors in place. Lazy backend probing keeps Peak RSS at 18.1 MB.

## Hardware Accelerator Benchmarks (`@device`)

Measured on real accelerator hosts with `up 0.4.1 -O3 --fp-contract` (2 warmups + median of 5 runs, `maxAbsDiff` verified against pure-`up` SIMD FP64):

| Host & Accelerator | Workload | Pure-`up` SIMD | Accelerated (`@device`) | Speedup | `maxAbsDiff` |
| --- | --- | ---: | ---: | ---: | ---: |
| Apple M2 Pro (macOS arm64) | GEMM 512x512 (`@device("mps")` FP64 AMX) | 6.013 ms | **0.451 ms** | 13.3x | 0.0 |
| Apple M2 Pro (macOS arm64) | GEMM 512x512 (`@device("mps", precision="fp32")`) | 6.013 ms | **0.320 ms** | 18.8x | 1.1e-4 |
| Apple M2 Pro (macOS arm64) | GEMM 1024x1024 (`@device("mps")` FP64 AMX) | 44.765 ms | **3.486 ms** | 12.8x | 0.0 |
| NVIDIA RTX 2080 SUPER (Windows) | GEMM 256x256 (`@device("cuda")` cuBLAS) | 13.000 ms | **1.000 ms** | 13.0x | 7.8e-14 |
| NVIDIA RTX 2080 SUPER (Windows) | GEMM 512x512 (`@device("cuda")` cuBLAS) | 106.000 ms | **3.000 ms** | 35.3x | 2.1e-13 |
| NVIDIA RTX 2080 SUPER (Windows) | GEMM 1024x1024 (`@device("gpu")` cuBLAS) | 856.000 ms | **14.000 ms** | 61.1x | 9.9e-14 |
| NVIDIA RTX 2080 SUPER (WSL2) | GEMM 1024x1024 (`@device("cuda")` cuBLAS) | 689.289 ms | **15.971 ms** | 43.2x | 0.0 |

On Apple Silicon, Accelerate AMX outperforms Metal GPU `MPSMatrixMultiplication` for host-FP64 arrays up through 2048x2048 (and Metal has no native FP64 GEMM), so `@device("mps")` dispatches directly to Accelerate AMX (`cblas_dgemm`/`cblas_sgemm`) and `vDSP` (`vDSP_dotprD`, `vDSP_sveD`, `vDSP_vabsD`, `vDSP_vclipD`). On NVIDIA GPUs, `@device("cuda")` / `@device("gpu")` dispatches directly to `cublasDgemm_v2` and falls back silently to CUDA Driver API detection (`nvcuda.dll`/`libcuda.so.1`) and BLAS/SIMD when cuBLAS is absent.

## Extended 22 Workload Comparison vs NumPy 2.5.5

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
| Fused 5 Op Chain 1M | **2.208 ms** | 2.231 ms | 12.017 ms | 5.44x |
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
# 22 workload NumPy comparison (1 thread)
OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs

# 14 workload peer-library suite (1 thread)
node benchmarks/peers/run_peers.mjs

# Isolated GCP n2-standard-8 workflow
gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
  -f ref=main -f suite=repo -f target_repo=up.num -f target_ref=main -f bench_profile=ml-audio
```
