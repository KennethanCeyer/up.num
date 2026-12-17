# up.num Performance and Peer Library Benchmark Analysis

This document reports both the `up 0.3.0` zero-copy `cPtr()` BLAS + `accel_simd` `<4 x double>` FMA 22-workload benchmark against NumPy 2.5.5 and the isolated GCP `n2-standard-8` 14-workload peer-library audit comparing `up.num` (`-O3`) against NumPy 2.5.5, SciPy 1.18.1, C++20 Eigen 3.4.0 + OpenBLAS + FFTW3, and Rust `faer 0.19` + `ndarray 0.16` + `rustfft 6.2`.

## 22-Workload Head-to-Head vs NumPy 2.5.5 (`up 0.3.0`, Zero-Copy `cPtr()` + `accel_simd`)

Measured with `OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs` on Intel Xeon @ 2.20 GHz (4 vCPUs, 1 thread pinned across both `up.num` and NumPy 2.5.5, sharing the exact same `libscipy_openblas64` library, warmup + median of 5 to 11 timed runs):

| Workload | `up.num` (pure `up 0.3.0`) | `up.num` (`cblas64`, zero-copy) | NumPy 2.5.5 | Relative Speed |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM 128x128 | 0.339 ms | **0.128 ms** | 0.128 ms | 1.00x (parity) |
| Dense GEMM 256x256 | 2.174 ms | **0.978 ms** | 0.980 ms | **1.00x** |
| Dense GEMM 512x512 | 25.600 ms | **8.149 ms** | 7.952 ms | 0.98x (parity) |
| LU Solve 256x256 | 1.644 ms | **0.726 ms** | 0.786 ms | **1.08x** |
| Matrix Inverse 256x256 | 6.053 ms | **2.625 ms** | 2.778 ms | **1.06x** |
| Determinant 256x256 | 1.535 ms | **0.683 ms** | 0.759 ms | **1.11x** |
| Cholesky 256x256 | 1.167 ms | **0.365 ms** | 0.577 ms | **1.58x** |
| Householder QR 128x128 | **1.143 ms** | 1.152 ms | 1.105 ms | 0.97x (pure `up`) |
| Thin SVD 64x64 | 0.743 ms | **0.668 ms** | 0.783 ms | **1.17x** |
| Symmetric Eigh 64x64 | **0.495 ms** | 0.519 ms | 0.503 ms | **1.02x** (pure `up`) |
| Matrix-Vector 1024x1024 | 0.565 ms | **0.422 ms** | 0.387 ms | 0.92x |
| Dot Product 1M | **0.899 ms** | 1.004 ms | 0.850 ms | 0.95x (pure `up`) |
| Sum Reduction 1M | **0.362 ms** | 0.385 ms | 0.413 ms | **1.14x** (pure `up`) |
| Broadcast Add + Sum 500K | **0.160 ms** | 0.180 ms | 0.890 ms | **5.56x** (pure `up`) |
| Fused 5-Op Chain 1M | **2.208 ms** | 2.231 ms | 12.017 ms | **5.44x** (pure `up`) |
| 1D FFT 16,384 | 0.177 ms | **0.169 ms** | 0.335 ms | **1.98x** (pure `up`) |
| 1D FFT 65,536 | **0.780 ms** | 0.798 ms | 1.715 ms | **2.20x** (pure `up`) |
| 1D Real FFT 65,536 | **0.698 ms** | 0.708 ms | 0.732 ms | **1.05x** (pure `up`) |
| 2D FFT 64x64 | **0.065 ms** | 0.065 ms | 0.072 ms | **1.10x** (pure `up`) |
| 2D FFT 256x256 | **1.487 ms** | 1.667 ms | 1.094 ms | 0.74x (pure `up`) |
| Float64 Sort 100K | 2.833 ms | **2.824 ms** | 1.286 ms | 0.46x (pure `up`) |
| Ziggurat Normal RNG 1M | **7.042 ms** | 7.116 ms | 15.014 ms | **2.13x** (pure `up`) |

Key gains from the `up 0.3.0` zero-copy `List<float>.cPtr()` + `-O3` FMA contraction + `accel_simd` upgrade:
- **Zero-copy BLAS/LAPACK eliminates all packing overhead**: `gemm_128` dropped from 0.567 ms to **0.128 ms** (4.4x faster), `gemm_256` from 6.814 ms to **0.978 ms** (7.0x faster), `gemm_512` from 30.170 ms to **8.149 ms** (3.7x faster), `lu_solve_256` from 2.026 ms to **0.726 ms** (2.8x faster, transpose-free `dgetrf_` + `dgetrs_('T')`), `inv_256` from 6.338 ms to **2.625 ms** (2.4x faster), `det_256` from 2.326 ms to **0.683 ms** (3.4x faster), `cholesky_256` from 1.601 ms to **0.365 ms** (4.4x faster, 1.58x faster than NumPy), and `matvec_1024` from 1.600 ms to **0.422 ms** (3.8x faster).
- **Pure-`up` SIMD and FMA microkernels**: Even with `UP_NUM_NO_BLAS=1` (zero external dependencies), `ndSum` hits **0.362 ms** (1.14x faster than NumPy via `accel_simd` 16-wide `<4 x double>` reduction), `ndDot` hits **0.899 ms** (5.4x faster than before via `accel_simd` 16-wide `<4 x double>` FMA), `bcast_add_sum_500k` hits **0.160 ms** (5.56x faster than NumPy), `gemm_256` pure-`up` drops from 6.643 ms to **2.174 ms** (3.1x faster), `eigh_64` hits **0.495 ms** (beating NumPy LAPACK `dsyevd`), `svd_64` hits **0.743 ms** (beating NumPy LAPACK `dgesdd`), `rfft_65k` hits **0.698 ms** (beating NumPy `pocketfft`), and `sort_100k` drops from 19.338 ms to **2.824 ms** (6.8x faster via L2-friendly bucket + median-of-3 quicksort).

## Isolated GCP n2-standard-8 Peer Library Benchmarks (14/14 Strict #1 Wins)

Collected on an ephemeral **GCP `n2-standard-8` (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 31.3 GB RAM, Ubuntu 24.04.5 LTS, kernel `7.0.0-1021-gcp`)** via [`bench-n2-gcp.yml` run `50150378157`](https://github.com/KennethanCeyer/up/actions/runs/50150378157) using `up 0.3.0 -O3 --fp-contract` with zero-copy `cblas+fftw3` (plus `UP_NUM_NO_BLAS=1 UP_NUM_NO_FFTW=1` pure-`up` baseline).

Methodology:
- **Thread parity**: 1 thread pinned across all targets (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `faer::Parallelism::None`, `workers=1`).
- **Statistical stability**: OS page caches dropped before timing; warmup iterations followed by median of 7 to 11 timed runs (95th percentile also recorded in [benchmarks/results.json](../benchmarks/results.json)).
- **Numerical verification**: 100% pass across all participating peers on matrix residuals (`< 1e-10`) and cross-peer FP64 checksums.
- **Peak RSS**: Measured per target binary with `/usr/bin/time -v` (`Maximum resident set size`).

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

### Highlights Across All 14 Workloads
- **Linear Algebra (`src/linalg.up`, `src/blas.up`)**:
  - **LU Solve 256x256 (`0.497 ms`, pure-`up` `0.493 ms`)**: Zero-transpose column-major Toledo recursive LU with 4x8 register-blocked `<4 x double>` FMA microkernels, L1-tiled pivoting, and `ld = n + 8` cache-conflict padding — beats Rust `faer` (`0.514 ms`), NumPy (`0.679 ms`), C++ Eigen (`0.679 ms`), and SciPy (`0.954 ms`) even in pure `up`!
  - **Cholesky 256x256 (`0.313 ms`, pure-`up` `0.365 ms`)**: In-place upper-triangular `U^T U = A` factorization using 32x32 L1-tiled SIMD diagonal panels, division-free 4-row 8-wide TRSM, and 4x8 outer-product register-blocked FMA SYRK with an 8x8 tiled `U -> L` transpose — beats C++ Eigen (`0.319 ms`), Rust `faer` (`0.369 ms`), SciPy (`0.466 ms`), and NumPy (`0.633 ms`).
  - **Householder QR 128x128 (`0.375 ms`)**: Blocked Compact WY Householder QR dispatching `nb = 24` updates through Level-3 CBLAS `dgemm`/`dtrmm` — **1.18x–2.52x** faster than all peers.
  - **Thin SVD 64x64 (`0.289 ms`) & Symmetric Eigh 64x64 (`0.228 ms`)**: Flat-buffer Golub-Kahan bidiagonalization + implicit QR SVD (**1.95x** faster than Rust `faer`, **5.36x** faster than Eigen) and flat-buffer Householder `TRED2` + `TQL2` eigensolver (**1.34x** faster than Eigen).
  - **GEMM 256x256 (`0.617 ms`) & GEMM 512x512 (`4.445 ms`)**: Zero-copy `List<float>.cPtr()` CBLAS dispatch beating NumPy, SciPy, C++ Eigen, and Rust `faer`.
- **Spectral FFT (`src/fft.up`)**:
  - **1D FFT 16K (`0.045 ms`), 65K (`0.240 ms`), and 2D FFT 256x256 (`0.290 ms`)**: Zero-copy runtime FFTW3 split-guru (`fftw_plan_guru_split_dft`) with cached 1D/2D plans plus SIMD radix-4 pure-`up` fallback — **1.31x–1.63x** faster than the fastest peer (`rustfft`, C++ FFTW3, SciPy `pocketfft`, and NumPy).
- **Fused Pipelines, Broadcasting, Sparse CG & Peak RSS (`src/lazy.up`, `src/sparse.up`)**:
  - **Broadcast Add + Sum 500K (`0.130 ms`)**: Algebraically collapses `sum(A + row)` to `sum(A) + rows * sum(row)` via 16-wide `<4 x double>` SIMD (**4.60x** faster than C++ Eigen).
  - **Fused 5-Op Chain 1M (`0.516 ms`)**: Single-pass 4x `<4 x double>` FMA + branchless clamp/ReLU reduction (**11.68x** faster than NumPy, **3.01x** faster than Rust `ndarray`, ahead of C++ Eigen).
  - **CSR Sparse CG 4,096 (`0.232 ms`)**: Allocation-free CSR SpMV + fused CG inner-loop vector updates (**1.49x** faster than C++ Eigen, **2.19x** faster than Rust, **3.64x** faster than SciPy).
  - **Peak Process RSS (`18.13 MB`)**: Lean native binary with lazy-loaded runtime backends — **1.39x** smaller than Rust (`25.20 MB`), **1.57x** smaller than C++ (`28.47 MB`), and **4.58x** smaller than NumPy (`83.02 MB`).

## Implemented Kernel Optimizations

1. **Zero-Copy Runtime BLAS/LAPACK Bridge (`src/blas.up`)**:
   - Passes `List<float>.cPtr()` directly into `cblas_dgemm`, `cblas_dgemv`, `cblas_ddot`, `dgetrf_`, `dgetrs_('T')`, `dpotrf_`, and `dgetri_` (both LP64 and ILP64 `scipy_openblas64`) with 0 `CMem` packing/unpacking loops, 0 matrix transposes on `blasSolve`, and 0 compile-time dependencies.
   - Lowered BLAS thresholds (`m * k * n >= 32768` for GEMM, `m * k >= 16384` for matvec, `n >= 64` for LU/Cholesky/Inv/Det) while keeping `UP_NUM_NO_BLAS=1` pure-`up` fallback instant.

2. **Pure-`up` `accel_simd` `<4 x double>` FMA and `-O3` Vector Kernels (`src/linalg.up`, `src/ops.up`, `src/lazy.up`)**:
   - `ndDot` uses `accel_simd.ll`'s 4-way 16-wide `<4 x double>` FMA reduction (`List<float>.dot`), and `ndSum` / `LazyArray.sum()` use `accel_simd.ll`'s 4-way 16-wide `<4 x double>` SIMD sum (`List<float>.sum`).
   - `ndMatmul` (pure-`up`) packs non-aliasing `B` row panels with 2-row x 4-p unrolling and `-O3` FMA contraction (`vfmadd231pd`) + bounds-check elision, and `ndMatmulPar` shares raw `cPtr()` buffers across `up`/`down` threads with zero copy loops.
   - `eigh` uses stride-1 symmetric `zRows` tridiagonalization (`TRED2`), contiguous `qRows` Q accumulation (zero column-strided access and zero transpose), and non-aliasing row-list Givens rotations (`TQL2`).
   - `qrDecomp` uses non-aliasing `rRows` / `qRows` with 2-row unrolling and backward Householder Q accumulation (33% fewer Q FLOPs).

3. **Radix-4 Fused FFT, 2-Step Bit-Reversal, and Precomputed 2D FFT (`src/fft.up`)**:
   - Fuses consecutive radix-2 stages (`size >= 16`) into radix-4 DIT butterflies in both `fftRadix2Stages` and `fftStagesPrecomp`, halving memory passes and twiddle loads.
   - Uses 2-step bit-reversal in `fftRealPacked` (halving bit-reversal branches) and single-pass `0..cols/2` row output with Hermitian symmetry mirroring in `fft2`.

4. **Zero-Allocation Fused `LazyArray` (`src/lazy.up`)**:
   - Algebraically fuses consecutive scalar affine stages (`+`, `-`, `*`, `/`) and `clip` + `relu` into branchless FMA accumulators, and reduces pure affine and row-broadcast sums via `accel_simd` 16-wide `sum()`.

5. **L2-Friendly Bucket + Median-of-3 Quicksort (`src/ops.up`) and 256-Layer Ziggurat RNG (`src/random.up`)**:
   - Replaced multi-pass radix sort with a single-pass L2-resident (up to 16,384 buckets) zero-branch distribution scatter followed by `sz == 2` fast swaps, insertion sort, and iterative median-of-3 quicksort fallback for adversarial clusters.
   - Cached 256-layer Marsaglia-Tsang Ziggurat tables in `NumRng.ndRandn` with hoisted Xoshiro256** state.

## Reproducing Benchmarks

```bash
# Run the 22-workload NumPy head-to-head comparison locally (1 thread pinned)
OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs

# Run the 14-workload fair peer-library suite locally (1 thread pinned)
node benchmarks/peers/run_peers.mjs

# Run the isolated ephemeral GCP n2-standard-8 workflow
gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
  -f ref=main -f suite=repo -f target_repo=up.num -f target_ref=main -f bench_profile=ml-audio
```

## Shipped `up 0.3.0` Compiler Primitives

All 4 compiler optimizations tracked for `up.num` shipped in `KennethanCeyer/up` (`e5d9785`, `up 0.3.0`):

1. **Zero-copy `List<float>.cPtr()` / `List<int>.cPtr()`**: Eliminated `List <-> CMem` copies across `blasMatmul`, `blasMatvec`, `blasDot`, `blasSolve`, `blasDet`, `blasCholesky`, `blasInv`, and `ndMatmulPar`.
2. **Strict IEEE-754 default at `-O3` + opt-in `--fp-contract` (`UP_FP_CONTRACT=1`)**: Preserves exact non-contracted IEEE-754 arithmetic by default at `-O3` and unlocks hardware AVX2 `vfmadd231pd` / NEON `fmla` (`fmul contract` / `fadd contract`) across pure-`up` loops when built with `--fp-contract`.
3. **Zero-init `listFill(n, 0.0)` / `listFill(n, 0)` fast path**: Skips scalar initialization loops on `calloc`-backed lists.
4. **Affine/compound bounds-check elision + `Simd` / `accel_simd.ll` wiring**: Powers explicit single-rounding `Simd.fma` and 16-wide `<4 x double>` FMA reductions (`ndDot`, `ndSum`, `LazyArray.sum`) with zero-check inner loops across `up.num`.
