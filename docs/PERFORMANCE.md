# up.num Performance and Peer Library Benchmark Analysis

This document reports isolated GCP `n2-standard-8` peer-library benchmarks comparing `up.num` (`-O3`) against NumPy 2.5.5, SciPy 1.18.1, C++20 Eigen 3.4.0 + OpenBLAS + FFTW3, and Rust `faer 0.19` + `ndarray 0.16` + `rustfft 6.2`, summarizes the kernel optimizations behind those timings, and tracks the `up` compiler improvements needed to eliminate copy overhead on dense BLAS routines.

## Isolated GCP n2-standard-8 Peer Library Benchmarks

Collected on an ephemeral **GCP `n2-standard-8` (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 31.3 GB RAM, Ubuntu 24.04.5 LTS, kernel `7.0.0-1021-gcp`)** via [`bench-n2-gcp.yml` run `49958463264`](https://github.com/KennethanCeyer/up/actions/runs/49958463264).

Methodology:
- **Thread parity**: 1 thread pinned across all targets (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `faer::Parallelism::None`, `workers=1`).
- **Statistical stability**: OS page caches dropped before timing; warmup iterations followed by median of 7 to 11 timed runs (95th percentile also recorded in [benchmarks/results.json](../benchmarks/results.json)).
- **Numerical verification**: 100% pass across all participating peers on matrix residuals (`< 1e-10`) and cross-peer FP64 checksums.
- **Peak RSS**: Measured per target binary with `/usr/bin/time -v` (`Maximum resident set size`).

| Workload | `up.num` (`-O3`) | `up.num` (pure) | NumPy 2.5.5 | SciPy 1.18.1 | C++ Eigen/BLAS/FFTW | Rust faer/ndarray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 256x256 | **1.777 ms** | 1.812 ms | 0.640 ms | 0.626 ms | 0.643 ms | 0.895 ms |
| Dense GEMM 512x512 | **7.455 ms** | 20.593 ms | 4.757 ms | 4.625 ms | 4.561 ms | 6.334 ms |
| LU Solve 256x256 | **1.080 ms** | 1.299 ms | 0.710 ms | 1.015 ms | 0.674 ms | 0.503 ms |
| Cholesky 256x256 | **0.686 ms** | 0.953 ms | 0.643 ms | 0.461 ms | 0.325 ms | 0.334 ms |
| Householder QR 128x128 | **0.940 ms** | 1.032 ms | 0.934 ms | 0.739 ms | 0.452 ms | 0.441 ms |
| Thin SVD 64x64 | **0.691 ms** | 0.694 ms | 0.626 ms | 0.626 ms | 1.562 ms | 0.576 ms |
| Symmetric Eigh 64x64 | **0.533 ms** | 0.507 ms | 0.393 ms | 0.555 ms | 0.309 ms | 0.334 ms |
| 1D FFT 16,384 | **0.194 ms** | 0.169 ms | 0.205 ms | 0.101 ms | 0.069 ms | 0.053 ms |
| 1D FFT 65,536 | **0.753 ms** | 0.749 ms | 1.400 ms | 0.577 ms | 0.381 ms | 0.375 ms |
| 2D FFT 256x256 | **1.010 ms** | 0.986 ms | 0.863 ms | 0.351 ms | 0.908 ms | 0.849 ms |
| Broadcast Add + Sum 500K | **0.603 ms** | 0.604 ms | 0.685 ms | - | 0.596 ms | 0.596 ms |
| Fused 5 Op Chain 1M | **1.780 ms** | 1.714 ms | 7.133 ms | - | 0.561 ms | 1.555 ms |
| CSR Sparse CG 4,096 | **0.445 ms** | 0.415 ms | - | 0.870 ms | 0.348 ms | 0.502 ms |
| Peak Process RSS | **47.62 MB** | 43.68 MB | 82.95 MB | 82.50 MB | 28.56 MB | 25.30 MB |

Key takeaways from the fair peer comparison:
- **Fused elementwise pipelines**: `up.num` runs the 1M element 5 op chain in **1.780 ms** (**4.01x faster than NumPy** at 7.133 ms and close to Rust `ndarray` at 1.555 ms) because `.lazy()` fuses all stages into a single zero-allocation pass.
- **Broadcast reduction and sparse CG**: `up.num` matches C++ Eigen and Rust `ndarray` within 1.2% on 500K broadcast add + sum (**0.603 ms** vs 0.596 ms, **1.14x faster than NumPy**), and solves the 4,096 unknown Poisson system with CSR CG in **0.445 ms** (**1.96x faster than SciPy** and **1.13x faster than Rust**).
- **1D FFT and SVD**: `up.num` outperforms NumPy on both 16K (**0.194 ms** vs 0.205 ms) and 65K (**0.753 ms** vs 1.400 ms, **1.86x faster**) 1D FFT, and runs 64x64 thin SVD **2.26x faster than Eigen JacobiSVD** (**0.691 ms** vs 1.562 ms).
- **Memory footprint**: `up.num` peaks at **47.62 MB** (43.68 MB pure-`up`), **1.74x lower than NumPy** (82.95 MB) and **1.73x lower than SciPy** (82.50 MB).
- **Remaining BLAS / FFTW gap**: Dense GEMM (`7.455 ms` vs OpenBLAS `4.561 ms` at 512x512) and dense LAPACK solves still pay a `List<float>` to `CMem` packing copy because `up 0.2.0` does not yet expose `List<float>.cPtr()`. Removing that copy closes the dense BLAS gap directly.

## Implemented Kernel Optimizations

1. **Zero-Allocation Fused `LazyArray` (`src/lazy.up`)**:
   - Eliminated redundant `.toContiguous()` / `.flatten()` clones inside `LazyArray.init`, `add`, `sub`, `mul`, and `div` (switched to zero-copy `asContiguous()`).
   - Added algebraic fusion of consecutive scalar affine stages (`+`, `-`, `*`, `/`) and `clip` + `relu` merging into single branchless 4 way unrolled accumulators (`0.5 * (abs(v - lo) - abs(v - hi)) + mid`) plus O(N) row-broadcast sum fusion.

2. **Exact 256 Layer Marsaglia-Tsang Ziggurat RNG (`src/random.up`)**:
   - Replaced per-sample Box-Muller (`log`/`sqrt`/`cos`/`sin`) inside `NumRng.ndRandn` with cached 256 layer Ziggurat tables and a zero-call hoisted Pass 1 (98.5% acceptance) + exact wedge/tail Pass 2 fallback.
   - Hoisted Xoshiro256** state in `ndUniform` to eliminate per-element method dispatch.

3. **Real-Packed N/2 FFT, RFFT, and Precomputed 2D FFT (`src/fft.up`)**:
   - Added `fftRealPacked` fusing even/odd real packing directly with single-pass bit-reversal into an N/2 point complex transform (halving butterfly FLOPs and working memory for both `fft` and `rfft`), plus fused stages 1+2 and specialized constant-twiddle stage 3 (size 8).
   - Overhauled `fft2` with precomputed twiddle/bit-reversal tables, N/2 real-packed row transforms, and Hermitian conjugate column mirroring (computing only `cols/2 + 1` columns).

4. **Algorithmic Linear Algebra Overhaul (`src/linalg.up`)**:
   - `eigh`: Replaced cyclic Jacobi (`O(10 n^3)`) with Householder tridiagonalization (`TRED2`) + implicit Wilkinson-shift QL (`TQL2`) with row-contiguous Givens rotations on transposed `Q^T`.
   - `svd`: Inherits Householder `eigh` speedup on symmetric Gram eigendecomposition.
   - `qrDecomp`: Switched from column-strided Householder updates to stride 1 row-major reflector accumulation on `R` and `Q^T`.
   - `linalgInv`: Replaced column-strided per-RHS substitution with simultaneous row-major forward/backward substitution across all `n` columns.
   - `cholesky`: Switched to right-looking row-contiguous upper-triangular Cholesky with 2 row unrolling.
   - `ndMatvec` and `ndDot`: Removed full-array `.toContiguous()` / `.flatten()` copies in favor of zero-copy `asContiguous()` with 4 row by 4 column unrolling (`ndMatvec`) and 8 way unrolling (`ndDot`).

5. **2 Pass 11 Bit MSB IEEE 754 Radix Sort and 8 Way Reductions (`src/ops.up`)**:
   - Replaced indirect `ndArgsort`-based `ndSort` with 2 pass 11 bit MSB radix sort on sign-flipped IEEE 754 float64 bits + insertion sort.
   - Upgraded `ndSum` to 8 way unrolled accumulators.

6. **Zero-Dependency Runtime BLAS/LAPACK Bridge (`src/blas.up`)**:
   - Lazily probes Apple `Accelerate`, `libopenblas`, `libmkl_rt`, `libblis`, or `UP_NUM_BLAS_LIB` via `up`'s `c.hasSym` / `@c.extern` with 0 compile-time dependencies, 0 leaked bytes, and instant pure-`up` fallback (`UP_NUM_NO_BLAS=1` forces pure-`up`).

## Reproducing Benchmarks

```bash
# Run the full 14 workload fair peer-library suite locally (1 thread pinned)
node benchmarks/peers/run_peers.mjs

# Run the isolated ephemeral GCP n2-standard-8 workflow
gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
  -f ref=main -f suite=repo -f target_repo=up.num -f target_ref=main -f bench_profile=ml-audio

# Run the 22 workload NumPy-only kernel comparison locally
OPENBLAS_NUM_THREADS=1 node benchmarks/bench_vs_numpy.mjs
```

## Compiler Primitives Tracked in `repos/up`

LLVM IR inspection of `up 0.2.0` (`up emit-llvm`) isolated 4 compiler-level bottlenecks that account for the remaining gap on dense BLAS3 (`gemm_256/512`), `lu_solve_256`, `dot_1m`, `matvec_1024`, and `sort_100k`:

1. **Zero-copy `List<float>.cPtr()` / `List<int>.cPtr()`**: `Bytes.cPtr()` already exists in `up`, but `List<float>` lacks `.cPtr()`, forcing `blasMatmul` / `blasSolve` / `blasInv` / `blasCholesky` to copy `List <-> CMem`. Raw `cblas_dgemm` calls from `up` already beat NumPy on 128x128 (0.214 ms vs 0.221 ms), 256x256 (1.673 ms vs 2.585 ms), and 512x512 (12.04 ms vs 13.73 ms) once the copy is removed.
2. **FMA contraction (`fmul contract` / `fadd contract`) at `-O3`**: `up 0.2.0` emits strict `fmul`/`fadd` without `contract`, preventing LLVM 18 from emitting `vfmadd231pd` (halving theoretical FP64 peak on AVX2 CPUs).
3. **`listFill(n, 0.0)` / `listFill(n, 0)` zero-init fast path**: `up_list_new` already allocates via `calloc`, yet `listFill` runs a scalar loop calling `up_list_elem_ptr_8` on every element (~2.5 ms per 1M floats).
4. **Bounds-check elision on 2 argument `range(start, stop)` and `arr[j] += expr` + wiring `accel_simd.ll`**: `Simd` `<4 x double>` FMA and 16 wide `up_vec_dot_f64` / `up_vec_sum_f64` already exist in `repos/up/runtime/accel_simd.ll` and will accelerate pure-`up` kernels to hardware peak once exposed in `parser.up` / `codegen.up`.
