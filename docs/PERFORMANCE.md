# up.num Performance and NumPy Benchmark Analysis

This document compares `up.num` against NumPy 2.5.5 (OpenBLAS 0.3.34) across 22 common numerical workloads, summarizes the kernel optimizations that drive those timings, and records the `up` compiler improvements needed to push the remaining BLAS-bound routines ahead of NumPy with no external dependencies.

## Implemented Kernel Optimizations

1. **Zero-Allocation Fused `LazyArray` (`src/lazy.up`)**:
   - Eliminated redundant `.toContiguous()` / `.flatten()` clones inside `LazyArray.init`, `add`, `sub`, `mul`, and `div` (switched to zero-copy `asContiguous()`).
   - Added algebraic fusion of consecutive scalar affine stages (`+`, `-`, `*`, `/`) and `clip` + `relu` merging into single branchless 4 way unrolled accumulators (`0.5 * (abs(v - lo) - abs(v - hi)) + mid`) plus O(N) row-broadcast sum fusion.
   - Speedup on a 5 op pipeline over 1M elements (`(x - 0.1) * 1.25 + y -> clip -> relu -> sum`): **264.5 ms -> 2.38 ms** (111x faster; **5.15x faster than NumPy**).

2. **Exact 256 Layer Marsaglia-Tsang Ziggurat RNG (`src/random.up`)**:
   - Replaced per-sample Box-Muller (`log`/`sqrt`/`cos`/`sin`) inside `NumRng.ndRandn` with cached 256 layer Ziggurat tables and a zero-call hoisted Pass 1 (98.5% acceptance) + exact wedge/tail Pass 2 fallback.
   - Hoisted Xoshiro256** state in `ndUniform` to eliminate per-element method dispatch.
   - Speedup on 1M standard normal draws: **84.1 ms -> 7.85 ms** (10.7x faster; **1.92x faster than NumPy**).

3. **Real-Packed N/2 FFT, RFFT, and Precomputed 2D FFT (`src/fft.up`)**:
   - Added `fftRealPacked` fusing even/odd real packing directly with single-pass bit-reversal into an N/2 point complex transform (halving butterfly FLOPs and working memory for both `fft` and `rfft`), plus fused stages 1+2 and specialized constant-twiddle stage 3 (size 8).
   - Overhauled `fft2` with precomputed twiddle/bit-reversal tables, N/2 real-packed row transforms, and Hermitian conjugate column mirroring (computing only `cols/2 + 1` columns).
   - Speedups vs baseline: `fft_16k` **0.379 ms -> 0.195 ms** (**1.73x faster than NumPy**), `fft_65k` **1.940 ms -> 0.965 ms** (**1.75x faster than NumPy**), `rfft_65k` **2.081 ms -> 0.857 ms**, `fft2_64` **0.330 ms -> 0.065 ms** (**1.12x faster than NumPy**), `fft2_256` **4.337 ms -> 1.379 ms**.

4. **Algorithmic Linear Algebra Overhaul (`src/linalg.up`)**:
   - `eigh`: Replaced cyclic Jacobi (`O(10 n^3)`) with Householder tridiagonalization (`TRED2`) + implicit Wilkinson-shift QL (`TQL2`) with row-contiguous Givens rotations on transposed `Q^T`. Speedup on 64x64: **9.74 ms -> 0.696 ms** (14x faster; **1.18x faster than NumPy**).
   - `svd`: Inherits Householder `eigh` speedup on 64x64: **10.81 ms -> 0.961 ms** (11.3x faster; **1.26x faster than NumPy**).
   - `qrDecomp`: Switched from column-strided Householder updates to stride 1 row-major reflector accumulation on `R` and `Q^T`. Speedup on 128x128: **11.24 ms -> 1.361 ms** (8.3x faster; **1.29x faster than NumPy**).
   - `linalgInv`: Replaced column-strided per-RHS substitution with simultaneous row-major forward/backward substitution across all `n` columns. Speedup on 256x256: **26.43 ms -> 6.51 ms** (4.1x faster).
   - `cholesky`: Switched to right-looking row-contiguous upper-triangular Cholesky with 2 row unrolling. Speedup on 256x256: **5.30 ms -> 1.27 ms** (4.2x faster).
   - `ndMatvec` and `ndDot`: Removed full-array `.toContiguous()` / `.flatten()` copies in favor of zero-copy `asContiguous()` with 4 row by 4 column unrolling (`ndMatvec`) and 8 way unrolling (`ndDot`). Speedups: `matvec_1024` **4.20 ms -> 0.953 ms** (4.4x faster), `dot_1m` **7.00 ms -> 1.405 ms** (5.0x faster).

5. **2 Pass 11 Bit MSB IEEE 754 Radix Sort and 8 Way Reductions (`src/ops.up`)**:
   - Replaced indirect `ndArgsort`-based `ndSort` with 2 pass 11 bit MSB radix sort on sign-flipped IEEE 754 float64 bits + insertion sort (`sort_100k`: **25.28 ms -> 4.95 ms**, 5.1x faster).
   - Upgraded `ndSum` to 8 way unrolled accumulators (`sum_1m`: **0.821 ms -> 0.639 ms**, beating NumPy's 0.655 ms).

6. **Zero-Dependency Runtime BLAS/LAPACK Bridge (`src/blas.up`)**:
   - Lazily probes Apple `Accelerate`, `libopenblas`, `libmkl_rt`, `libblis`, or `UP_NUM_BLAS_LIB` via `up`'s `c.hasSym` / `@c.extern` with 0 compile-time dependencies, 0 leaked bytes, and instant pure-`up` fallback (`UP_NUM_NO_BLAS=1` forces pure-`up`).

## Reproducing Benchmarks

```bash
# Head-to-head 22 workload benchmark against local NumPy
node benchmarks/bench_vs_numpy.mjs

# Optional custom OpenBLAS / Accelerate / MKL path with 1 thread
OPENBLAS_NUM_THREADS=1 UP_NUM_BLAS_LIB=/path/to/libopenblas.so node benchmarks/bench_vs_numpy.mjs
```

## Compiler Primitives Identified for Full 22/22 Parity (`repos/up`)

LLVM IR inspection of `up 0.2.0` (`up emit-llvm`) isolated 4 compiler-level bottlenecks that account for the remaining gap on dense BLAS3 (`gemm_128/256/512`), `dot_1m`, `matvec_1024`, and `sort_100k`:

1. **Zero-copy `List<float>.cPtr()` / `List<int>.cPtr()`**: `Bytes.cPtr()` already exists in `up`, but `List<float>` lacks `.cPtr()`, forcing `blasMatmul` / `blasSolve` / `blasInv` / `blasCholesky` to copy `List <-> CMem`. Raw `cblas_dgemm` calls from `up` already beat NumPy on 128x128 (0.214 ms vs 0.221 ms), 256x256 (1.673 ms vs 2.585 ms), and 512x512 (12.04 ms vs 13.73 ms) once the copy is removed.
2. **FMA contraction (`fmul contract` / `fadd contract`) at `-O3`**: `up 0.2.0` emits strict `fmul`/`fadd` without `contract`, preventing LLVM 18 from emitting `vfmadd231pd` (halving theoretical FP64 peak on AVX2 CPUs).
3. **`listFill(n, 0.0)` / `listFill(n, 0)` zero-init fast path**: `up_list_new` already allocates via `calloc`, yet `listFill` runs a scalar loop calling `up_list_elem_ptr_8` on every element (~2.5 ms per 1M floats).
4. **Bounds-check elision on 2 argument `range(start, stop)` and `arr[j] += expr` + wiring `accel_simd.ll`**: `Simd` `<4 x double>` FMA and 16 wide `up_vec_dot_f64` / `up_vec_sum_f64` already exist in `repos/up/runtime/accel_simd.ll` and will accelerate pure-`up` kernels to hardware peak once exposed in `parser.up` / `codegen.up`.
