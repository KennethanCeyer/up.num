# up.num User Guide

This guide shows how to install `up.num` and use it for day-to-day numerical computing, including array math, tensor contractions, linear algebra, FFT spectral analysis, splines, adaptive ODE solvers, nonlinear optimization, statistical hypothesis testing, sparse systems, and NumPy file exchange.

## Installation

Add `up.num` via [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.num
```

Or declare it in `upkg.toml` and run `up pkg install`:

```toml
[dependencies]
"up.num" = "0.1.0"
```

Always compile numerical workloads with `-O3` (`up run -O3` or `up build -O3`) so LLVM 18 auto-vectorizes contiguous float64 loops and inlines stride indexing.

## NumPy / SciPy / PyTorch User Guide Cross-Comparison Matrix

Every topic from the official NumPy, SciPy, and PyTorch Tensor User Guides maps directly to `up.num` APIs and a dedicated LaTeX step-by-step guide:

| User Guide Domain | NumPy / SciPy | PyTorch Tensor | `up.num` APIs | Step-by-Step Guide |
| --- | --- | --- | --- | --- |
| Strided Layout, Views vs Copies | `ndarray.strides`, slicing, `ascontiguousarray` | `Tensor.stride()`, `.view()`, `.contiguous()` | `NdArray`, `.sliceAxis0`, `.sliceAxis`, `.sliceND`, `.reshape`, `.toContiguous`, `.asContiguous` | [01. Layout & Broadcasting](./guides/01_ndarray_layout_broadcasting.md) |
| Broadcasting & Advanced Masking | `np.broadcast_arrays`, `np.where`, `np.argwhere` | `torch.broadcast_tensors`, `torch.where`, `masked_select` | `.broadcastWith`, `.gtScalar`, `.selectWhere`, `.maskSelect`, `.argwhere`, `.filter { ... }` | [01. Layout & Broadcasting](./guides/01_ndarray_layout_broadcasting.md) |
| Einsum & Tensor Contractions | `np.einsum`, `np.tensordot`, `np.kron`, `np.outer` | `torch.einsum`, `torch.tensordot`, `torch.bmm`, `torch.kron` | `.einsum`, `.einsumSelf`, `.tensordot`, `.bmm`, `.kron`, `.outer`, `.inner`, `[a, b, c].multiDot()` | [02. Einsum & Tensors](./guides/02_einsum_tensor_contractions.md) |
| Linear Algebra & Conditioning | `np.linalg.{solve,lu,qr,cholesky,svd,eigh,lstsq,cond}`, `scipy.linalg.{solve_triangular,cho_solve}` | `torch.linalg.{solve,lu,qr,cholesky,svd,eigh,lstsq,cond}` | `.solve`, `.matvec`, `.lu`, `.qr`, `.cholesky`, `.choleskySolve`, `.solveTriangular`, `.svd`, `.eigh`, `.schur`, `.expm`, `.lstsq`, `.cond` | [03. Linear Algebra](./guides/03_linear_algebra_decompositions.md) |
| FFT & Spectral Analysis | `np.fft.{fft,rfft,fft2,fftn}`, `scipy.signal.welch` | `torch.fft.{fft,rfft,fft2,fftn}` | `.fft`, `.rfft`, `.rfftPower`, `.fft2`, `.rfft2`, `.fftn`, `.dct`, `.idct`, `.welchPsd`, `.parallel(w).fftRows()` | [04. FFT & Spectral](./guides/04_fft_spectral_analysis.md) |
| Differentiation, Quadrature, Splines, ODE | `np.gradient`, `scipy.integrate.{quad,solve_ivp(RK45)}`, `scipy.interpolate.CubicSpline` | `torch.autograd.functional.jacobian` | `.gradient`, `.trapz`, `.cubicSpline`, `poly(...).deriv()`, `scalarFn(...).quad()`, `ode(...).span(...).solveRk45()` / `.solveBdf()` | [05. Calculus, Splines & ODE](./guides/05_calculus_interpolation_ode.md) |
| Optimization & Root Finding | `scipy.optimize.{brentq,newton,minimize_scalar,minimize(BFGS/CG/Nelder-Mead)}` | `torch.optim` / L-BFGS | `scalarFn(...).bracket(...).brentq()` / `.minimizeBrent()`, `optimize(...).tol(...).bfgs()` / `.lbfgs()` / `.cg()`, `leastSquares(...).solveLm()` | [06. Optimization & Roots](./guides/06_optimization_root_finding.md) |
| Distributions, Stats Tests & RNG | `np.random.default_rng` (PCG64), `scipy.stats.{norm,t,chi2,ttest_ind,chisquare,spearmanr}` | `torch.distributions`, `torch.Generator` | `defaultRng`, `pcgRng`, `normPdf/Cdf/Ppf`, `.zscore`, `.ttest1Samp`, `.ttestInd`, `.chi2GoodnessOfFit`, `.pearsonr`, `.spearmanr`, `.kendalltau`, `[g1, g2].fOneWay()` | [07. Stats & RNG](./guides/07_probability_stats_rng.md) |
| Sparse Matrices (COO/CSR/PCG) | `scipy.sparse.{coo_matrix,csr_matrix}`, `scipy.sparse.linalg.cg` | `torch.sparse_coo_tensor`, `torch.sparse_csr_tensor` | `CooMatrix.withEntry`, `.toCsr()`, `.toCsc()`, `.toCoo()`, `.matmul()`, `.solveCg()`, `.solvePcg()`, `.solvePcgIc0()`, `.solveBicgstab()`, `.solveGmres()` | [08. Sparse & Performance](./guides/08_sparse_and_performance.md) |
| Fusion, SIMD & Hardware Devices | NumExpr / Numba / BLAS threads | `torch.compile`, `.to("mps" / "cuda")` | `.lazy()` fusion, `.parallel(w)`, `@device("mps" / "gpu" / "tpu" / "npu")`, `.onDevice(...)`, BLIS 4x8 SIMD GEMM, runtime BLAS | [08. Sparse & Performance](./guides/08_sparse_and_performance.md) |

## Learning Roadmap

Follow this 4 stage progression from fundamentals to high-throughput scientific computing:

1. **Stage 1: Array Fundamentals and Tensor Algebra**
   - [Guide 1: NdArray Memory Layout, Strides, Broadcasting, and Advanced Indexing](./guides/01_ndarray_layout_broadcasting.md)
   - [Guide 2: Einstein Summation (`einsum`) and Tensor Contractions](./guides/02_einsum_tensor_contractions.md)
2. **Stage 2: Dense Factorizations and Spectral Methods**
   - [Guide 3: Linear Algebra Decompositions and Conditioning](./guides/03_linear_algebra_decompositions.md)
   - [Guide 4: FFT, Windowing, and Spectral Analysis](./guides/04_fft_spectral_analysis.md)
3. **Stage 3: Scientific Modeling, Optimization, and Inference**
   - [Guide 5: Numerical Differentiation, Quadrature, Splines, and ODE Solvers](./guides/05_calculus_interpolation_ode.md)
   - [Guide 6: Root Finding and Nonlinear Optimization (Newton, Brent, BFGS, CG)](./guides/06_optimization_root_finding.md)
   - [Guide 7: Probability Distributions, Statistical Tests, and Reproducible RNG](./guides/07_probability_stats_rng.md)
4. **Stage 4: Large-Scale Sparse Systems and Hardware Performance**
   - [Guide 8: Sparse Matrices (COO/CSR/PCG) and Cache, Lazy, and Parallel Performance](./guides/08_sparse_and_performance.md)

## Architecture Overview

![up.num architecture pipeline](./assets/pipeline_overview_dark.svg#gh-dark-mode-only)
![up.num architecture pipeline](./assets/pipeline_overview_light.svg#gh-light-mode-only)

| Module | Core Types & Functions | Primary Responsibility |
| --- | --- | --- |
| `ndarray.up` | `NdArray`, `ndZeros`, `ndEye`, `ndLinspace`, `reshape`, `T` | Row-major IEEE 754 `float64` buffer with explicit `shape`, `strides`, and `offset` |
| `ops.up` | `ndAdd`, `ndMeanAxis`, `softmax`, `ndCov`, `ndHistogram` | Trailing-dimension broadcasting, ufuncs, axis reductions, sorting, and descriptive statistics |
| `lazy.up` | `LazyArray`, `.lazy()`, `.parallel(w)` | Zero-allocation expression graph with affine fusion and `upflow` parallel execution |
| `stream.up` | `watchValue`, `.stream()`, `.ema()`, `.threshold()` | Reactive numeric streams for rolling statistics and real-time telemetry |
| `blas.up` | `blasBackend`, `blasMatmul`, `blasSolve`, `blasCholesky` | Optional zero-dependency runtime CBLAS/LAPACK acceleration with automatic pure-`up` fallback |
| `device.up` | `@device("...")`, `deviceRun`, `deviceInfo`, `DeviceArray`, `.onDevice(...)` | Hardware device probing (Apple MPS/Accelerate, CUDA, ROCm, TPU, NPU, SIMD) with error-free fallback |
| `linalg.up` | `ndMatmul`, `ndBmm`, `ndEinsum`, `linalgSolve`, `choleskySolve`, `qrDecomp`, `svd`, `eigh` | 32x32 cache-blocked GEMM, LU/QR/Cholesky/SVD/eigen decompositions, and tensor contractions |
| `fft.up` | `ComplexVec`, `fft`, `ifft`, `rfft`, `fft2`, `welchPsd`, `windowHann` | Iterative radix-2 Cooley-Tukey FFT, $N/2$ real-packed RFFT, Welch PSD, and 2D/N-D transforms |
| `calculus.up` | `quadAdaptive`, `odeRk4`, `odeRk4System`, `odeRk45`, `rootBrentq`, `minimizeBrent`, `minimizeBfgs`, `minimizeCg`, `cubicSplineFit` | Quadrature, Jacobian, splines, coupled & adaptive ODE solvers, root finding, and nonlinear optimization |
| `sparse.up` | `CooMatrix`, `CsrMatrix`, `cooFromTriplets`, `csrCgSolve`, `csrPcgSolve` | COO triplet assembly, CSR storage, exact transpose, CG, and Jacobi-Preconditioned CG |
| `random.up` | `NumRng`, `defaultRng`, `Pcg64Rng`, `pcgRng`, `ndRandn`, `normalParallel` | Deterministic Xoshiro256** (256 layer Ziggurat) and multi-stream PCG64 generators |
| `stats.up` | `lgamma`, `gammainc`, `betainc`, `normPdf/Cdf/Ppf`, `tCdf`, `chi2Cdf`, `ttestInd`, `chi2GoodnessOfFit`, `spearmanr` | Special math, analytical probability distributions, moments, and statistical hypothesis tests |
| `io.up` | `npySave`, `npyLoad`, `npzSave`, `npzLoad`, `csvSave`, `csvLoad` | Binary NumPy `.npy` (v1.0/v2.0, `<f8`/`<f4`), `.npz` ZIP archives, and CSV/TSV exchange |

## Quick Walkthrough with Core Equations

### Strided Memory Layout and Zero-Allocation `.lazy()` Fusion

For an $N$-dimensional `NdArray` with offset $o$ and strides $(s_0, \dots, s_{N-1})$, flat element access follows $\operatorname{addr}(i_0, \dots, i_{N-1}) = o + \sum_{k=0}^{N-1} i_k s_k$. Chaining `.lazy()` folds consecutive affine operations and evaluates in one pass without intermediate heap buffers:

```up
import { ndLinspace, toNdArray } from up.num

func main() {
    m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].toNdArray()
    bias = [10.0, 20.0, 30.0].toNdArray()
    shifted = m.add(bias)
    signal = ndLinspace(-2.0, 2.0, 128)
    fused = signal.lazy().mulScalar(2.0).addScalar(0.5).clip(-1.0, 3.0).relu().sum()
    print("shifted:", shifted.toStr())
    print("fused:", formatFloat(fused, 4))
}
```

### Linear Algebra, Adaptive ODEs, BFGS, and Sparse PCG

Solve $Ax = b$ via Cholesky ($A = L L^T$), integrate $x'' + x = 0$ via Dormand-Prince RK4(5), minimize a smooth objective with BFGS, and run a Welch $t$-test:

```up
import math
import { NUM_PI, ode, optimize, toNdArray } from up.num

func main() {
    a = [[9.0, 3.0, 1.0], [3.0, 8.0, 2.0], [1.0, 2.0, 7.0]].toNdArray()
    x = a.cholesky().choleskySolve([13.0, 13.0, 10.0].toNdArray())
    sol = ode((t: float, y: List<float>) -> List<float> => [y[1], -y[0]], [1.0, 0.0])
        .span(0.0, NUM_PI)
        .tol(rtol = 1e-7, atol = 1e-10)
        .solveRk45()
    opt = optimize((p: List<float>) -> float => (p[0] - 2.0) * (p[0] - 2.0) + 4.0 * (p[1] + 1.0) * (p[1] + 1.0), [0.0, 0.0])
        .bfgs()
    tt = [11.5, 11.8, 11.2, 11.9].toNdArray().ttestInd([10.1, 9.8, 10.4, 10.0].toNdArray())
    print("x:", x.toStr(), "cos(pi):", formatFloat(sol.y.get2(sol.steps, 0), 6))
    print("BFGS x*:", formatFloat(opt.x[0], 4), formatFloat(opt.x[1], 4), "Welch p:", formatFloat(tt.pvalue, 6))
}
```

See [docs/REFERENCE.md](./REFERENCE.md) for all 1,173 exported symbols across 14 modules, [docs/numpy_parity.md](./numpy_parity.md) for the NumPy 1:1 migration table, and [docs/PERFORMANCE.md](./PERFORMANCE.md) for GCP `n2-standard-8` peer benchmarks and kernel details.
