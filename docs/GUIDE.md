# up.num User Guide

This guide explains the architecture, memory representation, execution model, and numerical workflows of `up.num` — from strided `NdArray` views and zero-allocation `.lazy()` fusion through cache-blocked linear algebra, spectral FFTs, differential equations, sparse iterative solvers, and NumPy binary interop.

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

## Architecture Overview

![up.num architecture pipeline](./assets/pipeline_overview_dark.svg#gh-dark-mode-only)
![up.num architecture pipeline](./assets/pipeline_overview_light.svg#gh-light-mode-only)

| Module | Core Types & Functions | Primary Responsibility |
| --- | --- | --- |
| `ndarray.up` | `NdArray`, `ndZeros`, `ndEye`, `ndLinspace`, `reshape`, `T` | Row-major IEEE 754 `float64` buffer with explicit `shape`, `strides`, and `offset` |
| `ops.up` | `ndAdd`, `ndMeanAxis`, `softmax`, `ndCov`, `ndHistogram` | Trailing-dimension broadcasting, ufuncs, axis reductions, and descriptive statistics |
| `lazy.up` | `LazyExpr`, `.lazy()`, `.parallel(w)` | Zero-allocation expression DAG with affine fusion and single-pass evaluation |
| `stream.up` | `watchValue`, `.stream()`, `.ema()`, `.threshold()` | Reactive numeric streams for rolling statistics and real-time telemetry |
| `linalg.up` | `ndMatmul`, `ndMatmulPar`, `linalgSolve`, `qrDecomp`, `svd`, `eigh` | 32x32 cache-blocked GEMM, LU/QR/Cholesky/SVD/eigen decompositions |
| `fft.up` | `ComplexVec`, `fft`, `ifft`, `rfft`, `fftFreq`, `windowHann` | Iterative radix-2 Cooley-Tukey FFT with arbitrary-length DFT fallback |
| `calculus.up` | `quadAdaptive`, `odeRk4`, `rootBrentq`, `cubicSplineFit`, `minimizeNelderMead` | Numerical integration, ODE solvers, root finding, splines, and derivative-free optimization |
| `sparse.up` | `CsrMatrix`, `csrFromDense`, `csrCgSolve` | Compressed Sparse Row storage and Conjugate Gradient solver for SPD systems |
| `random.up` | `NumRng`, `ndRandn`, `normalParallel` | Deterministic Xoshiro256** PRNG with Box-Muller Gaussian sampling |
| `io.up` | `npySave`, `npyLoad`, `csvSave`, `csvLoad` | Binary NumPy `.npy` (v1.0/v2.0, `<f8`/`<f4`) and 2D CSV exchange |

## Array Creation and Strided Memory Layout

![NdArray strided memory layout](./assets/ndarray_layout_dark.svg#gh-dark-mode-only)
![NdArray strided memory layout](./assets/ndarray_layout_light.svg#gh-light-mode-only)

`NdArray` stores IEEE 754 `float64` elements in a contiguous flat buffer paired with `shape`, `strides` (in elements, C row-major order), and `offset`. For a 2D array of shape `[R, C]`, element `(r, c)` lives at `data[offset + r * strides[0] + c * strides[1]]`.

- **Zero-copy metadata operations**: `T()` swaps `shape` and `strides`, and `sliceAxis0(start, stop)` advances `offset` without copying the backing elements.
- **Contiguous fast path**: When `isContiguous()` holds and two arrays share identical shapes, `up.num` bypasses multi-dimensional coordinate decoding and executes a flat linear loop that LLVM 18 auto-vectorizes with AVX2/NEON.

```up
import up.num

func main() {
    z = ndZeros([3, 4])
    o = ndOnes([2, 2])
    lin = ndLinspace(0.0, 1.0, 11)
    eye = ndEye(4)
    m = ndMat(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    print("z:", z.size, "o:", o.size, "lin:", lin.size, "eye:", eye.size, "m:", m.rows(), "x", m.cols())
}
```

Reshape, transpose, and slice without manual index arithmetic:

```up
import up.num

func main() {
    m = ndMat(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    reshaped = m.reshape([3, -1])   # inferred shape [3, 2]
    transposed = m.T()              # shape [3, 2]
    topRow = m.sliceAxis0(0, 1)     # shape [1, 3]
    print("reshaped:", reshaped.rows(), "x", reshaped.cols())
    print("transposed:", transposed.rows(), "x", transposed.cols())
    print("topRow:", topRow.toStr())
}
```

## Broadcasting, Elementwise Ops, and `.lazy()` Fusion

Binary operators follow NumPy trailing-dimension broadcasting rules: shapes are aligned from the rightmost axis, and dimensions are compatible when equal or when one equals `1`. A broadcast dimension uses stride `0`, avoiding materializing expanded copies.

```up
import up.num

func main() {
    x = ndMat(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    bias = ndVec([10.0, 20.0, 30.0])

    shifted = ndAdd(x, bias)        # broadcasts [1, 3] across 2 rows
    probs = shifted.softmax()       # normalized along the last axis
    colMeans = ndMeanAxis(x, 0)     # shape [3]
    print("shifted:", shifted.toStr())
    print("colMeans:", colMeans.toStr(), "probs mean:", formatFloat(probs.mean(), 4))
}
```

### Avoiding Intermediate Allocations with `.lazy()`

Chaining eager array operations allocates one temporary `NdArray` per stage. Calling `.lazy()` defers execution into a fused expression graph, folding consecutive scalar affine operations (`* a + b`) algebraically and evaluating the entire chain in a single cache-friendly pass:

```up
import up.num

func main() {
    signal = ndLinspace(-2.0, 2.0, 128)
    fused = signal.lazy().mulScalar(2.0).addScalar(0.5).clip(-1.0, 3.0).relu().sum()
    print("fused:", formatFloat(fused, 4))
}
```

Statistical reductions cover `ndSum`, `ndMean`, `ndVar`, `ndStd`, `ndMedian`, `ndQuantile`, `ndPercentile`, `ndCov`, `ndCorrcoef`, and `ndHistogram`.

## Linear Algebra and Decompositions

Dense matrix multiplication (`ndMatmul`) uses a 32x32 cache-blocked `i-p-j` loop order with 4-way inner unrolling so the inner loop streams sequentially across L1-resident rows of `B` and `C`. For larger matrices (`N >= 256`), `ndMatmulPar(a, b, workers)` partitions row strips across native OS threads via `up` / `down` flows over shared `CMem` buffers.

| Decomposition | Function | Complexity | Typical Use Case |
| --- | --- | --- | --- |
| LU (partial pivoting) | `linalgSolve`, `linalgDet`, `linalgInv` | `O(2/3 n^3)` | General square linear systems `Ax = b` |
| Householder QR | `qrDecomp` | `O(2 m n^2)` | Overdetermined least squares, orthogonal basis |
| Thin SVD | `svd`, `linalgMatrixRank`, `linalgCond` | `O(m n^2)` | Low-rank approximation, pseudoinverse, conditioning |
| Symmetric Eigen | `eigh` | `O(n^3)` | PCA covariance spectra, modal vibration analysis |

```up
import up.num

func main() {
    rng = NumRng(42)
    a = ndAdd(rng.ndRandn([16, 16]), ndMulScalar(ndEye(16), 8.0))
    b = rng.ndRandn([16])

    # LU solve, determinant, and inverse
    x = linalgSolve(a, b)
    det = linalgDet(a)
    inv = linalgInv(a)

    # QR least squares, symmetric eigen, and thin SVD
    qr = qrDecomp(a)
    s = svd(a)
    rank = linalgMatrixRank(a, 1e-10)
    cond = linalgCond(a)
    print("x[0]:", formatFloat(x.get1(0), 4), "det:", formatFloat(det, 2), "inv[0,0]:", formatFloat(inv.get2(0, 0), 4))
    print("qr.r[0,0]:", formatFloat(qr.r.get2(0, 0), 4), "s[0]:", formatFloat(s.s.get1(0), 4), "rank:", rank, "cond:", formatFloat(cond, 3))
}
```

## FFT and Spectral Analysis

`fft` runs an iterative in-place radix-2 Cooley-Tukey butterfly pass with bit-reversal permutation for power-of-2 lengths (`O(N log N)`) and falls back automatically to direct DFT for non-power-of-2 lengths. For real-valued signals, `rfft` exploits Hermitian symmetry to return only the `N / 2 + 1` non-negative frequency bins. Always apply a taper window (`windowHann`, `windowHamming`, or `windowBlackman`) before spectral estimation to reduce spectral leakage.

```up
import up.num

func main() {
    n = 1024
    t = ndLinspace(0.0, 1.0, n)
    sig = ndAdd(
        ndSin(ndMulScalar(t, 2.0 * NUM_PI * 12.0)),
        ndMulScalar(ndSin(ndMulScalar(t, 2.0 * NUM_PI * 40.0)), 0.5)
    )
    spec = rfft(sig)
    freqs = fftFreq(n, 1.0 / float(n))
    mag = spec.magnitude()
    print("peak bin:", ndArgmax(mag), "freq[1]:", formatFloat(freqs.get1(1), 2))
}
```

## Calculus, Splines, and ODE Solvers

- **Quadrature**: Use `trapz` for tabulated samples, `simpson` for uniform grids, and `quadAdaptive` (recursive Simpson with error tolerance) for smooth callbacks.
- **Initial Value Problems**: `odeRk4` integrates `dy/dt = f(t, y)` with classical 4th-order Runge-Kutta (`O(h^4)` global error).
- **Root Finding & Optimization**: Use `rootBisect` or `rootBrentq` when you have a sign-changing bracket `[a, b]`, `rootNewton` when an analytic derivative `f'(x)` is available, and `minimizeNelderMead` for smooth derivative-free multidimensional objectives.

```up
import math
import up.num

func main() {
    # Adaptive quadrature of sin(x) over [0, pi] -> 2.0
    area = quadAdaptive((x: float) => math.sin(x), 0.0, NUM_PI, 1e-10)

    # Solve dy/dt = -0.5 * y with y(0) = 1.0 over [0, 4]
    traj = odeRk4((t: float, y: float) => -0.5 * y, 1.0, 0.0, 4.0, 200)

    # Root of x^2 - 2 = 0 via Newton-Raphson
    sqrt2 = rootNewton(
        (x: float) => x * x - 2.0,
        (x: float) => 2.0 * x,
        1.5, 1e-12, 50
    )
    print("area:", formatFloat(area, 6), "y(4):", formatFloat(traj.get1(200), 6), "sqrt2:", formatFloat(sqrt2, 6))
}
```

## Sparse Matrices and NumPy Interop

Dense storage scales as `O(N^2)` bytes and becomes prohibitive for finite-difference PDE grids or graph Laplacians. `CsrMatrix` stores only non-zero entries in three flat arrays (`values`, `colIdx`, `rowPtr`), reducing matrix-vector products to `O(nnz)`. For symmetric positive definite (SPD) systems, `csrCgSolve` converges in `O(sqrt(cond(A)))` iterations without forming dense factorizations.

```up
import up.num

func main() {
    sp = csrFromDense(ndDiag([4.0, 5.0, 6.0, 7.0]), 1e-12)
    sol = csrCgSolve(sp, ndOnes([4]), 1e-10, 200)
    print("nnz:", sp.nnz(), "sol:", sol.toStr())
}
```

Exchange arrays losslessly with Python/NumPy using `.npy` (v1.0/v2.0, little-endian `<f8` and `<f4`, C-contiguous) or 2D CSV files:

```up
import up.num

func main() {
    sol = ndVec([0.25, 0.2, 0.1667, 0.1429])
    _ = npySave("solution.npy", sol)
    loaded = npyLoad("solution.npy")
    _ = csvSave("matrix.csv", ndEye(4))
    print("loaded:", loaded.toStr())
}
```

## Performance and Numerical Stability Tips

1. **Compile with `-O3`**: Debug builds (`-O0`) skip LLVM vectorization and loop unrolling; benchmark and deploy with `up build -O3`.
2. **Use `.lazy()` for multi-step elementwise transforms**: Fusing `scale -> bias -> clip -> relu -> sum` removes intermediate heap allocations and reduces memory bandwidth.
3. **Prefer `linalgSolve` over `linalgInv`**: Solving `Ax = b` directly via LU factorization is faster and more numerically accurate than computing `A^-1 * b`.
4. **Check conditioning before trusting dense solves**: High `linalgCond(a)` (`> 1e10`) indicates near-singularity; switch to QR least squares or Tikhonov regularization (`A^T A + lambda I`).
5. **Seed `NumRng` explicitly**: Every simulation and Monte Carlo run is bit-reproducible across Linux, macOS, and Windows when initialized with an explicit integer seed.

See [docs/REFERENCE.md](./REFERENCE.md) for all 566 exported symbols and [docs/numpy_parity.md](./numpy_parity.md) for the NumPy 1:1 migration table.
