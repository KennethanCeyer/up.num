<h1 align="center">up.num</h1>

<p align="center">
  Official N-dimensional numerical computing, linear algebra, FFT, statistics, calculus, ODE, and sparse matrix library for <a href="https://uplang.dev">up</a>.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.num/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.num/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.num?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://num.uplang.dev"><img src="https://img.shields.io/badge/docs-num.uplang.dev-555555?style=flat&labelColor=222222" alt="Docs" /></a>
</p>

`up.num` is an official first-party [`upkg`](https://upkg.uplang.dev) package providing N-dimensional arrays (`NdArray`), broadcasting arithmetic, cache-blocked and multi-threaded linear algebra, Cooley-Tukey FFT/IFFT, deterministic PRNG distributions, calculus and ODE solvers, CSR sparse matrices with Conjugate Gradient, and binary NumPy `.npy` / CSV interoperability—compiled directly to native code with LLVM 18 and verified at **98.6% test coverage** and **0 leaked bytes**.

## Install

```bash
up pkg add up.num
up pkg install
```

## Quick Start

```up
import up.num

func main() {
    a = ndMat(3, 3, [2.0, 1.0, 1.0, 4.0, -6.0, 0.0, -2.0, 7.0, 2.0])
    b = ndVec([5.0, -2.0, 9.0])

    # Linear solve, SVD, and fluent chaining
    x = linalgSolve(a, b)
    sv = svd(a)
    normed = x.scale(0.5).relu()

    print("solution:", x.toStr())
    print("singular values:", sv.s.toStr())
    print("norm:", normed.norm())
}
```

## Modules & Capabilities

| Module | Highlights |
| --- | --- |
| `ndarray` | `NdArray` with shape/strides/views, `ndZeros`/`ndOnes`/`ndArange`/`ndLinspace`/`ndLogspace`/`ndEye`/`ndDiag`, `reshape(-1)`, `transpose2D`, `permute`, `sliceAxis0`, `ndBroadcastTo`, `ndConcat`, `ndStack`, `ndVstack`, `ndHstack`, `ndWhere`, `ndTile`, `ndPad1D` |
| `ops` | Full N-D broadcasting arithmetic (`ndAdd`/`ndSub`/`ndMul`/`ndDiv`/`ndPow`/`ndFma`), ufuncs (`exp`, `log`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `erf`, `sigmoid`, `relu`, `softplus`, `softmax`), axis reductions, variance/std/quantiles/correlation/histogram, fluent `.add()`/`.matmul()`/`.sum()`/`.mean()`/`.norm()` |
| `linalg` | Cache-blocked 4-way unrolled GEMM (`ndMatmul`), zero-copy `up`/`down` multi-threaded GEMM (`ndMatmulPar`), batched matmul (`ndBmm`), `ndDot`, `ndOuter`, `ndKron`, LU with partial pivoting, `linalgSolve`, `linalgInv`, `linalgDet`, `cholesky`, Householder `qrDecomp`, `linalgLstsq`, Cyclic Jacobi `eigh`, `svd`, `linalgPinv`, `linalgMatrixRank`, `linalgCond` |
| `fft` | Radix-2 Cooley-Tukey `fft`/`ifft`, arbitrary-length DFT fallback, `rfft`/`irfft`, `fftFreq`, `fftShift`, `ndConvolve1D`, `ndCorrelate1D` |
| `random` | Deterministic Xoshiro256** `NumRng`: `uniform`, `normal`, `exponential`, `bernoulli`, `poisson`, `gamma`, `beta`, `randint`, `permutation`, `ndUniform`, `ndRandn` |
| `calculus` | `polyval`, `polyfit`, `polyder`, `polyint`, `ndDiff`, `ndGradient`, `trapz`, `simpson`, `quadAdaptive`, `odeRk4`, `rootBisect`, `rootNewton`, `minimizeGradDescent`, `interp1dLinear` |
| `sparse` | `CsrMatrix` (`csrFromDense`, `toDense`, `spmv`, `transpose`, `nnz`, `density`) and `csrCgSolve` Conjugate Gradient solver |
| `io` | Binary NumPy `.npy` v1.0 (`<f8` / `<f4`) `npyEncode`/`npyDecode`/`npySave`/`npyLoad` and `csvSave`/`csvLoad` |

## Benchmarks (`up.num -O3` vs NumPy 2.5.5)

Measured on Linux x86_64 (`benchmarks/bench_num.up` compiled with LLVM 18 `-O3` vs NumPy 2.5.5 on CPython 3.12):

| Workload | `up.num` (`-O3`) | NumPy 2.5.5 | Notes |
| --- | ---: | ---: | --- |
| **128×128 GEMM (`ndMatmul`)** | **3.22 ms** | 3.95 ms | 1.23× faster |
| **128×128 LU Linear Solve** | **0.40 ms** | 0.40 ms | 1.00× parity |
| **4096-pt Radix-2 FFT** | **0.156 ms** | 6.212 ms | 39.8× faster (zero interpreter overhead) |
| **100,000-elem FMA (`a*b+a`)** | 2.26 ms | **1.87 ms** | 0.83× |
| **Peak RSS** | **10.0 MB** | 37.7 MB | 73% lower memory footprint |

## Documentation & Examples

- [Full Guide](./docs/GUIDE.md)
- [API Reference](./docs/REFERENCE.md)
- [Benchmark Source](./benchmarks/bench_num.up)
- [Web Documentation](https://num.uplang.dev)

## License

Apache License 2.0. See [LICENSE](./LICENSE).
