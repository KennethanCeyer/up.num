<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="440" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="440" alt="up.num logo" />
</p>

<p align="center">
  N-dimensional arrays, linear algebra, Cooley-Tukey FFT, statistics, ODE solvers, CSR sparse matrices, and NumPy .npy I/O compiled natively to LLVM 18 machine code for up.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.num/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.num/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.num/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.num?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.num?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://num.uplang.dev"><img src="https://img.shields.io/badge/docs-live-555555?style=flat&labelColor=222222" alt="Live Docs" /></a>
</p>

![up.num demo](./docs/assets/demo_dark.svg#gh-dark-mode-only)
![up.num demo](./docs/assets/demo_light.svg#gh-light-mode-only)

## Installation

Add `up.num` to your project with `upkg`:

```bash
upkg add up.num
```

Or declare the dependency directly in `upkg.toml`:

```toml
[dependencies]
"up.num" = { git = "https://github.com/KennethanCeyer/up.num", tag = "v0.1.0" }
```

The package has zero external C, Fortran, or BLAS runtime dependencies. Every kernel compiles directly through the standalone `up` LLVM 18 backend on Linux, macOS, and Windows.

## Quickstart

Import `mod` to access all 9 numerical modules from a single namespace:

```up
import mod

func main() {
    # Dense linear solve (A * x = b)
    a = ndMat(3, 3, [
        4.0, 1.0, 0.0,
        1.0, 4.0, 1.0,
        0.0, 1.0, 3.0
    ])
    b = ndVec([5.0, 6.0, 4.0])
    x = linalgSolve(a, b)
    print("solution:", x.toStr())

    # 1D Cooley-Tukey FFT on a 1024 point signal
    t = ndLinspace(0.0, 1.0, 1024)
    sig = ndSin(ndMulScalar(t, 2.0 * NUM_PI * 16.0))
    mag = rfft(sig).magnitude()
    print("peak bin:", ndArgmax(mag))

    # 4th order Runge-Kutta ODE integration for dy/dt = y
    traj = odeRk4((t: float, y: float) -> float => y, 1.0, 0.0, 1.0, 100)
    print("y(1.0) =", formatFloat(traj.get1(100), 6))

    # Save directly to standard NumPy .npy format
    _ = npySave("trajectory.npy", traj)
}
```

Compile and run with `-O3`:

```bash
up run -O3 main.up
```

## Modules

| Module | Source | Coverage | Highlights |
| --- | --- | --- | --- |
| NdArray | `src/ndarray.up` | 98.6% | Strided row-major float64 arrays, reshaping, slicing, broadcasting, concat, stack, `ndWhere` |
| Ops and Stats | `src/ops.up` | 99.7% | Broadcast arithmetic, `ndFma`, trig, `ndErf`, `ndSigmoid`, `ndSoftmax`, quantiles, histograms |
| Linear Algebra | `src/linalg.up` | 97.6% | 32x32 cache-blocked GEMM, parallel `ndMatmulPar`, batched `ndBmm`, LU, Cholesky, QR, Eigh, SVD |
| FFT | `src/fft.up` | 100.0% | Radix-2 Cooley-Tukey `fft`, `ifft`, `rfft`, `irfft`, `fftFreq`, `fftShift`, 1D convolution |
| Random | `src/random.up` | 98.8% | Deterministic Xoshiro256** PRNG with uniform, normal, exponential, Bernoulli, Poisson, Gamma, Beta |
| Calculus and ODE | `src/calculus.up` | 98.6% | `polyfit`, `ndGradient`, `trapz`, `simpson`, `quadAdaptive`, `odeRk4`, `rootBisect`, `rootNewton` |
| Sparse Matrices | `src/sparse.up` | 100.0% | `CsrMatrix`, `csrFromDense`, `spmv`, O(nnz) `transpose`, `csrCgSolve` |
| I/O | `src/io.up` | 94.8% | Binary NumPy `.npy` v1.0/v2.0 (`<f8` and `<f4`) and 2D CSV read/write |

All 228 exported symbols across the 9 modules carry `##` docstrings enforced in CI by `scripts/gen-docs.mjs --check`.

## Benchmarks

Measured on Linux x64 (`Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 logical cores) comparing `up 0.2.0` (`LLVM 18 embedded, -O3`) against an identical native `C (-O3 -lm, Clang 18)` baseline:

| Workload | Size | up.num (-O3) | C (-O3) | Throughput |
| --- | --- | ---: | ---: | ---: |
| GEMM 128x128 | 128x128 | 2.875 ms | 0.412 ms | 1.459 GFLOP/s |
| GEMM 256x256 | 256x256 | 26.387 ms | 4.726 ms | 1.272 GFLOP/s |
| LU Solve 128x128 | 128x128 | 0.349 ms | 0.243 ms | 4.007 GFLOP/s |
| LU Solve 256x256 | 256x256 | 1.859 ms | 1.639 ms | 6.015 GFLOP/s |
| 1D FFT 4096 | 4096 pts | 0.151 ms | 0.106 ms | 27.054 Mpts/s |
| 1D FFT 65536 | 65536 pts | 4.009 ms | 2.835 ms | 16.347 Mpts/s |
| CSR CG 4096 | 12286 nnz | 2.836 ms | 0.464 ms | 1.444 Melem/s |
| Broadcast + Sum 100k | 200x500 | 1.057 ms | 0.256 ms | 94.567 Melem/s |

Reproduce these measurements locally:

```bash
node benchmarks/run.mjs
```

Full results and interactive charts are published at [num.uplang.dev/benchmarks](https://num.uplang.dev/benchmarks).

## Documentation

- Live documentation and interactive playground: [num.uplang.dev](https://num.uplang.dev)
- User guide: [docs/GUIDE.md](./docs/GUIDE.md)
- Generated API reference (228 symbols, 100 percent coverage): [docs/REFERENCE.md](./docs/REFERENCE.md)

## Testing and Verification

Run the test suite with coverage enforcement and verify docstring sync:

```bash
up test --coverage --min-coverage 95 --no-cache tests/
node scripts/gen-docs.mjs --check
```

## License

Licensed under the [Apache License 2.0](./LICENSE).
