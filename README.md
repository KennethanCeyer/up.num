<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="76" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="76" alt="up.num logo" />
</p>

<h1 align="center">up.num</h1>

<p align="center">
  N-dimensional numerical computing for <a href="https://uplang.dev">up</a>: broadcasting arrays, linear algebra, FFT, ODE solvers, sparse systems, hardware device dispatch, and NumPy <code>.npy</code> interop.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.num/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.num/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.num/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.num?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.num?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://num.uplang.dev"><img src="https://img.shields.io/badge/docs-num.uplang.dev-555555?style=flat&labelColor=222222" alt="Docs" /></a>
</p>

<p align="center">
  <img src="./docs/assets/demo_dark.svg#gh-dark-mode-only" width="680" alt="up.num demo" />
  <img src="./docs/assets/demo_light.svg#gh-light-mode-only" width="680" alt="up.num demo" />
</p>

`up.num` compiles straight to native code via LLVM 18 with no required Python, BLAS, or LAPACK installation, and picks up system CBLAS/LAPACK, FFTW3, Apple Accelerate/Metal, or NVIDIA cuBLAS/CUDA automatically at runtime when present. Every subsystem—arrays, linear algebra, FFT, statistics, calculus/ODE/optimization builders, sparse matrices, lazy fusion, streams, and `.npy`/`.npz` I/O—uses a unified fluent chaining API. Full docs, interactive demos, and the 1,173-symbol API reference live at [num.uplang.dev](https://num.uplang.dev).

## Installation

```bash
up pkg add up.num
```

Or in `upkg.toml` followed by `up pkg install`:

```toml
[dependencies]
"up.num" = "0.1.0"
```

## Quick Start

```up
import math
import { ndLinspace, ode, optimize, toNdArray, watchValue } from up.num

func main() {
    # 1. Fluent linear algebra chaining from standard lists
    a = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]].toNdArray()
    b = [1.0, 2.0, 3.0].toNdArray()
    x = a.solve(b)
    res = a.matvec(x).sub(b).norm()

    # 2. Zero-allocation fused lazy pipeline
    fusedSum = ndLinspace(-2.0, 2.0, 64)
        .lazy()
        .scale(1.5)
        .addScalar(0.5)
        .clip(-1.0, 2.0)
        .relu()
        .sum()

    # 3. Fluent ODE & optimization builders
    sol = ode((t: float, y: List<float>) -> List<float> => [-0.5 * y[0]], [1.0])
        .span(0.0, 2.0)
        .solveRk45()
    opt = optimize((p: List<float>) -> float => (p[0] - 2.0) * (p[0] - 2.0), [0.0])
        .tol(1e-7)
        .lbfgs()

    # 4. Reactive numeric stream with EMA and threshold alerts
    sensor = watchValue(0.0)
    alerts = sensor.stream().ema(0.5).threshold(2.0).collect()
    sensor.feed([1.0, 2.0, 5.0].toNdArray())

    print("solve x =", x.toStr(), "res =", formatFloat(res, 10))
    print("fusedSum =", formatFloat(fusedSum, 4), "ode =", formatFloat(sol.y.get2(sol.steps, 0), 4), "opt =", formatFloat(opt.x[0], 4), "alerts =", alerts.count())
}
```

```bash
up run -O3 main.up
```

```text
solve x = NdArray(shape=[3], dtype=float64, [0.2222, 0.1111, 1.4444]) res = 0.0000000000
fusedSum = 49.0000 ode = 0.3679 opt = 2.0000 alerts = 1
```

## Hardware Acceleration (`@device`)

Annotate compute kernels with `@device("mps")`, `@device("gpu")`, `@device("cuda")`, `@device("tpu")`, `@device("npu")`, `@device("simd")`, or `@device("auto")`, or bind arrays directly with `.onDevice(...)`. On machines without the requested accelerator, `up.num` resolves safely to the fastest available backend (Apple Accelerate AMX/vDSP, CBLAS, or pure-`up` 4-wide SIMD) without errors.

```up
import { DeviceContext, deviceRun, ndEye, ndOnes } from up.num

@device("mps", fallback = "simd")
func matmulKernel(ctx: DeviceContext) {
    _ = ctx.matmul()
}

func main() {
    ctx = DeviceContext(ndEye(4), ndOnes([4, 4]))
    _ = deviceRun("matmulKernel", ctx)
    direct = ndEye(4).onDevice("gpu").matmul(ndOnes([4, 4])).toCpu()
    print("resolved:", ctx.resolved, "sum:", formatFloat(direct.sum(), 1))
}
```

## Capabilities

- **Unified Fluent Chaining API**: Chain operations end-to-end across `NdArray` (`.toNdArray()`, `.reshape()`, `.gtScalar()`, `.selectWhere()`, `.einsum()`, `.solve()`, `.svd()`, `.rfft()`, `.zscore()`, `.ttestInd()`, `.saveNpy()`), `ComplexVec`/`ComplexMat`, `CsrMatrix`/`CooMatrix`, and fluent builders (`ode(...).span(...).solveRk45()`, `optimize(...).tol(...).lbfgs()`, `scalarFn(...).bracket(...).brentq()`, `poly(...).deriv().eval()`, `npzArchive().add(...).save(...)`).
- **SIMD & Hardware Backends**: Pure-`up` BLIS-tiled 4x8 `<4 x double>` FMA GEMM and `accel_simd` vector ops, with zero-copy runtime dispatch to CBLAS/LAPACK, FFTW3, Apple Accelerate (AMX/vDSP), Metal/MPS, and CUDA.
- **Lazy Fusion & `upflow` Parallelism**: `.lazy()` collapses chained elementwise and broadcast stages into a single allocation-free pass; `.parallel(workers)` spreads GEMM, FFT rows, reductions, and RNG across OS threads.
- **Reactive Streams & Scientific Suite**: Rolling EMA/z-score streams (`watchValue`), LU/Cholesky/QR/Eigh/SVD, 1D/2D/N-D FFT & Welch PSD, RK45 ODEs, BFGS/CG/Brent optimization, hypothesis tests, COO/CSR/PCG sparse solvers, and `.npy`/`.npz`/CSV I/O.

<details>
<summary>Architecture and strided NdArray layout diagrams</summary>

![up.num architecture pipeline](./docs/assets/pipeline_overview_dark.svg#gh-dark-mode-only)
![up.num architecture pipeline](./docs/assets/pipeline_overview_light.svg#gh-light-mode-only)

![NdArray strided memory layout](./docs/assets/ndarray_layout_dark.svg#gh-dark-mode-only)
![NdArray strided memory layout](./docs/assets/ndarray_layout_light.svg#gh-light-mode-only)

</details>

## Examples

Runnable examples with [`up.plot`](https://github.com/KennethanCeyer/up.plot) SVG outputs live under [examples/](./examples/README.md). Run `(cd examples && up pkg install)` once, then `up run -O3`.

| Linear Algebra ([`01_linear_algebra`](./examples/01_linear_algebra/)) | Spectral FFT ([`02_spectral_fft`](./examples/02_spectral_fft/)) |
| :---: | :---: |
| <img src="./examples/01_linear_algebra/svd_spectrum_dark.svg#gh-dark-mode-only" width="420" alt="Thin SVD singular spectrum" /><img src="./examples/01_linear_algebra/svd_spectrum_light.svg#gh-light-mode-only" width="420" alt="Thin SVD singular spectrum" /> | <img src="./examples/02_spectral_fft/fft_spectrum_dark.svg#gh-dark-mode-only" width="420" alt="Windowed RFFT power spectrum" /><img src="./examples/02_spectral_fft/fft_spectrum_light.svg#gh-light-mode-only" width="420" alt="Windowed RFFT power spectrum" /> |

| ODE Dynamics ([`03_ode_dynamics`](./examples/03_ode_dynamics/)) | Sparse PDE ([`05_sparse_pde`](./examples/05_sparse_pde/)) |
| :---: | :---: |
| <img src="./examples/03_ode_dynamics/ode_trajectory_dark.svg#gh-dark-mode-only" width="420" alt="RK4 damped oscillator trajectory" /><img src="./examples/03_ode_dynamics/ode_trajectory_light.svg#gh-light-mode-only" width="420" alt="RK4 damped oscillator trajectory" /> | <img src="./examples/05_sparse_pde/poisson_solution_dark.svg#gh-dark-mode-only" width="420" alt="1D Poisson CSR CG solution" /><img src="./examples/05_sparse_pde/poisson_solution_light.svg#gh-light-mode-only" width="420" alt="1D Poisson CSR CG solution" /> |

More examples: [Splines & Optimization](./examples/04_splines_and_opt/) and [NumPy & CSV Interop](./examples/06_numpy_interop/) (also browsable at [num.uplang.dev/examples](https://num.uplang.dev/examples)).

## Benchmarks

Benchmarked on an isolated GCP `n2-standard-8` VM (Intel Ice Lake @ 2.60 GHz, Ubuntu 24.04, `up 0.4.1`, 1 thread pinned across all libraries, page caches dropped, median of 7–11 runs, residuals and checksums verified; [CI run](https://github.com/KennethanCeyer/up/actions/runs/50242655070)). Peers: NumPy 2.5.5, SciPy 1.18.1, C++20 Eigen 3.4 / OpenBLAS / FFTW3 (`g++ -O3 -march=native`), and Rust `faer 0.19` / `ndarray 0.16` / `rustfft 6.2` (`--release -C target-cpu=native`).

`up.num` ranks #1 on 13 of 14 workloads and ties Rust `faer` within 1 µs on Cholesky, while keeping peak memory at 18.1 MB. Pure-`up` BLIS 4x8 SIMD matches Rust `faer` on 256x256 GEMM with zero external BLAS, and lazy fusion, broadcast reductions, split-guru FFTs, and sparse CG open the widest margins. Full per-workload numbers are in the chart and table below.

![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_light.svg#gh-light-mode-only)

<details>
<summary>Full GCP n2-standard-8 results table (1 thread pinned, lower is better)</summary>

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

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide](./docs/GUIDE.md) | NumPy / SciPy / PyTorch mapping, learning roadmap, and package layout |
| [Algorithm Guides](./docs/guides/01_ndarray_layout_broadcasting.md) | 8 LaTeX guides with runnable snippets: [Layout](./docs/guides/01_ndarray_layout_broadcasting.md), [Einsum](./docs/guides/02_einsum_tensor_contractions.md), [Linalg](./docs/guides/03_linear_algebra_decompositions.md), [FFT](./docs/guides/04_fft_spectral_analysis.md), [Calculus & ODE](./docs/guides/05_calculus_interpolation_ode.md), [Optimization](./docs/guides/06_optimization_root_finding.md), [Stats & RNG](./docs/guides/07_probability_stats_rng.md), [Sparse & Perf](./docs/guides/08_sparse_and_performance.md) |
| [NumPy Parity Matrix](./docs/numpy_parity.md) | 1:1 mapping from NumPy/SciPy functions to `up.num` |
| [Performance & Benchmarks](./docs/PERFORMANCE.md) | GCP `n2-standard-8` methodology, Apple Silicon / CUDA hardware timings, and kernel notes |
| [API Reference (1,173 Symbols)](./docs/REFERENCE.md) | Signatures across all 14 modules |
| [Examples](./examples/README.md) | 6 self-contained numerical programs with `up.plot` charts |
| [Website](https://num.uplang.dev) | Browser playground, KaTeX docs, interactive charts, and API search |

## License

Apache-2.0. See [LICENSE](./LICENSE).
