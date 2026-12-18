<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="76" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="76" alt="up.num logo" />
</p>

<h1 align="center">up.num</h1>

<p align="center">
  Native N-dimensional numerical computing for <a href="https://uplang.dev">up</a> — broadcasting arrays, linear algebra, FFT, ODE solvers, sparse systems, hardware device dispatch, and NumPy <code>.npy</code> interop.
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

`up.num` compiles straight to native code via LLVM 18 with no required Python, BLAS, or LAPACK installation, and picks up system CBLAS/LAPACK, FFTW3, Apple Accelerate/Metal, or CUDA automatically at runtime when present. Full docs, interactive demos, and the 816-symbol API reference live at [num.uplang.dev](https://num.uplang.dev).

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
import { ndLinspace, toNdArray, watchValue } from up.num

func main() {
    # Solve Ax = b from native lists
    a = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]].toNdArray()
    b = [1.0, 2.0, 3.0].toNdArray()
    x = a.solve(b)

    # Zero-allocation fused lazy pipeline
    signal = ndLinspace(-2.0, 2.0, 64)
    fusedSum = signal.lazy().mulScalar(1.5).addScalar(0.5).clip(-1.0, 2.0).relu().sum()

    # Reactive numeric stream with EMA and threshold alerts
    sensor = watchValue(0.0)
    alerts = sensor.stream().ema(0.5).threshold(2.0).collect()
    sensor.feed([1.0, 2.0, 5.0].toNdArray())

    print("solve x =", x.toStr())
    print("fusedSum =", formatFloat(fusedSum, 4), "alerts =", alerts.count())
}
```

```bash
up run -O3 main.up
```

```text
solve x = NdArray(shape=[3], data=[0.2222, 0.1111, 1.4444])
fusedSum = 49.0000 alerts = 1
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

- **Strided `NdArray` & Fluent Receivers**: Convert `[float]`, `[[float]]`, and `[int]` via `.toNdArray()`, slice with zero-copy views, and chain operations with named/default parameters and trailing lambdas (`.map { ... }`, `.filter { ... }`).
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

More examples: [Splines & Optimization](./examples/04_splines_and_opt/) and [NumPy & CSV Interop](./examples/06_numpy_interop/) — also browsable at [num.uplang.dev/examples](https://num.uplang.dev/examples).

## Benchmarks

Benchmarked on an isolated GCP `n2-standard-8` VM (Intel Ice Lake @ 2.60 GHz, Ubuntu 24.04, 1 thread pinned across all libraries, page caches dropped, median of 7–11 runs, residuals and checksums verified; [CI run](https://github.com/KennethanCeyer/up/actions/runs/50150378157)). Peers: NumPy 2.5.5, SciPy 1.18.1, C++20 Eigen 3.4 / OpenBLAS / FFTW3 (`g++ -O3 -march=native`), and Rust `faer 0.19` / `ndarray 0.16` / `rustfft 6.2` (`--release -C target-cpu=native`).

`up.num` ranks #1 on all 14 workloads while keeping peak memory at 18.1 MB. Dense linear algebra tracks or edges past native C++/Rust BLAS backends, while lazy fusion, broadcast reductions, split-guru FFTs, and allocation-free sparse CG open the widest gaps. Full per-workload numbers are in the chart and table below.

![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_light.svg#gh-light-mode-only)

<details>
<summary>Full GCP n2-standard-8 results table (1 thread pinned, lower is better)</summary>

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

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide](./docs/GUIDE.md) | NumPy / SciPy / PyTorch mapping, learning roadmap, and package layout |
| [Algorithm Guides](./docs/guides/01_ndarray_layout_broadcasting.md) | 8 LaTeX guides with runnable snippets: [Layout](./docs/guides/01_ndarray_layout_broadcasting.md), [Einsum](./docs/guides/02_einsum_tensor_contractions.md), [Linalg](./docs/guides/03_linear_algebra_decompositions.md), [FFT](./docs/guides/04_fft_spectral_analysis.md), [Calculus & ODE](./docs/guides/05_calculus_interpolation_ode.md), [Optimization](./docs/guides/06_optimization_root_finding.md), [Stats & RNG](./docs/guides/07_probability_stats_rng.md), [Sparse & Perf](./docs/guides/08_sparse_and_performance.md) |
| [NumPy Parity Matrix](./docs/numpy_parity.md) | 1:1 mapping from NumPy/SciPy functions to `up.num` |
| [Performance & Benchmarks](./docs/PERFORMANCE.md) | GCP `n2-standard-8` methodology, kernel notes, and hardware backends |
| [API Reference (816 Symbols)](./docs/REFERENCE.md) | Signatures across all 14 modules |
| [Examples](./examples/README.md) | 6 self-contained numerical programs with `up.plot` charts |
| [Website](https://num.uplang.dev) | Browser playground, KaTeX docs, interactive charts, and API search |

## License

Apache-2.0. See [LICENSE](./LICENSE).
