<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="76" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="76" alt="up.num logo" />
</p>

<h1 align="center">up.num</h1>

<p align="center">
  Native N-dimensional numerical computing for <a href="https://uplang.dev">up</a> with broadcasting arrays, linear algebra, FFT, ODE solvers, sparse matrices, and NumPy <code>.npy</code> interop.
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

`up.num` gives `up` programs arrays, linear algebra, spectral analysis, statistics, hypothesis tests, adaptive ODE solvers, nonlinear optimization, sparse linear systems, and NumPy file interop in a single native package. Code compiles directly through LLVM 18 with no Python, BLAS, or LAPACK runtime required. Browse interactive demos, LaTeX algorithm guides, and the 666 symbol API reference at [num.uplang.dev](https://num.uplang.dev).

## Installation

Install `up.num` with [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.num
```

Or declare it in `upkg.toml` and run `up pkg install`:

```toml
[dependencies]
"up.num" = "0.1.0"
```

## Quick Start

Solve a linear system, run a zero-allocation fused lazy pipeline, and process a reactive sensor stream in `main.up`:

```up
import math
import up.num

func main() {
    # 1. Fluent receivers on native lists & matrices
    a = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]].toNdArray()
    b = [1.0, 2.0, 3.0].toNdArray()
    x = a.solve(b)

    # 2. Zero-allocation fused lazy pipeline + upflow parallelism
    signal = ndLinspace(-2.0, 2.0, 64)
    fusedSum = signal.lazy().mulScalar(1.5).addScalar(0.5).clip(-1.0, 2.0).relu().sum()

    # 3. Reactive numeric stream with rolling EMA & threshold alerts
    sensor = watchValue(0.0)
    alerts = sensor.stream().ema(0.5).threshold(2.0).collect()
    sensor.feed([1.0, 2.0, 5.0].toNdArray())

    print("solve x =", x.toStr())
    print("fusedSum =", formatFloat(fusedSum, 4), "alerts =", alerts.count())
}
```

Run with optimization enabled:

```bash
up run -O3 main.up
```

Expected output:

```text
solve x = NdArray(shape=[3], data=[0.2222, 0.1111, 1.4444])
fusedSum = 49.0000 alerts = 1
```

## Design and Capabilities

Write array code directly on native `up` lists and matrices, chain transformations without intermediate copies, and scale heavy loops across CPU cores. Under the hood, `up.num` pairs NumPy-compatible strided `NdArray` views with 5 `up`-native execution pillars:

- **Type Receiver Extensions**: Convert `[float]`, `[[float]]`, and `[int]` directly with `.toNdArray()`, and call fluent methods on `NdArray`, `ComplexVec`, and `CsrMatrix`.
- **Fluent Chaining & Ergonomics**: Chain left-to-right with named/default arguments (`axis = 1, keepdims = true`, `ddof = 1`, `atol = 1e-8`), trailing block lambdas (`a.map { it * 2.0 }`, `a.filter { it > 0.0 }`), and compile-time `a.frozen()`.
- **`upflow` Multi-Threaded Parallelism**: Scale compute-heavy work across OS threads via `.parallel(workers).matmul(b)`, `.parallel(workers).fftRows()`, `.parallel(workers).sum()`, and deterministic `rng.normalParallel(...)`.
- **Zero-Allocation `.lazy()` Kernel Fusion**: Fuse chained elementwise/broadcast stages into a single tight loop with algebraic affine compression and no intermediate `NdArray` allocations (`a.lazy().parallel(4)...sum()`).
- **Reactive Numeric Streams**: Build live rolling mean, rolling std, EMA, z-score, and threshold pipelines with `watchValue(init).stream().filter { ... }.map { ... }.subscribe { ... }`.

<details>
<summary>Architecture pipeline and strided NdArray memory layout diagrams</summary>

![up.num architecture pipeline](./docs/assets/pipeline_overview_dark.svg#gh-dark-mode-only)
![up.num architecture pipeline](./docs/assets/pipeline_overview_light.svg#gh-light-mode-only)

![NdArray strided memory layout](./docs/assets/ndarray_layout_dark.svg#gh-dark-mode-only)
![NdArray strided memory layout](./docs/assets/ndarray_layout_light.svg#gh-light-mode-only)

</details>

## Examples Showcase

Every example lives in its own folder under [examples/](./examples/README.md) with runnable `up.num` source code and vector SVG charts rendered natively with [`up.plot`](https://github.com/KennethanCeyer/up.plot) ([plot.uplang.dev](https://plot.uplang.dev)). Run `(cd examples && up pkg install)` once, then execute any example with `up run -O3`.

| Linear Algebra ([`01_linear_algebra`](./examples/01_linear_algebra/)) | Spectral FFT ([`02_spectral_fft`](./examples/02_spectral_fft/)) |
| :---: | :---: |
| <img src="./examples/01_linear_algebra/svd_spectrum_dark.svg#gh-dark-mode-only" width="420" alt="Thin SVD singular spectrum" /><img src="./examples/01_linear_algebra/svd_spectrum_light.svg#gh-light-mode-only" width="420" alt="Thin SVD singular spectrum" /> | <img src="./examples/02_spectral_fft/fft_spectrum_dark.svg#gh-dark-mode-only" width="420" alt="Windowed RFFT power spectrum" /><img src="./examples/02_spectral_fft/fft_spectrum_light.svg#gh-light-mode-only" width="420" alt="Windowed RFFT power spectrum" /> |

| ODE Dynamics ([`03_ode_dynamics`](./examples/03_ode_dynamics/)) | Sparse PDE ([`05_sparse_pde`](./examples/05_sparse_pde/)) |
| :---: | :---: |
| <img src="./examples/03_ode_dynamics/ode_trajectory_dark.svg#gh-dark-mode-only" width="420" alt="RK4 damped oscillator trajectory" /><img src="./examples/03_ode_dynamics/ode_trajectory_light.svg#gh-light-mode-only" width="420" alt="RK4 damped oscillator trajectory" /> | <img src="./examples/05_sparse_pde/poisson_solution_dark.svg#gh-dark-mode-only" width="420" alt="1D Poisson CSR CG solution" /><img src="./examples/05_sparse_pde/poisson_solution_light.svg#gh-light-mode-only" width="420" alt="1D Poisson CSR CG solution" /> |

Additional folders: [Splines and Optimization](./examples/04_splines_and_opt/) and [NumPy and CSV Interop](./examples/06_numpy_interop/). Browse all interactive previews at [num.uplang.dev/examples](https://num.uplang.dev/examples).

## Benchmarks

> [!NOTE]
> **Benchmarking environment:** Collected on an isolated ephemeral **GCP `n2-standard-8` (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 32 GiB RAM, Ubuntu 24.04 LTS)** with OS page caches dropped before every suite and identical FP64 checksums verified across all targets ([CI run](https://github.com/KennethanCeyer/up/actions/runs/49846533007)).
>
> **Empirical validation posture:** `up.num` implements pure-`up` cache-blocked kernels without external C/Fortran BLAS; vendor-tuned OpenBLAS remains faster on dense GEMM, while `up.num` competes directly with C++20/Rust on FFT, sparse CG, and broadcasting. If you encounter numerical edge cases or workload discrepancies, please open an [issue](https://github.com/KennethanCeyer/up.num/issues).

Toolchains compared: **`up.num`** (`up 0.2.0 -O3`, embedded libLLVM 18), **C++20** (`g++ -O3 -march=native`), **Rust** (`-C opt-level=3 -C target-cpu=native`), **Go** (`go build`), **Java 21** (OpenJDK 21 HotSpot C2 JIT, warmed), and **NumPy 2.5.5** (OpenBLAS/LAPACK).

![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.num GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_light.svg#gh-light-mode-only)

<details>
<summary>Full measured results table on GCP n2-standard-8 (median ms, lower is better)</summary>

| Workload | `up.num` (`-O3`) | C++20 (`-O3 native`) | Rust (`-O3 native`) | Go | Java 21 JIT | NumPy 2.5.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 256x256 | **1.800 ms** | 3.705 ms | 2.414 ms | 7.717 ms | 7.916 ms | 0.215 ms |
| Dense GEMM 512x512 | **21.089 ms** | 33.584 ms | 19.641 ms | 63.337 ms | 65.618 ms | 1.830 ms |
| 1D FFT 16,384 | **0.304 ms** | 0.410 ms | 0.492 ms | 0.573 ms | 0.762 ms | 0.349 ms |
| 1D FFT 65,536 | **1.541 ms** | 1.952 ms | 2.295 ms | 2.368 ms | 2.083 ms | 3.588 ms |
| LU Solve 256x256 | **1.550 ms** | 1.437 ms | 1.198 ms | 3.959 ms | 3.788 ms | 0.847 ms |
| CSR Sparse CG 4,096 | **0.398 ms** | 0.381 ms | 0.513 ms | 0.683 ms | 1.482 ms | - |
| Broadcast Add + Sum 500K | **0.777 ms** | 1.051 ms | 1.036 ms | 1.779 ms | 2.961 ms | - |

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide & Cross-Comparison](./docs/GUIDE.md) | NumPy / SciPy / PyTorch User Guide cross-comparison matrix, 4 stage learning roadmap, and package architecture |
| [Step-by-Step LaTeX Algorithm Guides](./docs/guides/01_ndarray_layout_broadcasting.md) | 8 deep guides with LaTeX derivations and runnable `up` snippets: [Layout & Broadcasting](./docs/guides/01_ndarray_layout_broadcasting.md), [Einsum & Tensors](./docs/guides/02_einsum_tensor_contractions.md), [Linear Algebra](./docs/guides/03_linear_algebra_decompositions.md), [FFT & Welch PSD](./docs/guides/04_fft_spectral_analysis.md), [Calculus, Splines & RK45](./docs/guides/05_calculus_interpolation_ode.md), [Optimization (BFGS/CG/Brent)](./docs/guides/06_optimization_root_finding.md), [Stats, Tests & PCG64](./docs/guides/07_probability_stats_rng.md), [COO/CSR/PCG & Performance](./docs/guides/08_sparse_and_performance.md) |
| [NumPy 1:1 Parity Matrix](./docs/numpy_parity.md) | Function-by-function mapping from NumPy/SciPy APIs to idiomatic `up.num` receivers and functions |
| [Performance vs NumPy 2.5.5](./docs/PERFORMANCE.md) | 22-kernel comparison, LLVM IR analysis, Ziggurat/Householder/fusion optimizations, and runtime BLAS bridging |
| [API Reference (666 Symbols)](./docs/REFERENCE.md) | Complete module, class, method, and function signatures across all 13 `up.num` modules |
| [Examples Gallery](./examples/README.md) | 6 self-contained numerical programs with verified outputs and `up.plot` SVG visualizations |
| [Data Visualization (`up.plot`)](https://plot.uplang.dev) | Companion native plotting library ([`KennethanCeyer/up.plot`](https://github.com/KennethanCeyer/up.plot)) powering every example chart |
| [Interactive Website](https://num.uplang.dev) | Live browser playground, KaTeX rendered docs, interactive benchmarks, and searchable API at [num.uplang.dev](https://num.uplang.dev) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
