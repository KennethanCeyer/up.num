<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="440" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="440" alt="up.num logo" />
</p>

<p align="center">
  Native N-dimensional numerical computing for <a href="https://uplang.dev">up</a> with broadcasting arrays, linear algebra, FFT, ODE solvers, sparse matrices, and NumPy .npy interop.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.num/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.num/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.num/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.num?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.num?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://num.uplang.dev"><img src="https://img.shields.io/badge/docs-live-555555?style=flat&labelColor=222222" alt="Live Docs" /></a>
</p>

![up.num demo](./docs/assets/demo_dark.svg#gh-dark-mode-only)
![up.num demo](./docs/assets/demo_light.svg#gh-light-mode-only)

`up.num` compiles pure `up` code directly to native LLVM 18 machine code with deterministic scope memory and zero external BLAS, LAPACK, or Python runtime dependencies. Browse interactive demos, guides, and API docs at [num.uplang.dev](https://num.uplang.dev).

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

## Five `up`-Native Pillars

- **Type Receiver Extensions**: Convert `[float]`, `[[float]]`, and `[int]` directly with `.toNdArray()`, and call fluent methods on `NdArray`, `ComplexVec`, and `CsrMatrix`.
- **Fluent Chaining & Ergonomics**: Chain left-to-right with named/default arguments (`axis = 1, keepdims = true`, `ddof = 1`, `atol = 1e-8`), trailing block lambdas (`a.map { it * 2.0 }`, `a.filter { it > 0.0 }`), and compile-time `a.frozen()`.
- **`upflow` Multi-Threaded Parallelism**: Scale compute-heavy work across OS threads via `.parallel(workers).matmul(b)`, `.parallel(workers).fftRows()`, `.parallel(workers).sum()`, and deterministic `rng.normalParallel(...)`.
- **Zero-Allocation `.lazy()` Kernel Fusion**: Fuse chained elementwise/broadcast stages into one tight loop with algebraic affine compression and zero intermediate `NdArray` allocations (`a.lazy().parallel(4)...sum()`).
- **Reactive Numeric Streams**: Build live rolling mean, rolling std, EMA, z-score, and threshold pipelines with `watchValue(init).stream().filter { ... }.map { ... }.subscribe { ... }`.

## Examples Showcase

Every example lives in its own folder under [examples/](./examples/README.md) with runnable source code and generated outputs.

| Linear Algebra ([`01_linear_algebra`](./examples/01_linear_algebra/)) | Spectral FFT ([`02_spectral_fft`](./examples/02_spectral_fft/)) |
| :---: | :---: |
| <img src="./examples/01_linear_algebra/svd_spectrum_dark.svg#gh-dark-mode-only" width="400" alt="Thin SVD singular spectrum" /><img src="./examples/01_linear_algebra/svd_spectrum_light.svg#gh-light-mode-only" width="400" alt="Thin SVD singular spectrum" /> | <img src="./examples/02_spectral_fft/fft_spectrum_dark.svg#gh-dark-mode-only" width="400" alt="Windowed RFFT power spectrum" /><img src="./examples/02_spectral_fft/fft_spectrum_light.svg#gh-light-mode-only" width="400" alt="Windowed RFFT power spectrum" /> |

| ODE Dynamics ([`03_ode_dynamics`](./examples/03_ode_dynamics/)) | Sparse PDE ([`05_sparse_pde`](./examples/05_sparse_pde/)) |
| :---: | :---: |
| <img src="./examples/03_ode_dynamics/ode_trajectory_dark.svg#gh-dark-mode-only" width="400" alt="RK4 damped oscillator trajectory" /><img src="./examples/03_ode_dynamics/ode_trajectory_light.svg#gh-light-mode-only" width="400" alt="RK4 damped oscillator trajectory" /> | <img src="./examples/05_sparse_pde/poisson_solution_dark.svg#gh-dark-mode-only" width="400" alt="1D Poisson CSR CG solution" /><img src="./examples/05_sparse_pde/poisson_solution_light.svg#gh-light-mode-only" width="400" alt="1D Poisson CSR CG solution" /> |

Additional folders: [Splines and Optimization](./examples/04_splines_and_opt/) and [NumPy and CSV Interop](./examples/06_numpy_interop/). Browse all interactive previews at [num.uplang.dev/examples](https://num.uplang.dev/examples).

## Benchmarks

Measured on an isolated ephemeral GCP `n2-standard-8` VM (Intel Ice Lake Xeon 2.60GHz, 8 vCPU, 32 GB RAM, Ubuntu 24.04) with OS page caches dropped and verified FP64 checksums across all targets ([CI run](https://github.com/KennethanCeyer/up/actions/runs/49846533007)).

<p align="center">
  <img src="./docs/assets/bench_n2_dark.svg#gh-dark-mode-only" width="820" alt="up.num GCP n2-standard-8 benchmarks" />
  <img src="./docs/assets/bench_n2_light.svg#gh-light-mode-only" width="820" alt="up.num GCP n2-standard-8 benchmarks" />
</p>

<details>
<summary><strong>Full Measured Results on GCP n2-standard-8</strong> (median ms, lower is better)</summary>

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

| Resource | Link |
| --- | --- |
| Live Website | [num.uplang.dev](https://num.uplang.dev) |
| NumPy 1:1 Parity Matrix | [docs/numpy_parity.md](./docs/numpy_parity.md) |
| Examples Gallery | [examples/](./examples/README.md) |
| User Guide | [docs/GUIDE.md](./docs/GUIDE.md) |
| API Reference (566 Symbols) | [docs/REFERENCE.md](./docs/REFERENCE.md) |
| Interactive Benchmarks | [num.uplang.dev/benchmarks](https://num.uplang.dev/benchmarks) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
