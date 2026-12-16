<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="440" alt="up.num logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="440" alt="up.num logo" />
</p>

<p align="center">
  Native N-dimensional numerical computing for up, with broadcasting NdArray, linear algebra, 1D and 2D FFT, windowing, cubic splines, root finding, Nelder-Mead optimization, CSR sparse solvers, and NumPy .npy interop.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.num/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.num/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.num/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.num?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.num?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://num.uplang.dev"><img src="https://img.shields.io/badge/docs-live-555555?style=flat&labelColor=222222" alt="Live Docs" /></a>
</p>

![up.num demo](./docs/assets/demo_dark.svg#gh-dark-mode-only)
![up.num demo](./docs/assets/demo_light.svg#gh-light-mode-only)

`up.num` provides 254 pure-up numerical computing APIs compiled ahead of time through LLVM 18 (`-O3`) with deterministic memory cleanup and zero external C or Fortran runtime dependencies. Browse the interactive documentation, Numerical Lab, and benchmarks at [num.uplang.dev](https://num.uplang.dev).

## Installation

Install the standalone `up` v0.2.0 toolchain on your platform, then add `up.num` to your project.

| Platform | Toolchain Install Command | Verify Command |
| :--- | :--- | :--- |
| Linux (`x86_64`, `aarch64`) | `curl -fsSL https://raw.githubusercontent.com/KennethanCeyer/up/main/install.sh \| sh` | `up version --verbose` |
| macOS (`arm64`, `x86_64`) | `curl -fsSL https://raw.githubusercontent.com/KennethanCeyer/up/main/install.sh \| sh` | `up version --verbose` |
| Windows (`x86_64` PowerShell) | `irm https://raw.githubusercontent.com/KennethanCeyer/up/main/install.ps1 \| iex` | `up.exe version --verbose` |

Add `up.num` to an existing project with the package manager:

```bash
up pkg add up.num
```

Or declare it directly in `upkg.toml`:

```toml
[package]
name = "my-solver"
version = "0.1.0"

[dependencies]
"up.num" = "0.1.0"
```

## Quick Start

Create `main.up` to solve a linear system, run a windowed 1D FFT, and fit a natural cubic spline in a single compiled binary:

```up
import math
import mod

func main() {
    # 1. Solve Ax = b with partial-pivoting LU decomposition
    a = ndMat(3, 3, [
        4.0, 1.0, 0.0,
        1.0, 3.0, 1.0,
        0.0, 1.0, 2.0
    ])
    b = ndVec([1.0, 2.0, 3.0])
    x = linalgSolve(a, b)
    print("solve x =", x.toStr())

    # 2. Dominant eigenpair via power iteration
    dom = powerIteration(a, 1e-10, 100)
    print("dominant lambda =", formatFloat(dom.eigenvalue, 4))

    # 3. Windowed 64 sample FFT and power spectral density peak
    n = 64
    w = windowHann(n)
    raw = listFill(n, 0.0)
    for i in range(n) {
        raw[i] = math.cos(2.0 * NUM_PI * 6.0 * float(i) / float(n))
    }
    psd = rfftPower(ndMul(NdArray([n], raw), w))
    print("peak bin =", ndArgmax(psd))

    # 4. Natural cubic spline interpolation and Brent root finding
    sp = cubicSplineFit(ndVec([0.0, 1.0, 2.0, 3.0]), ndVec([0.0, 1.0, 4.0, 9.0]))
    r = rootBrentq((t: float) => t * t - 2.0, 1.0, 2.0, 1e-12, 100)
    print("spline(1.5) =", formatFloat(sp.eval(1.5), 4), "sqrt(2) =", formatFloat(r, 6))
}
```

Compile and execute with LLVM `-O3`:

```bash
up build -O3 main.up -o demo && ./demo
```

Expected output:

```text
solve x = [0.166667, 0.333333, 1.333333]
dominant lambda = 4.7321
peak bin = 6
spline(1.5) = 2.2500 sqrt(2) = 1.414214
```

### Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `command not found: up` | `~/.local/bin` is not in `PATH` | Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile |
| `cannot find module mod` | Package dependencies not fetched | Run `up pkg install` in the project directory containing `upkg.toml` |
| `shape mismatch` runtime error | Incompatible trailing dimensions in binary op | Verify shapes with `a.shape` or reshape via `a.reshape([...])` |
| `rootBrentq requires opposite signs` | Bracket `[a, b]` does not straddle a root | Confirm `f(a) * f(b) <= 0.0` before calling `rootBrentq` |

## Architecture and Memory Layout

Every module in `up.num` compiles straight into native machine code through LLVM 18 without a garbage collector or C bridge layer.

<p align="center">
  <img src="./docs/assets/pipeline_overview_dark.svg#gh-dark-mode-only" width="840" alt="up.num module architecture" />
  <img src="./docs/assets/pipeline_overview_light.svg#gh-light-mode-only" width="840" alt="up.num module architecture" />
</p>

`NdArray` stores elements in contiguous row-major `float64` memory with explicit `shape` and `strides` arrays. Broadcasting aligns trailing axes using zero-stride views without duplicating read-only bias vectors.

<p align="center">
  <img src="./docs/assets/ndarray_layout_dark.svg#gh-dark-mode-only" width="840" alt="NdArray memory layout and broadcasting" />
  <img src="./docs/assets/ndarray_layout_light.svg#gh-light-mode-only" width="840" alt="NdArray memory layout and broadcasting" />
</p>

## Feature Parity Comparison

The matrix below compares `up.num` against NumPy, SciPy, and Rust `nalgebra` across everyday numerical workflows.

| Capability | `up.num` | NumPy | SciPy | Rust `nalgebra` |
| :--- | :--- | :--- | :--- | :--- |
| N-D strided arrays and broadcasting | Built in (`NdArray`, `ndWhere`, `ndMaskSelect`, `ndArgsort`) | Built in | Via NumPy | 1D/2D focused |
| Dense linear algebra (LU, QR, Cholesky, SVD, Eigh) | Built in (`luDecomp`, `qrDecomp`, `cholesky`, `svd`, `eigh`, `powerIteration`) | Partial (`np.linalg`) | Full (`scipy.linalg`) | Built in |
| 1D and 2D FFT, RFFT, windows, PSD | Built in (`fft`, `fft2`, `rfftPower`, `windowHann`, `windowHamming`, `windowBlackman`) | `np.fft` | `scipy.fft`, `scipy.signal` | External crate |
| Calculus, RK4 ODE, cubic splines, root finding | Built in (`odeRk4`, `cubicSplineFit`, `rootBrentq`, `minimizeNelderMead`) | Polynomials only | `scipy.integrate`, `scipy.optimize` | External crate |
| Sparse CSR and Conjugate Gradient | Built in (`CsrMatrix`, `csrCgSolve`) | External | `scipy.sparse` | `nalgebra-sparse` |
| NumPy `.npy` v1.0 and CSV I/O | Built in (`npySave`, `npyLoad`, `csvSave`, `csvLoad`) | Built in | Via NumPy | External crate |
| Native ahead of time LLVM `-O3` binary | Yes (single binary, zero GC) | C extensions + Python runtime | C/Fortran + Python runtime | Yes (LLVM) |

## Complexity and Storage Reference

| Algorithm or Structure | Time Complexity | Space Complexity | Memory Representation |
| :--- | :--- | :--- | :--- |
| `NdArray` reshape, transpose, slice | `O(1)` view / `O(N)` copy | `O(ndim)` view | Row-major contiguous `float64` buffer |
| `ndArgsort` (bottom-up merge sort) | `O(N log N)` | `O(N)` | Contiguous integer index list |
| `ndMatmul` (32x32 cache-blocked GEMM) | `O(M * K * N)` | `O(M * N)` | Contiguous row-major output |
| `luDecomp`, `qrDecomp`, `cholesky` | `O(N^3)` | `O(N^2)` | Dense 2D `NdArray` |
| `fft` / `rfft` (radix-2 Cooley-Tukey) | `O(N log N)` | `O(N)` | Split `ComplexVec` (`re`, `im` lanes) |
| `fft2` / `ifft2` (separable 2D FFT) | `O(R * C * log(R * C))` | `O(R * C)` | Split `ComplexMat` (`re`, `im` grids) |
| `cubicSplineFit` (Thomas tridiagonal) | `O(N)` fit, `O(log N)` eval | `O(N)` | 4 piecewise coefficient arrays |
| `CsrMatrix.spmv` / `csrCgSolve` | `O(nnz)` per iteration | `O(nnz + rows)` | Compressed Sparse Row (`values`, `colIdx`, `rowPtr`) |

## Benchmarks

All numbers below are median timings measured on `Intel(R) Xeon(R) CPU @ 2.20GHz` (4 logical cores, Linux x86_64) comparing `up.num` (`up build -O3`, LLVM 18) against identical deterministic float64 implementations in C++20 (`clang++ -O3 -march=native`), Rust (`rustc -C opt-level=3 -C target-cpu=native`), Go (`go build`), and Java 21 (JIT warmed HotSpot C2). Every workload verifies numerical checksums across all 5 languages within `1e-4` relative tolerance. Run `node benchmarks/compare/run_compare.mjs` to reproduce on your hardware.

| Workload | `up.num` (`-O3`) | C++20 (`-O3`) | Rust (`opt-3`) | Go | Java 21 | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 256x256 | **4.202 ms** | 5.723 ms | 5.078 ms | 25.854 ms | 23.446 ms | 7.985 GFLOP/s |
| Dense GEMM 512x512 | **35.930 ms** | 39.319 ms | 45.520 ms | 192.387 ms | 196.097 ms | 7.471 GFLOP/s |
| LU Linear Solve 256x256 | 3.117 ms | 1.961 ms | 2.727 ms | 6.969 ms | 11.956 ms | 3.588 GFLOP/s |
| 1D Cooley-Tukey FFT 16384 | **0.510 ms** | 0.766 ms | 0.848 ms | 1.036 ms | 2.571 ms | 32.125 Mpts/s |
| 1D Cooley-Tukey FFT 65536 | **2.859 ms** | 3.362 ms | 4.459 ms | 6.545 ms | 5.115 ms | 22.923 Mpts/s |
| CSR Sparse CG 4096 | 1.207 ms | 0.775 ms | 1.104 ms | 2.288 ms | 4.863 ms | 3.394 Melem/s |
| Broadcast Add + Sum 500k | 1.698 ms | 1.521 ms | 1.672 ms | 3.100 ms | 5.879 ms | 294.464 Melem/s |

## Documentation and Development

- User Guide: [docs/GUIDE.md](./docs/GUIDE.md)
- Full API Reference (254 symbols, 100 percent docstring coverage): [docs/REFERENCE.md](./docs/REFERENCE.md)
- Interactive Website and Numerical Lab: [num.uplang.dev](https://num.uplang.dev)

Run tests, coverage, and docstring verification locally:

```bash
up test --coverage --min-coverage 95 tests/
node scripts/gen-docs.mjs --check
```

## License

Released under the [Apache-2.0](./LICENSE) license.
