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

`up.num` provides 252 pure-up numerical computing APIs compiled ahead of time through LLVM 18 (`-O3`) with deterministic memory cleanup and zero external C or Fortran runtime dependencies. Browse the interactive documentation, Numerical Lab, and benchmarks at [num.uplang.dev](https://num.uplang.dev).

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

All numbers below were measured on `Intel(R) Xeon(R) CPU @ 2.20GHz` (4 logical cores, Linux x86_64) comparing `up build -O3` against a matching single-file C `-O3 -lm` baseline (`Clang 18`). Run `node benchmarks/run.mjs` to reproduce on your own hardware.

| Workload | Input Size | `up.num` (`-O3`) | C (`-O3`) | Throughput |
| :--- | :--- | ---: | ---: | ---: |
| GEMM 128x128 | 128x128 | 2.861 ms | 0.431 ms | 1.466 GFLOP/s |
| GEMM 256x256 | 256x256 | 23.701 ms | 4.580 ms | 1.416 GFLOP/s |
| GEMM 512x512 | 512x512 | 189.074 ms | 40.848 ms | 1.420 GFLOP/s |
| LU Solve 128x128 | 128x128 | 0.311 ms | 0.264 ms | 4.496 GFLOP/s |
| LU Solve 256x256 | 256x256 | 1.750 ms | 1.674 ms | 6.391 GFLOP/s |
| Thin SVD 64x64 | 64x64 | 12.478 ms | 5.673 ms | 0.084 GFLOP/s |
| 1D FFT 4096 | 4096 pts | 0.153 ms | 0.106 ms | 26.789 Mpts/s |
| 1D FFT 16384 | 16384 pts | 0.775 ms | 0.602 ms | 21.138 Mpts/s |
| 1D FFT 65536 | 65536 pts | 3.573 ms | 3.344 ms | 18.343 Mpts/s |
| 2D FFT 64x64 | 64x64 | 0.324 ms | 0.216 ms | 12.624 Mpts/s |
| CSR CG 1024 | 1024x1024 (3070 nnz) | 0.733 ms | 0.167 ms | 1.396 Melem/s |
| CSR CG 4096 | 4096x4096 (12286 nnz) | 2.609 ms | 0.457 ms | 1.570 Melem/s |
| Broadcast + Sum 100k | 200x500 + 1x500 | 1.064 ms | 0.250 ms | 93.994 Melem/s |
| Broadcast + Sum 500k | 500x1000 + 1x1000 | 15.442 ms | 1.899 ms | 32.379 Melem/s |

## Documentation and Development

- User Guide: [docs/GUIDE.md](./docs/GUIDE.md)
- Full API Reference (252 symbols, 100 percent docstring coverage): [docs/REFERENCE.md](./docs/REFERENCE.md)
- Interactive Website and Numerical Lab: [num.uplang.dev](https://num.uplang.dev)

Run tests, coverage, and docstring verification locally:

```bash
up test --coverage --min-coverage 95 tests/
node scripts/gen-docs.mjs --check
```

## License

Released under the [Apache-2.0](./LICENSE) license.
