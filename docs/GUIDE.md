# up.num User Guide

This guide walks through common numerical workflows in `up.num`, from installation and array creation through linear algebra, spectral analysis, differential equations, sparse solvers, and NumPy file exchange.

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

## Array Creation and Memory Layout

`NdArray` stores IEEE 754 float64 elements in row-major (C order) layout alongside explicit `shape`, `strides`, and `offset` metadata. Construct arrays with factory helpers:

```up
import mod

z = ndZeros([3, 4])
o = ndOnes([2, 2])
lin = ndLinspace(0.0, 1.0, 11)
eye = ndEye(4)
m = ndMat(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
```

Reshape, transpose, and slice without manual index arithmetic:

```up
reshaped = m.reshape([3, -1])   # inferred shape [3, 2]
transposed = m.T()              # shape [3, 2]
topRow = m.sliceAxis0(0, 1)     # shape [1, 3]
```

## Broadcasting and Elementwise Operations

Binary operators follow NumPy trailing-dimension broadcasting rules. When shapes match and both inputs are contiguous, `up.num` runs a direct flat loop with no stride overhead.

```up
x = ndMat(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
bias = ndVec([10.0, 20.0, 30.0])

shifted = ndAdd(x, bias)        # broadcasts [1, 3] across 2 rows
probs = shifted.softmax()       # normalized along the last axis
colMeans = ndMeanAxis(x, 0)     # shape [3]
```

Statistical reductions cover `ndSum`, `ndMean`, `ndVar`, `ndStd`, `ndMedian`, `ndQuantile`, `ndPercentile`, `ndCov`, `ndCorrcoef`, and `ndHistogram`.

## Linear Algebra and Decompositions

Dense matrix multiplication (`ndMatmul`) uses a 32x32 cache-blocked `i-p-j` loop with 4 way inner unrolling. For larger matrices, `ndMatmulPar(a, b, workers)` splits row strips across native OS threads via `up` / `down` flows on shared `CMem` buffers.

```up
rng = NumRng(42)
a = ndAdd(rng.ndRandn([64, 64]), ndMulScalar(ndEye(64), 8.0))
b = rng.ndRandn([64])

# LU solve, determinant, and inverse
x = linalgSolve(a, b)
det = linalgDet(a)
inv = linalgInv(a)

# QR least squares, symmetric eigen, and thin SVD
qr = qrDecomp(a)
s = svd(a)
rank = linalgMatrixRank(a, 1e-10)
cond = linalgCond(a)
```

## FFT and Spectral Analysis

`fft` runs an iterative radix-2 Cooley-Tukey butterfly pass for power-of-2 lengths and falls back to direct DFT for arbitrary lengths. `rfft` returns the non-negative half-spectrum (`n / 2 + 1` bins) for real signals.

```up
n = 1024
t = ndLinspace(0.0, 1.0, n)
sig = ndAdd(
    ndSin(ndMulScalar(t, 2.0 * NUM_PI * 12.0)),
    ndMulScalar(ndSin(ndMulScalar(t, 2.0 * NUM_PI * 40.0)), 0.5)
)
spec = rfft(sig)
freqs = fftFreq(n, 1.0 / float(n))
mag = spec.magnitude()
```

## Calculus and ODE Solvers

Integrate sampled data with `trapz`, integrate callbacks with `simpson` or `quadAdaptive`, solve initial value problems with `odeRk4`, and locate roots with `rootBisect` or `rootNewton`.

```up
# Adaptive quadrature of sin(x) over [0, pi] -> 2.0
area = quadAdaptive((x: float) -> float => math.sin(x), 0.0, NUM_PI, 1e-10)

# Solve dy/dt = -0.5 * y with y(0) = 1.0 over [0, 4]
traj = odeRk4((t: float, y: float) -> float => -0.5 * y, 1.0, 0.0, 4.0, 200)

# Root of x^2 - 2 = 0 via Newton-Raphson
sqrt2 = rootNewton(
    (x: float) -> float => x * x - 2.0,
    (x: float) -> float => 2.0 * x,
    1.5, 1e-12, 50
)
```

## Sparse Matrices and NumPy Interop

For large sparse symmetric positive definite systems, construct a `CsrMatrix` directly or convert with `csrFromDense` and solve via `csrCgSolve`.

```up
sp = csrFromDense(ndDiag([4.0, 5.0, 6.0, 7.0]), 1e-12)
sol = csrCgSolve(sp, ndOnes([4]), 1e-10, 200)
```

Exchange arrays with Python, NumPy, or external analysis tools using `.npy` (v1.0/v2.0, `<f8` and `<f4`) or 2D CSV files:

```up
_ = npySave("solution.npy", sol)
loaded = npyLoad("solution.npy")
_ = csvSave("matrix.csv", ndEye(4))
```
