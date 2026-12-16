# `up.num` Guide

`up.num` provides N-dimensional dense arrays, cache-blocked linear algebra, FFT, probability distributions, calculus/ODE solvers, CSR sparse linear systems, and NumPy `.npy` / CSV serialization.

## 1. Creating & Transforming `NdArray`

```up
import up.num

a = ndArange(0.0, 12.0, 1.0).reshape([3, 4])
b = ndLinspace(0.0, 1.0, 4)
c = a.add(b)                 # Broadcasts [4] across [3, 4]
t = c.T()                    # [4, 3] transpose
```

## 2. Linear Algebra & Parallel GEMM

```up
rng = NumRng(42)
m1 = rng.ndRandn([128, 128])
m2 = rng.ndRandn([128, 128])
prod = ndMatmul(m1, m2)          # Cache-blocked i-p-j GEMM
par = ndMatmulPar(m1, m2, 4)     # Multi-threaded zero-copy CMem GEMM
qr = qrDecomp(m1)
sv = svd(m1)
```

## 3. FFT, Calculus, ODEs & Sparse Solvers

```up
spec = fft(ndLinspace(0.0, 1.0, 64))
reconstructed = ifft(spec).real()

# Integrate dy/dt = y from t=0..1 with RK4
traj = odeRk4((t: float, y: float) => y, 1.0, 0.0, 1.0, 100)

# Sparse CSR Conjugate Gradient solve
csr = csrFromDense(ndMat(3, 3, [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0]), 1e-12)
sol = csrCgSolve(csr, ndVec([1.0, 2.0, 3.0]), 1e-9, 50)
```

## 4. NumPy `.npy` Interoperability

```up
_ = npySave("weights.npy", prod)
loaded = npyLoad("weights.npy")
```
