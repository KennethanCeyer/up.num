# up.num Examples

Every folder below is a self-contained runnable example compiled natively with `up run -O3` and visualized using [`up.plot`](https://github.com/KennethanCeyer/up.plot) ([plot.uplang.dev](https://plot.uplang.dev)).

## Setup

Install the example package dependencies (`up.plot`) once before running any example:

```bash
(cd examples && up pkg install)
```

## Gallery

| Example | Description | Run Command |
| --- | --- | --- |
| [Linear Algebra](./01_linear_algebra/) | LU solve, Cholesky, QR, power iteration, and thin SVD on a 6x6 SPD stiffness matrix, plotted with `up.plot`. | `up run -O3 examples/01_linear_algebra/main.up` |
| [Spectral FFT](./02_spectral_fft/) | Hann windowed 1024-sample RFFT power spectrum and inverse RFFT roundtrip on a noisy 3-tone signal. | `up run -O3 examples/02_spectral_fft/main.up` |
| [ODE Dynamics](./03_ode_dynamics/) | 4th order Runge-Kutta integration for damped oscillation, logistic growth, and adaptive Simpson quadrature. | `up run -O3 examples/03_ode_dynamics/main.up` |
| [Splines and Optimization](./04_splines_and_opt/) | Natural cubic spline interpolation, Brentq root finding, and Nelder-Mead Rosenbrock minimization. | `up run -O3 examples/04_splines_and_opt/main.up` |
| [Sparse PDE](./05_sparse_pde/) | 1D Poisson boundary value problem assembled in CSR format and solved via Conjugate Gradient. | `up run -O3 examples/05_sparse_pde/main.up` |
| [NumPy and CSV Interop](./06_numpy_interop/) | Lossless IEEE 754 float64 `.npy`, `.npz`, and 2D CSV roundtrip serialization. | `up run -O3 examples/06_numpy_interop/main.up` |
