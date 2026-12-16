# Sparse PDE

1D Poisson boundary value problem assembled in CSR format and solved via Conjugate Gradient, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/05_sparse_pde/main.up
```

## Output

<p align="center">
  <img src="./poisson_solution_dark.svg#gh-dark-mode-only" width="680" alt="1D Poisson CSR CG solution" />
  <img src="./poisson_solution_light.svg#gh-light-mode-only" width="680" alt="1D Poisson CSR CG solution" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
