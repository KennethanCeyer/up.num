# Linear Algebra

LU solve, Cholesky, QR, power iteration, and thin SVD on a 6x6 SPD stiffness matrix, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/01_linear_algebra/main.up
```

## Output

<p align="center">
  <img src="./svd_spectrum_dark.svg#gh-dark-mode-only" width="680" alt="Thin SVD singular spectrum" />
  <img src="./svd_spectrum_light.svg#gh-light-mode-only" width="680" alt="Thin SVD singular spectrum" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
