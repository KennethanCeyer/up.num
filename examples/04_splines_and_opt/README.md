# Splines and Optimization

Natural cubic spline interpolation, Brentq root finding, and Nelder-Mead Rosenbrock minimization, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/04_splines_and_opt/main.up
```

## Output

<p align="center">
  <img src="./spline_opt_dark.svg#gh-dark-mode-only" width="680" alt="Cubic spline and control knots" />
  <img src="./spline_opt_light.svg#gh-light-mode-only" width="680" alt="Cubic spline and control knots" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
