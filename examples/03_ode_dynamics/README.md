# ODE Dynamics

4th order Runge-Kutta integration for damped oscillation, logistic growth, and adaptive Simpson quadrature, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/03_ode_dynamics/main.up
```

## Output

<p align="center">
  <img src="./ode_trajectory_dark.svg#gh-dark-mode-only" width="680" alt="RK4 damped oscillator trajectory" />
  <img src="./ode_trajectory_light.svg#gh-light-mode-only" width="680" alt="RK4 damped oscillator trajectory" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
