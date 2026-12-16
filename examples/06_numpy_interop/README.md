# NumPy and CSV Interop

Lossless IEEE 754 float64 `.npy`, `.npz` ZIP archive, and 2D CSV roundtrip serialization, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/06_numpy_interop/main.up
```

## Output

<p align="center">
  <img src="./interop_dark.svg#gh-dark-mode-only" width="680" alt="NumPy .npy, .npz, and CSV roundtrip" />
  <img src="./interop_light.svg#gh-light-mode-only" width="680" alt="NumPy .npy, .npz, and CSV roundtrip" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
