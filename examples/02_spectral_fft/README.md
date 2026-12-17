# Spectral FFT

Hann windowed 1024 sample RFFT power spectrum and inverse RFFT roundtrip on a noisy 3 tone signal, plotted natively with [`up.plot`](https://plot.uplang.dev).

## Run

```bash
(cd examples && up pkg install)
up run -O3 examples/02_spectral_fft/main.up
```

## Output

<p align="center">
  <img src="./fft_spectrum_dark.svg#gh-dark-mode-only" width="680" alt="Windowed RFFT power spectrum" />
  <img src="./fft_spectrum_light.svg#gh-light-mode-only" width="680" alt="Windowed RFFT power spectrum" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
