# 4. FFT, Windowing, and Spectral Analysis

Discrete Fourier analysis converts time-domain waveforms into frequency spectra in $O(N \log N)$ time. `up.num` implements radix-2 Cooley-Tukey FFT, half-length real-packed RFFT, taper windows, Welch's averaged periodogram, and 2D/N-D transforms in `src/fft.up`.

## Mathematical Formulation

### Discrete Fourier Transform and Cooley-Tukey Decomposition

For a length-$N$ sequence $x_0, \dots, x_{N-1}$, the forward and inverse DFT are defined as:

$$
X_k = \sum_{n=0}^{N-1} x_n \, e^{-i \frac{2\pi}{N} k n}, \qquad x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{+i \frac{2\pi}{N} k n}
$$

When $N$ is even, splitting $x$ into even-indexed samples $E_k$ and odd-indexed samples $O_k$ yields the radix-2 butterfly recurrence with twiddle factor $W_N^k = e^{-i 2\pi k / N}$:

$$
X_k = E_k + W_N^k O_k, \qquad X_{k + N/2} = E_k - W_N^k O_k \qquad (0 \le k < N/2)
$$

This reduces complexity from $O(N^2)$ to $O(N \log_2 N)$ with $O(N)$ storage.

### Real-Input Hermitian Symmetry ($N/2$ Packing)

For real signals $x_n \in \mathbb{R}$, the spectrum satisfies conjugate symmetry $X_{N-k} = \overline{X_k}$. `rfft` packs the $N$ real samples into an $N/2$-point complex vector $z_m = x_{2m} + i x_{2m+1}$, runs an $N/2$-point FFT, and unpacks the $N/2 + 1$ non-negative frequency bins in a single pass, cutting FLOPs and memory in half.

### Windowing and Welch's Power Spectral Density

Finite observation windows cause spectral leakage when a tone does not land on an exact integer bin. Multiplying by a Hann window reduces sidelobes to $-31.5\text{ dB}$:

$$
w_n = \frac{1}{2}\left(1 - \cos\!\left(\frac{2\pi n}{N - 1}\right)\right)
$$

Welch's method (`welchPsd`) splits a noisy signal into $K$ segments of length $L$ with 50% overlap, applies $w_n$ to each detrended segment, and averages the scaled periodograms:

$$
\hat{P}_{xx}(f_k) = \frac{1}{K \, f_s \sum_{n=0}^{L-1} w_n^2} \sum_{m=0}^{K-1} \left| \operatorname{RFFT}(w \odot x^{(m)})_k \right|^2
$$

averaging $K$ segments cuts estimator variance by a factor of roughly $K$.

## Step-by-Step Implementation Guide

### Step 1: Synthesize a Multi-Tone Signal and Inspect Its Windowed RFFT

Apply `windowHann` before `rfft` and map bins to physical Hz with `rfftfreq`.

```up
import { NUM_PI, ndArgmax, ndLinspace, ndMulScalar, ndSin, rfftfreq, windowHann } from up.num

func main() {
    fs = 256.0
    n = 256
    t = ndLinspace(0.0, 1.0, n)
    sig = ndSin(ndMulScalar(t, 2.0 * NUM_PI * 16.0)).add(
        ndSin(ndMulScalar(t, 2.0 * NUM_PI * 48.0)).mulScalar(0.5)
    )
    win = windowHann(n)
    spec = sig.mul(win).rfft()
    freqs = rfftfreq(n, 1.0 / fs)
    mag = spec.magnitude()
    peakBin = ndArgmax(mag)
    print("peak bin:", peakBin, "peak freq (Hz):", formatFloat(freqs.get1(peakBin), 2))
}
```

### Step 2: Estimate Noisy Power Spectral Density with Welch's Method

Use `welchPsd` to suppress broadband Gaussian noise and isolate a buried periodic component.

```up
import { NUM_PI, defaultRng, ndArgmax, ndLinspace, ndMulScalar, ndSin, welchPsd } from up.num

func main() {
    rng = defaultRng(7)
    fs = 256.0
    n = 512
    t = ndLinspace(0.0, 2.0, n)
    tone = ndSin(ndMulScalar(t, 2.0 * NUM_PI * 24.0)).mulScalar(2.0)
    noisy = tone.add(rng.ndRandn([n]).mulScalar(0.5))
    w = welchPsd(noisy, fs = fs, nperseg = 128)
    best = ndArgmax(w.psd)
    print("Welch bins:", w.freqs.size, "peak Hz:", formatFloat(w.freqs.get1(best), 2))
}
```

### Step 3: Verify Parseval's Energy Conservation and Exact Round-Trip

Verify that time-domain energy equals scaled frequency-domain energy ($\sum |x_n|^2 = \frac{1}{N} \sum |X_k|^2$) and that `irfft(rfft(x), n)` recovers `x` to machine precision.

```up
import { defaultRng } from up.num

func main() {
    rng = defaultRng(42)
    x = rng.ndRandn([64])
    spec = x.fft()
    timeEnergy = x.mul(x).sum()
    mag = spec.magnitude()
    freqEnergy = mag.mul(mag).sum() / 64.0
    rebuilt = x.rfft().irfft(64)
    print("Parseval diff:", formatFloat(abs(timeEnergy - freqEnergy), 12))
    print("RFFT round-trip err:", formatFloat(x.sub(rebuilt).norm(), 12))
}
```

### Step 4: 2D Spectral Transform and Parallel Row FFTs

Use `fft2` / `ifft2` for 2D spatial filtering and `mat.parallel(workers).fftRows()` for batched multi-channel spectrograms.

```up
import { ifft2, ndOnes } from up.num

func main() {
    img = ndOnes([16, 16])
    sp2 = img.fft2()
    back = ifft2(sp2)
    # DC bin equals sum of all entries (16 * 16 = 256)
    print("DC bin re:", formatFloat(sp2.re.get2(0, 0), 2))
    print("2D round-trip err:", formatFloat(img.sub(back.re).norm(), 12))
}
```
