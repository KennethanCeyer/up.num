# 7. Probability Distributions, Statistical Tests, and Reproducible RNG

Reproducible Monte Carlo simulations require deterministic bit-exact random streams, while experimental validation requires analytical distribution functions (PDF, CDF, PPF) and hypothesis tests. `up.num` combines `src/random.up` (Xoshiro256** with Ziggurat Gaussian sampling + multi-stream PCG64) with `src/stats.up` (`scipy.stats` distributions and tests).

## Mathematical Formulation

### 1. Reproducible Generators: Xoshiro256** (`defaultRng`) and PCG64 (`pcgRng`)

- **`NumRng` / `defaultRng(seed)`**: Expands a 64 bit seed via SplitMix64 into a 256 bit Xoshiro256** state with period $2^{256} - 1$. Gaussian arrays (`ndRandn`) use the 256 layer Marsaglia-Tsang Ziggurat method, accepting 98.5% of draws with a single table lookup and zero transcendental calls.
- **`Pcg64Rng` / `pcgRng(seed, stream)`**: Advances a 64 bit LCG with an odd stream increment $\text{inc} = 2 \cdot \text{stream} + 1$ and applies the PCG RXS-M-XS output permutation:

$$
s_{k+1} = a s_k + c \pmod{2^{64}}, \qquad \text{out}_k = \operatorname{RXS\text{-}M\text{-}XS}(s_k)
$$

Changing `stream` yields statistically independent sequences from the same base seed across parallel workers.

### 2. Analytical Distributions (PDF, CDF, PPF)

| Distribution | Density / CDF Formula | `up.num` Functions |
| --- | --- | --- |
| Normal $\mathcal{N}(\mu, \sigma^2)$ | $\Phi(x) = \frac{1}{2}\left(1 + \operatorname{erf}\!\left(\frac{x - \mu}{\sigma\sqrt{2}}\right)\right)$ | `normPdf`, `normCdf`, `normPpf` |
| Exponential($\lambda$) | $F(x) = 1 - e^{-\lambda x}$, $F^{-1}(p) = -\frac{\ln(1-p)}{\lambda}$ | `exponPdf`, `exponCdf`, `exponPpf` |
| Student's $t_\nu$ | $F(x) = 1 - \frac{1}{2} I_{\nu / (\nu + x^2)}\!\left(\frac{\nu}{2}, \frac{1}{2}\right)$ ($x \ge 0$) | `tPdf`, `tCdf` |
| Chi-squared $\chi^2_k$ | $F(x) = P\!\left(\frac{k}{2}, \frac{x}{2}\right) = \frac{\gamma(k/2, x/2)}{\Gamma(k/2)}$ | `chi2Pdf`, `chi2Cdf` |

### 3. Hypothesis Tests (`ttest1Samp`, `ttestInd`, `chi2GoodnessOfFit`, `spearmanr`)

Welch's two-sample $t$-test (`ttestInd(a, b, equalVar = false)`) tests $H_0: \mu_A = \mu_B$ without assuming equal variances using the Welch-Satterthwaite degrees of freedom:

$$
t = \frac{\bar{x}_A - \bar{x}_B}{\sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}}, \qquad \nu = \frac{\left(\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}\right)^2}{\frac{(s_A^2 / n_A)^2}{n_A - 1} + \frac{(s_B^2 / n_B)^2}{n_B - 1}}
$$

Pearson's $\chi^2$ goodness-of-fit test evaluates $\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}$ against $\chi^2_{k-1}$.

## Step-by-Step Implementation Guide

### Step 1: Verify Multi-Stream PCG64 and Parallel Xoshiro Reproducibility

Confirm that identical `(seed, stream)` pairs reproduce identical bit patterns while distinct stream IDs produce independent sequences.

```up
import { defaultRng, pcgRng } from up.num

func main() {
    a1 = pcgRng(2026, 1).ndUniform([8], 0.0, 1.0)
    a2 = pcgRng(2026, 1).ndUniform([8], 0.0, 1.0)
    b1 = pcgRng(2026, 2).ndUniform([8], 0.0, 1.0)

    par1 = defaultRng(42).normalParallel([256], 0.0, 1.0, workers = 2)
    par2 = defaultRng(42).normalParallel([256], 0.0, 1.0, workers = 2)
    print("PCG exact repeat:", a1.allclose(a2, atol = 1e-15))
    print("PCG distinct stream:", !a1.allclose(b1, atol = 1e-6))
    print("Parallel normal exact repeat:", par1.allclose(par2, atol = 1e-15))
}
```

### Step 2: Evaluate Exact Quantiles and Tail Probabilities

Check classical 95% confidence quantiles: $z_{0.975} \approx 1.96$, $t_{0.975, \nu=10} \approx 2.228$, and $\chi^2_{0.95, 1} \approx 3.8415$.

```up
import { chi2Cdf, normCdf, normPpf, tCdf } from up.num

func main() {
    z975 = normPpf(0.975, 0.0, 1.0)
    pNorm = normCdf(z975, 0.0, 1.0)
    pT10 = tCdf(2.22813885, 10.0)
    pChi = chi2Cdf(3.84145882, 1.0)
    print("z_0.975:", formatFloat(z975, 5), "Phi(z):", formatFloat(pNorm, 5))
    print("tCdf(2.228, df=10):", formatFloat(pT10, 5), "chi2Cdf(3.8415, df=1):", formatFloat(pChi, 5))
}
```

### Step 3: Run Hypothesis Tests and Rank Correlation

Compare two experimental groups with Welch's $t$-test, verify fair-die counts with $\chi^2$ goodness-of-fit, and measure monotone correlation with `spearmanr`.

```up
import { chi2GoodnessOfFit, spearmanr, toNdArray, ttestInd } from up.num

func main() {
    ctrl = [10.1, 9.8, 10.4, 10.0, 10.2, 9.9].toNdArray()
    trt = [11.5, 11.8, 11.2, 11.9, 11.6, 11.4].toNdArray()
    tt = ttestInd(trt, ctrl, equalVar = false)

    dieObs = [18.0, 22.0, 19.0, 21.0, 20.0, 20.0].toNdArray()
    dieExp = [20.0, 20.0, 20.0, 20.0, 20.0, 20.0].toNdArray()
    chi = chi2GoodnessOfFit(dieObs, dieExp)

    sp = spearmanr([1.0, 2.0, 3.0, 4.0, 5.0].toNdArray(), [2.0, 5.0, 11.0, 20.0, 35.0].toNdArray())
    print("Welch t:", formatFloat(tt.statistic, 3), "p:", formatFloat(tt.pvalue, 6))
    print("Chi2:", formatFloat(chi.statistic, 3), "p:", formatFloat(chi.pvalue, 4))
    print("Spearman rho:", formatFloat(sp.statistic, 4), "p:", formatFloat(sp.pvalue, 6))
}
```

### Step 4: Inspect Moments and Standardize Features

Compute skewness, excess Fisher kurtosis, and standardized z-scores on a simulated sample.

```up
import { defaultRng, ndKurtosis, ndSkew, ndZscore } from up.num

func main() {
    rng = defaultRng(99)
    s = rng.ndRandn([2000])
    zs = ndZscore(s)
    print("skew:", formatFloat(ndSkew(s), 3), "excess kurtosis:", formatFloat(ndKurtosis(s), 3))
    print("zscore mean:", formatFloat(zs.mean(), 6), "std:", formatFloat(zs.std(), 6))
}
```
