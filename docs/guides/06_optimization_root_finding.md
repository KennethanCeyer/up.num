# 6. Root Finding and Nonlinear Optimization (Newton, Brent, BFGS, CG)

Solving $f(x) = 0$ and minimizing unconstrained smooth objectives $\min_{x \in \mathbb{R}^n} f(x)$ are central to parameter estimation, inverse problems, and scientific computing. `up.num` provides bracketed, derivative-free, conjugate-gradient, and quasi-Newton solvers in `src/calculus.up` matching `scipy.optimize`.

## Mathematical Formulation

### 1. Scalar Root Finding: Brent's Method (`rootBrentq`) and Newton-Raphson (`rootNewton`)

Given a smooth $f$ with derivative $f'$, Newton-Raphson converges quadratically near simple roots ($|e_{k+1}| \approx C |e_k|^2$):

$$
x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}
$$

When $f'$ is unavailable or global convergence is required on a sign-changing bracket $f(a) f(b) \le 0$, Brent's method (`rootBrentq`) combines inverse quadratic interpolation and secant steps with safe bisection fallbacks, guaranteeing convergence without ever leaving $[a, b]$.

### 2. 1D Derivative-Free Minimization (`minimizeBrent`)

To minimize $f(x)$ on $[a, b]$ without derivatives, Brent's algorithm fits a parabola through the three best points $(x, w, v)$ and accepts the vertex step whenever it lies strictly inside the bracket and decreases step size; otherwise it falls back to a golden-section step with factor $\frac{3 - \sqrt{5}}{2} \approx 0.381966$.

### 3. Quasi-Newton BFGS (`minimizeBfgs`)

Computing and inverting an $n \times n$ Hessian at every step costs $O(n^3)$. BFGS maintains a symmetric positive-definite inverse Hessian approximation $H_k \approx (\nabla^2 f(x_k))^{-1}$ updated in $O(n^2)$ using the secant pair $s_k = x_{k+1} - x_k$ and $y_k = \nabla f(x_{k+1}) - \nabla f(x_k)$ with $\rho_k = (y_k^T s_k)^{-1}$:

$$
p_k = -H_k \nabla f(x_k), \qquad H_{k+1} = (I - \rho_k s_k y_k^T) H_k (I - \rho_k y_k s_k^T) + \rho_k s_k s_k^T
$$

Combined with Armijo backtracking line search $f(x_k + \alpha p_k) \le f(x_k) + c_1 \alpha \nabla f(x_k)^T p_k$ ($c_1 = 10^{-4}$), BFGS achieves superlinear convergence on smooth curved valleys.

### 4. Nonlinear Conjugate Gradient (`minimizeCg`)

For high-dimensional objectives where storing $O(n^2)$ inverse Hessian matrices is undesirable, Polak-Ribiere+ Nonlinear CG uses only $O(n)$ memory:

$$
\beta_k^{\text{PR+}} = \max\!\left(0, \frac{g_{k+1}^T (g_{k+1} - g_k)}{g_k^T g_k}\right), \qquad p_{k+1} = -g_{k+1} + \beta_k^{\text{PR+}} p_k
$$

| Solver | Function | Derivative | Memory | Best For |
| --- | --- | --- | --- | --- |
| Bisection / Brentq | `rootBisect`, `rootBrentq` | None | $O(1)$ | Guaranteed 1D root in $[a, b]$ |
| Newton-Raphson | `rootNewton` | Analytic $f'$ | $O(1)$ | Fast quadratic 1D root refinement |
| 1D Brent | `minimizeBrent` | None | $O(1)$ | Bounded 1D scalar minimization |
| Nelder-Mead | `minimizeNelderMead` | None | $O(n^2)$ | Noisy or non-smooth low-$n$ objectives |
| Nonlinear CG | `minimizeCg` | Finite-diff $\nabla f$ | $O(n)$ | Large smooth unconstrained problems |
| Quasi-Newton BFGS | `minimizeBfgs` | Finite-diff $\nabla f$ | $O(n^2)$ | Smooth ill-conditioned valleys (Rosenbrock, MLE) |

## Step-by-Step Implementation Guide

### Step 1: Bracket and Refine a Nonlinear Root

Solve $\cos(x) - x = 0$ (the Dottie number $x^* \approx 0.739085$) with both `rootBrentq` and `rootNewton`.

```up
import math
import { rootBrentq, rootNewton } from up.num

func main() {
    rBrent = rootBrentq((x: float) -> float => math.cos(x) - x, 0.0, 1.0, 1e-12, 100)
    rNewt = rootNewton(
        (x: float) -> float => math.cos(x) - x,
        (x: float) -> float => -math.sin(x) - 1.0,
        0.5, 1e-12, 50
    )
    print("Brentq:", formatFloat(rBrent, 10), "Newton:", formatFloat(rNewt, 10))
}
```

### Step 2: Minimize a 1D Curve with `minimizeBrent`

Find the minimum of $f(x) = x^4 - 3x^3 + 2$ on $[0, 4]$ (analytic minimizer $x^* = \frac{9}{4} = 2.25$).

```up
import { minimizeBrent } from up.num

func main() {
    xm = minimizeBrent((x: float) -> float => x * x * x * x - 3.0 * x * x * x + 2.0, 0.0, 4.0, tol = 1e-9)
    print("minimizer x*:", formatFloat(xm, 8), "err vs 2.25:", formatFloat(abs(xm - 2.25), 8))
}
```

### Step 3: Solve a Curved 2D Valley with BFGS and Compare Against Nonlinear CG

Minimize an anisotropic coupled quadratic bowl $f(x, y) = (x - 2)^2 + 12(y + 1)^2 + 2xy$ using both `minimizeBfgs` and `minimizeCg`.

```up
import { minimizeBfgs, minimizeCg } from up.num

func main() {
    obj = (p: List<float>) -> float => (p[0] - 2.0) * (p[0] - 2.0) + 12.0 * (p[1] + 1.0) * (p[1] + 1.0) + 2.0 * p[0] * p[1]
    resBfgs = minimizeBfgs(obj, [-3.0, 4.0], tol = 1e-7, maxIter = 200)
    resCg = minimizeCg(obj, [-3.0, 4.0], tol = 1e-7, maxIter = 200)
    print("BFGS nit:", resBfgs.nit, "x:", formatFloat(resBfgs.x[0], 5), formatFloat(resBfgs.x[1], 5), "fun:", formatFloat(resBfgs.fun, 6))
    print("CG   nit:", resCg.nit, "x:", formatFloat(resCg.x[0], 5), formatFloat(resCg.x[1], 5), "fun:", formatFloat(resCg.fun, 6))
}
```

### Step 4: Verify First-Order Optimality ($\|\nabla f(x^*)\|_2 \approx 0$)

Always verify that the returned parameter vector satisfies the necessary stationarity condition $\nabla f(x^*) = 0$.

```up
import { minimizeBfgs, ndGradVec } from up.num

func main() {
    obj = (p: List<float>) -> float => (1.0 - p[0]) * (1.0 - p[0]) + 10.0 * (p[1] - p[0] * p[0]) * (p[1] - p[0] * p[0])
    res = minimizeBfgs(obj, [-1.2, 1.0], tol = 1e-6, maxIter = 300)
    g = ndGradVec(obj, res.x, 1e-6)
    gNorm = sqrt(g[0] * g[0] + g[1] * g[1])
    print("Rosenbrock-10 x*:", formatFloat(res.x[0], 5), formatFloat(res.x[1], 5), "||grad||:", formatFloat(gNorm, 8))
}
```
