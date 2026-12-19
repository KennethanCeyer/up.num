# 5. Numerical Differentiation, Quadrature, Splines, and ODE Solvers

Scientific modeling routinely differentiates black-box functions, integrates curves to tight tolerances, interpolates smooth trajectories through scattered knots, and integrates coupled differential equations. `up.num` provides these algorithms in `src/calculus.up`, mirroring `scipy.integrate` and `scipy.interpolate`.

## Mathematical Formulation

### 1. Central Finite Differences and Jacobian (`ndGradient`, `ndJacobian`)

For interior grid points spaced by $\Delta x$, the second-order central difference eliminates the first-order Taylor error term:

$$
f'(x) = \frac{f(x + h) - f(x - h)}{2h} + O(h^2)
$$

For vector-valued maps $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$, `ndJacobian` evaluates $J_{ij} = \frac{\partial f_i}{\partial x_j}$ across all $n$ coordinate perturbations in $2n$ function calls.

### 2. Adaptive Simpson Quadrature with Richardson Extrapolation (`quadAdaptive`)

Given Simpson's rule $S(a, b) = \frac{b - a}{6}\left(f(a) + 4 f\!\left(\frac{a+b}{2}\right) + f(b)\right)$ with error $O(h^4)$, splitting $[a, b]$ at the midpoint $m$ produces $S(a, m) + S(m, b)$. Because the leading error scales by $2^{-4} = \frac{1}{16}$, the Richardson-extrapolated estimate has $O(h^6)$ accuracy whenever $|S(a, m) + S(m, b) - S(a, b)| \le 15 \varepsilon$:

$$
I \approx S(a, m) + S(m, b) + \frac{S(a, m) + S(m, b) - S(a, b)}{15}
$$

### 3. Natural Cubic Splines (`cubicSplineFit`)

On strictly ascending knots $x_0 < x_1 < \dots < x_{n-1}$ with $h_i = x_{i+1} - x_i$, a $C^2$-continuous piecewise cubic $S_i(x) = a_i + b_i \Delta + c_i \Delta^2 + d_i \Delta^3$ ($\Delta = x - x_i$) satisfies the tridiagonal system for curvature coefficients $c_i$ with natural boundary conditions $c_0 = c_{n-1} = 0$:

$$
h_{i-1} c_{i-1} + 2(h_{i-1} + h_i) c_i + h_i c_{i+1} = \frac{3}{h_i}(y_{i+1} - y_i) - \frac{3}{h_{i-1}}(y_i - y_{i-1})
$$

Because this matrix is strictly diagonally dominant and tridiagonal, the Thomas algorithm solves it in $O(n)$ time and $O(n)$ memory, and spline evaluation runs in $O(\log n)$ via binary search.

### 4. Coupled RK4 (`odeRk4System`) and Adaptive Dormand-Prince RK4(5) (`odeRk45`)

For a coupled system $\frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y})$, classical 4th order Runge-Kutta advances each step by:

$$
\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)
$$

For problems with changing time scales, `odeRk45` uses the 7 stage FSAL Dormand-Prince pair to compute a 5th order solution $\mathbf{y}^{(5)}$ and an embedded 4th order error vector $\mathbf{e} = \mathbf{y}^{(5)} - \mathbf{y}^{(4)}$, scaling step size $h$ automatically:

$$
\text{err} = \sqrt{\frac{1}{d}\sum_{j=1}^{d} \left(\frac{e_j}{\text{atol} + \text{rtol} \cdot \max(|y_j|, |y_j^{(5)}|)}\right)^2}, \qquad h_{\text{next}} = 0.9 \, h \, \text{err}^{-1/5}
$$

## Step-by-Step Implementation Guide

### Step 1: Differentiate Vector Maps and Integrate Smooth Functions

Compute the Jacobian of a nonlinear map and verify adaptive quadrature on $\int_0^\pi \sin(x)\,dx = 2$.

```up
import math
import { NUM_PI, ndJacobian, scalarFn } from up.num

func main() {
    jac = ndJacobian((p: List<float>) -> List<float> => [p[0] * p[1], p[0] * p[0] + math.sin(p[1])], [2.0, 0.0])
    area = scalarFn((x: float) -> float => math.sin(x)).interval(0.0, NUM_PI).tol(1e-10).quad()
    print("J(2,0):", jac.toStr())
    print("integral sin(x) on [0, pi]:", formatFloat(area, 10))
}
```

### Step 2: Fit and Evaluate a Natural Cubic Spline

Compare linear interpolation (`xs.interp1dLinear(ys, xq)`) against $C^2$-smooth natural cubic spline interpolation (`xs.cubicSpline(ys)`) on $\sin(x)$.

```up
import math
import { NUM_PI, ndLinspace } from up.num

func main() {
    xs = ndLinspace(0.0, NUM_PI, 9)
    ys = xs.sin()
    sp = xs.cubicSpline(ys)
    xq = 1.0
    exact = math.sin(xq)
    linVal = xs.interp1dLinear(ys, xq)
    cubVal = sp.eval(xq)
    print("linear err:", formatFloat(abs(linVal - exact), 7))
    print("cubic spline err:", formatFloat(abs(cubVal - exact), 7))
}
```

### Step 3: Solve a Coupled 2D Harmonic Oscillator with Fluent `ode(...)`

Rewrite $x'' + x = 0$ as the first-order system $y_0' = y_1$, $y_1' = -y_0$ with $y(0) = [1, 0]$ (exact solution $[\cos t, -\sin t]$).

```up
import math
import { NUM_PI, ode } from up.num

func main() {
    rhs = (t: float, y: List<float>) -> List<float> => [y[1], -y[0]]
    fixed = ode(rhs, [1.0, 0.0]).span(0.0, 2.0 * NUM_PI).steps(100).solveRk4()
    adapt = ode(rhs, [1.0, 0.0]).span(0.0, 2.0 * NUM_PI).tol(rtol = 1e-7, atol = 1e-10).solveRk45()
    lastA = adapt.steps
    print("RK4 fixed end x(2pi):", formatFloat(fixed.get2(100, 0), 7))
    print("RK45 adaptive steps:", adapt.steps, "nfev:", adapt.nfev, "x(2pi):", formatFloat(adapt.y.get2(lastA, 0), 7))
}
```

### Step 4: Verify Energy Conservation

In an undamped harmonic oscillator, total mechanical energy $E(t) = \frac{1}{2}(x^2 + v^2)$ must remain constant at $0.5$. Check drift across the adaptive trajectory:

```up
import { ode } from up.num

func main() {
    sol = ode((t: float, y: List<float>) -> List<float> => [y[1], -y[0]], [1.0, 0.0])
        .span(0.0, 10.0)
        .tol(rtol = 1e-8, atol = 1e-11)
        .solveRk45()
    k = sol.steps
    xEnd = sol.y.get2(k, 0)
    vEnd = sol.y.get2(k, 1)
    energyDrift = abs(0.5 * (xEnd * xEnd + vEnd * vEnd) - 0.5)
    print("energy drift over t=[0,10]:", formatFloat(energyDrift, 10))
}
```
