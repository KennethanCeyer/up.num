# 3. Linear Algebra Decompositions and Conditioning

Matrix factorizations turn linear systems, least-squares regression, spectral analysis, and low-rank compression into numerically stable building blocks. `up.num` provides LU, Cholesky, triangular solves, Householder QR, Householder tridiagonal `eigh`, and thin SVD in `src/linalg.up`.

## Mathematical Formulation

### 1. LU Factorization with Partial Pivoting (`luDecomp`, `linalgSolve`)

For a nonsingular square matrix $A \in \mathbb{R}^{n \times n}$, partial pivoting selects the largest magnitude pivot in each column to prevent catastrophic cancellation:

$$
P A = L U
$$

where $P$ is a permutation matrix, $L$ is unit lower triangular, and $U$ is upper triangular. Solving $A x = b$ takes $O(\frac{2}{3} n^3)$ for factorization plus $O(2 n^2)$ for forward and backward substitution.

### 2. Cholesky Factorization (`cholesky`, `choleskySolve`)

When $A$ is symmetric positive definite ($A = A^T$, $x^T A x > 0$ for all $x \neq 0$), Cholesky factors $A = L L^T$ in half the cost of LU ($O(\frac{1}{3} n^3)$) with no pivoting needed:

$$
L_{jj} = \sqrt{A_{jj} - \sum_{k=0}^{j-1} L_{jk}^2}, \qquad L_{ij} = \frac{1}{L_{jj}} \left(A_{ij} - \sum_{k=0}^{j-1} L_{ik} L_{jk}\right) \quad (i > j)
$$

Reusing $L$ with `choleskySolve(L, b)` solves each new right-hand side in $O(n^2)$ time.

### 3. Householder QR and Least Squares (`qrDecomp`, `linalgLstsq`)

For overdetermined systems $A \in \mathbb{R}^{m \times n}$ ($m \ge n$), forming normal equations $A^T A x = A^T b$ squares the condition number from $\kappa(A)$ to $\kappa(A)^2$. Instead, `qrDecomp` applies orthogonal Householder reflectors $H_k = I - 2 v_k v_k^T / \|v_k\|_2^2$ so $A = Q R$ with $Q^T Q = I_n$ and solves the upper triangular system:

$$
R x = Q^T b
$$

### 4. Symmetric Eigendecomposition (`eigh`) and Thin SVD (`svd`)

For symmetric $A = A^T$, `eigh` reduces $A$ to symmetric tridiagonal form $T = Q_1^T A Q_1$ via Householder reflections (`TRED2`) and diagonalizes $T$ via implicit Wilkinson-shifted QL iterations (`TQL2`) in $O(n^3)$:

$$
A = Q \Lambda Q^T, \qquad \lambda_1 \le \lambda_2 \le \dots \le \lambda_n
$$

For general rectangular $A \in \mathbb{R}^{m \times n}$, thin SVD decomposes $A = U \Sigma V^T$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$. The spectral 2-norm condition number quantifies sensitivity to perturbations:

$$
\kappa_2(A) = \frac{\sigma_1}{\sigma_{\min(m, n)}}
$$

| Decomposition | Function | Complexity | Best Use Case |
| --- | --- | --- | --- |
| LU (partial pivoting) | `a.lu()`, `a.solve(b)` | $O(\frac{2}{3} n^3)$ | General square linear systems $Ax = b$ |
| Cholesky + Solve | `a.cholesky()`, `l.choleskySolve(b)` | $O(\frac{1}{3} n^3) + O(n^2)$ | SPD covariance matrices, Gaussian processes |
| Triangular Solve | `solveTriangular(T, b, lower)` | $O(n^2)$ | Forward/backward substitution |
| Householder QR | `a.qr()`, `a.lstsq(b)` | $O(2 m n^2)$ | Stable linear regression, orthonormal basis |
| Householder + QL `eigh` | `a.eigh()` | $O(n^3)$ | PCA, symmetric Hessians, vibration modes |
| Thin SVD | `a.svd()`, `a.pinv()`, `a.cond()` | $O(m n^2)$ | Low-rank approximation, rank deficiency, conditioning |

## Step-by-Step Implementation Guide

### Step 1: Solve an SPD System via Cholesky and Compare Against LU

Factor once with `a.cholesky()` and solve multiple right-hand sides in $O(n^2)$ with `l.choleskySolve(b)`.

```up
import { ndMatvec, toNdArray } from up.num

func main() {
    a = [[9.0, 3.0, 1.0], [3.0, 8.0, 2.0], [1.0, 2.0, 7.0]].toNdArray()
    b1 = [13.0, 13.0, 10.0].toNdArray()
    b2 = [1.0, 0.0, 0.0].toNdArray()

    l = a.cholesky()
    x1 = l.choleskySolve(b1)
    x2 = l.choleskySolve(b2)
    xLu = a.solve(b1)
    print("x1:", x1.toStr(), "diff vs LU:", formatFloat(x1.sub(xLu).norm(), 10))
    print("residual b2:", formatFloat(ndMatvec(a, x2).sub(b2).norm(), 10))
}
```

### Step 2: Fit Overdetermined Data Safely with Householder QR Least Squares

Fit a quadratic trend $y \approx c_0 + c_1 t + c_2 t^2$ without squaring the condition number.

```up
import { ndEye, ndLinspace, toNdArray } from up.num

func main() {
    xs = ndLinspace(0.0, 2.0, 5)
    # Design matrix [1, x, x^2]
    v = [
        [1.0, 0.0, 0.0],
        [1.0, 0.5, 0.25],
        [1.0, 1.0, 1.0],
        [1.0, 1.5, 2.25],
        [1.0, 2.0, 4.0]
    ].toNdArray()
    y = [1.0, 2.25, 4.0, 6.25, 9.0].toNdArray() # exact: 1 + 2x + x^2
    coef = v.lstsq(y)
    qr = v.qr()
    orthErr = qr.q.transpose().matmul(qr.q).sub(ndEye(5)).norm()
    print("coeffs:", coef.toStr(), "Q orthogonality err:", formatFloat(orthErr, 10))
}
```

### Step 3: Spectral Analysis with `eigh`, Thin `svd`, and Condition Number Diagnostics

Compute symmetric eigenvalues and thin SVD, check the numerical rank, and measure $\kappa_2(A)$.

```up
import { ndDiag, toNdArray } from up.num

func main() {
    sym = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]].toNdArray()
    eig = sym.eigh()
    sv = sym.svd()
    rebuilt = sv.u.matmul(ndDiag(sv.s.data)).matmul(sv.vt)
    print("eigenvalues (asc):", eig.values.toStr())
    print("singular values (desc):", sv.s.toStr())
    print("rank:", sym.rank(1e-10), "cond:", formatFloat(sym.cond(), 4))
    print("SVD reconstruction err:", formatFloat(sym.sub(rebuilt).norm(), 10))
}
```

### Step 4: Stability Rule of Thumb

- Prefer `a.solve(b)` over `a.inv().matmul(b)`: direct LU solve runs ~3x faster and avoids extra rounding error.
- When `a.cond() > 1e10`, switch from direct solves to `a.pinv(rcond = 1e-10)` or ridge regularization $(A^T A + \lambda I) x = A^T b$.
