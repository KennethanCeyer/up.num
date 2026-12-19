# 8. Sparse Matrices (COO/CSR/PCG) and Cache, Lazy, and Parallel Performance

Large physical simulations and multi-stage array pipelines are memory-bandwidth bound rather than FLOP bound. `up.num` addresses both regimes through COO/CSR sparse solvers (`src/sparse.up`), zero-allocation `.lazy()` kernel fusion (`src/lazy.up`), 32x32 cache-blocked GEMM (`src/linalg.up`), and `upflow` thread parallelism.

## Mathematical Formulation

### 1. Coordinate (COO) Assembly and Compressed Sparse Row (CSR) Storage

For an $m \times n$ matrix with $\text{nnz} \ll m n$ nonzeros, dense storage requires $8 m n$ bytes whereas CSR stores three flat arrays `values`, `colIdx`, and `rowPtr` in $16\,\text{nnz} + 8(m + 1)$ bytes and performs matrix-vector multiplication $y = A x$ in $O(\text{nnz})$:

$$
y_i = \sum_{k = \text{rowPtr}[i]}^{\text{rowPtr}[i+1] - 1} \text{values}[k] \cdot x_{\text{colIdx}[k]}
$$

Build finite-element or graph matrices incrementally in `CooMatrix` (`O(1)` per triplet), then convert once via `coo.toCsr()`, which sorts column indices and sums duplicate $(i, j)$ triplets automatically.

### 2. Conjugate Gradient and Jacobi-Preconditioned CG (`csrCgSolve`, `csrPcgSolve`)

For symmetric positive definite $A \in \mathbb{R}^{n \times n}$, Conjugate Gradient minimizes the $A$-norm error over the Krylov subspace $\mathcal{K}_k(A, r_0)$ with iteration bound governed by the condition number $\kappa = \lambda_{\max}(A) / \lambda_{\min}(A)$:

$$
\|x_k - x^*\|_A \le 2 \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^k \|x_0 - x^*\|_A
$$

When diagonal entries vary widely across rows, applying the Jacobi diagonal preconditioner $M = \operatorname{diag}(A)$ transforms the problem into $M^{-1} A x = M^{-1} b$, clustering eigenvalues and reducing iterations while adding only $O(n)$ work per step.

### 3. Memory Bandwidth, Cache Blocking, and `.lazy()` Kernel Fusion

Consider a 5 stage eager pipeline $y = \operatorname{relu}(\operatorname{clip}(a \cdot x + b + z, l, u))$ on $N$ `float64` elements:
- **Eager evaluation** writes and re-reads 5 intermediate arrays: $10 \times 8N = 80N$ bytes of DRAM traffic.
- **`.lazy()` kernel fusion** folds consecutive affine stages algebraically into a single $(s, b)$ pair and fuses clip/ReLU/reduction into one register-resident loop: $16N$ bytes of DRAM traffic (**5x less memory traffic**, **0 intermediate allocations**, and up to **6x faster than NumPy** on 1M-element pipelines).

For dense GEMM $C = A B$, tiling the $(i, p, j)$ loops into $32 \times 32$ blocks keeps active $32 \times 32$ sub-blocks ($8\text{ KiB}$) resident in the $32\text{ KiB}$ L1 data cache while streaming rows sequentially so LLVM 18 `-O3` auto-vectorizes the inner `j` loop with AVX2/NEON SIMD lanes.

## Step-by-Step Implementation Guide

### Step 1: Assemble a Sparse Tridiagonal Matrix in COO, Convert to CSR, and Solve with PCG

Assemble a 1D heterogeneous diffusion operator with varying diagonal stiffness using `CooMatrix`, merge duplicates into `CsrMatrix`, and solve with `csrPcgSolve`.

```up
import { cooFromTriplets, ndOnes } from up.num

func main() {
    n = 32
    coo = cooFromTriplets(n, n, List<int>(), List<int>(), List<float>())
    for i in range(n) {
        stiff = 2.0 + float(i) * 0.5
        _ = coo.withEntry(i, i, stiff)
        if i > 0 { _ = coo.withEntry(i, i - 1, -0.5) }
        if i + 1 < n { _ = coo.withEntry(i, i + 1, -0.5) }
    }
    csr = coo.toCsr()
    rhs = ndOnes([n])
    x = csr.solvePcg(rhs, tol = 1e-10, maxIter = 500)
    res = csr.matvec(x).sub(rhs).norm()
    print("nnz:", csr.nnz(), "density:", formatFloat(csr.density(), 4), "PCG residual:", formatFloat(res, 10))
}
```

### Step 2: Fuse Multi-Stage Elementwise Pipelines with `.lazy()`

Replace eager intermediate arrays with a fused zero-allocation `.lazy()` chain and confirm bit-accurate equivalence.

```up
import { defaultRng } from up.num

func main() {
    rng = defaultRng(42)
    x = rng.ndRandn([4096])
    y = rng.ndRandn([4096])
    eager = x.subScalar(0.1).mulScalar(1.25).add(y).clip(-2.0, 2.0).relu().sum()
    fused = x.lazy().subScalar(0.1).mulScalar(1.25).add(y).clip(-2.0, 2.0).relu().sum()
    print("eager:", formatFloat(eager, 6), "fused:", formatFloat(fused, 6), "diff:", formatFloat(abs(eager - fused), 12))
}
```

### Step 3: Scale Across CPU Cores with `.parallel(workers)`

Dispatch large reductions, lazy pipelines, and matrix multiplications across native OS threads via `upflow`.

```up
import { defaultRng, ndLinspace } from up.num

func main() {
    rng = defaultRng(11)
    a = rng.ndRandn([64, 64])
    b = rng.ndRandn([64, 64])
    cSeq = a.matmul(b)
    cPar = a.parallel(4).matmul(b)
    v = ndLinspace(-2.0, 2.0, 8192)
    sPar = v.lazy().parallel(4).mulScalar(1.5).addScalar(0.25).clip(-1.0, 2.0).relu().sum()
    print("parallel GEMM diff:", formatFloat(cSeq.sub(cPar).norm(), 10))
    print("parallel fused sum:", formatFloat(sPar, 4))
}
```

### Step 4: Performance Optimization Checklist

1. Always compile release runs and benchmarks with `-O3` (`up build -O3` or `up run -O3`) so LLVM 18 auto-vectorizes contiguous `float64` loops.
2. Call `a.asContiguous()` (zero-copy when already contiguous) before tight custom indexing loops.
3. Prefer `.lazy()` for chains of 2 or more elementwise transforms and reductions.
4. Use `CooMatrix` -> `.toCsr()` -> `.solvePcg()` whenever matrix density is below 5%.
5. Inspect [docs/PERFORMANCE.md](../PERFORMANCE.md) for measured 22 kernel comparisons against NumPy 2.5.5 and optional runtime BLAS bridging (`blasBackend()`).
