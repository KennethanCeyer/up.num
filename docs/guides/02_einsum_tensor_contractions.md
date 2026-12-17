# 2. Einstein Summation (`einsum`) and Tensor Contractions

Multi-linear operations such as batched matrix multiplication, bilinear attention scores, outer products, traces, and Kronecker products share a single mathematical grammar: Einstein summation. In `up.num`, `ndEinsum`, `ndTensordot`, `ndBmm`, `ndOuter`, `ndInner`, and `ndKron` mirror NumPy and PyTorch tensor contraction semantics.

## Mathematical Formulation

### Einstein Summation Convention

Given input tensors $A$ and $B$ indexed by subscript labels and an output subscript string, any index letter that appears in the inputs but is omitted from the output is summed over automatically:

$$
C_{i_1 \dots i_r} = \sum_{k_1, \dots, k_m} A_{\alpha(i, k)} B_{\beta(i, k)}
$$

Common patterns and their exact algebraic definitions:

| Pattern | Subscript | Formula | Complexity |
| --- | --- | --- | --- |
| Matrix multiplication | `"ij,jk->ik"` | $C_{ik} = \sum_j A_{ij} B_{jk}$ | $O(I J K)$ |
| Batched matmul (`ndBmm`) | `"bij,bjk->bik"` | $C_{bik} = \sum_j A_{bij} B_{bjk}$ | $O(B I J K)$ |
| Trace | `"ii->"` | $t = \sum_i A_{ii}$ | $O(N)$ |
| Frobenius inner product | `"ij,ij->"` | $s = \sum_{i,j} A_{ij} B_{ij}$ | $O(I J)$ |
| Outer product | `"i,j->ij"` | $C_{ij} = u_i v_j$ | $O(I J)$ |
| Row-wise dot product | `"ij,ij->i"` | $c_i = \sum_j A_{ij} B_{ij}$ | $O(I J)$ |

### Tensor Dot Product and Kronecker Product

For tensor contraction `ndTensordot(A, B, axes)` over the last $k$ axes of $A$ and first $k$ axes of $B$:

$$
(A \cdot_k B)_{i_1 \dots i_{p-k}, j_{k+1} \dots j_q} = \sum_{m_1, \dots, m_k} A_{i_1 \dots i_{p-k}, m_1 \dots m_k} B_{m_1 \dots m_k, j_{k+1} \dots j_q}
$$

The Kronecker product $A \otimes B$ of an $m \times n$ matrix $A$ and a $p \times q$ matrix $B$ forms the $(mp) \times (nq)$ block matrix:

$$
(A \otimes B)_{p r + u,\; q c + v} = A_{r, c} B_{u, v}
$$

## Step-by-Step Implementation Guide

### Step 1: Express Matrix Products, Traces, and Batch Contractions with `ndEinsum`

Use explicit subscript strings so dimension roles remain self-documenting and immune to axis-ordering mistakes.

```up
import { ndEinsum, toNdArray } from up.num

func main() {
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].toNdArray()
    b = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].toNdArray()
    c = ndEinsum("ij,jk->ik", a, b)
    sq = [[2.0, 1.0], [3.0, 5.0]].toNdArray()
    tr = ndEinsum("ii->", sq, sq)
    frobSq = ndEinsum("ij,ij->", sq, sq)
    print("c:", c.toStr())
    print("trace:", formatFloat(tr.get1(0), 2), "frob^2:", formatFloat(frobSq.get1(0), 2))
}
```

### Step 2: Batched Matrix Multiplication (`ndBmm`) for Mini-Batches and Attention

When contracting 3D tensors of shape `[B, M, K]` and `[B, K, N]`, `ndBmm` dispatches directly to the cache-blocked GEMM kernel per batch slice, matching PyTorch `torch.bmm`.

```up
import { ndArange, ndBmm, ndEinsum } from up.num

func main() {
    # 2 attention heads, 3 tokens, 4 features per head
    q = ndArange(1.0, 25.0, 1.0).reshape([2, 3, 4])
    kT = ndArange(1.0, 25.0, 1.0).reshape([2, 4, 3])
    scores = ndBmm(q, kT)
    eScores = ndEinsum("bij,bjk->bik", q, kT)
    diff = scores.sub(eScores).norm()
    print("scores shape:", scores.shape, "max diff vs einsum:", formatFloat(diff, 8))
}
```

### Step 3: General Tensor Contractions (`ndTensordot`) and Kronecker Products

Build a 2D discrete Laplacian $L_{2D} = I_n \otimes L_{1D} + L_{1D} \otimes I_n$ cleanly using `ndKron`, and contract multi-index tensors with `ndTensordot`.

```up
import { ndArange, ndEye, ndTensordot, toNdArray } from up.num

func main() {
    l1d = [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]].toNdArray()
    id3 = ndEye(3)
    l2d = id3.kron(l1d).add(l1d.kron(id3))

    tA = ndArange(1.0, 9.0, 1.0).reshape([2, 2, 2])
    tB = ndArange(1.0, 9.0, 1.0).reshape([2, 2, 2])
    contracted = ndTensordot(tA, tB, 2)
    print("L2D shape:", l2d.shape, "L2D[4,4]:", formatFloat(l2d.get2(4, 4), 1))
    print("tensordot shape:", contracted.shape, "values:", contracted.toStr())
}
```

### Step 4: Verify Algebraic Identities

Check the mixed-product identity $(A \otimes B)(C \otimes D) = (AC) \otimes (BD)$ and trace multiplicativity $\operatorname{tr}(A \otimes B) = \operatorname{tr}(A)\operatorname{tr}(B)$.

```up
import { linalgTrace, toNdArray } from up.num

func main() {
    a = [[1.0, 2.0], [3.0, 4.0]].toNdArray()
    b = [[0.0, 5.0], [6.0, 7.0]].toNdArray()
    c = [[2.0, 1.0], [1.0, 3.0]].toNdArray()
    d = [[4.0, 0.0], [1.0, 2.0]].toNdArray()
    lhs = a.kron(b).matmul(c.kron(d))
    rhs = a.matmul(c).kron(b.matmul(d))
    err = lhs.sub(rhs).norm()
    trErr = abs(linalgTrace(a.kron(b)) - linalgTrace(a) * linalgTrace(b))
    print("mixed-product err:", formatFloat(err, 10), "trace err:", formatFloat(trErr, 10))
}
```

## Numerical & Performance Notes

- For dense 2D products (`ij,jk->ik`), prefer `a.matmul(b)` or `a.parallel(workers).matmul(b)` over `ndEinsum` to engage 32x32 cache blocking and optional runtime BLAS acceleration.
- Use `ndMultiDot([A, B, C])` when multiplying a chain of rectangular matrices to minimize intermediate matrix dimensions.
