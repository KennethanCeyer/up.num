# 1. NdArray Memory Layout, Strides, Broadcasting, and Advanced Indexing

`NdArray` is the core data structure in `up.num`, matching the strided C-order memory model of NumPy `ndarray` and PyTorch `Tensor`. Understanding how shapes, strides, and offsets work lets you reshape, transpose, slice, and broadcast multi-dimensional data without unnecessary copies.

## Mathematical Formulation

### Row-Major Strided Addressing

An $N$-dimensional array $A$ of shape $(d_0, d_1, \dots, d_{N-1})$ stores IEEE 754 `float64` values in a flat backing buffer $D$ paired with an element offset $o \ge 0$ and a stride tuple $(s_0, s_1, \dots, s_{N-1})$. Element $(i_0, i_1, \dots, i_{N-1})$ lives at flat index:

$$
\operatorname{addr}(i_0, i_1, \dots, i_{N-1}) = o + \sum_{k=0}^{N-1} i_k s_k
$$

For a contiguous C-order (row-major) array, the rightmost dimension advances by 1 element and every earlier stride equals the product of all trailing dimensions:

$$
s_{N-1} = 1, \qquad s_k = \prod_{j=k+1}^{N-1} d_j \quad (0 \le k < N-1)
$$

### View vs Copy Semantics

| Operation | `up.num` API | View or Copy | Complexity |
| --- | --- | --- | --- |
| Transpose 2D | `a.transpose()`, `a.transpose2D()` | Copy / Stride swap | $O(1)$ metadata or $O(N)$ contiguous |
| Axis 0 slice | `a.sliceAxis0(start, stop)` | Zero-copy view (`offset` shift) | $O(1)$ time, $O(1)$ extra memory |
| Arbitrary N-D slice with step | `a.sliceAxis(axis, start, stop, step)`, `a.sliceND(...)` | Strided copy | $O(M)$ output size |
| Contiguous reshape | `a.reshape(shape)` | View when contiguous | $O(1)$ when contiguous |
| Explicit materialization | `a.toContiguous()`, `a.flatten()` | Contiguous copy | $O(N)$ |

### Trailing-Dimension Broadcasting Rules

Given two arrays with shapes $(a_0, \dots, a_{p-1})$ and $(b_0, \dots, b_{q-1})$, align both shapes from the rightmost axis and left-pad the shorter shape with $1$s to rank $r = \max(p, q)$. Axis $k$ is compatible if and only if:

$$
a_k = b_k \quad \lor \quad a_k = 1 \quad \lor \quad b_k = 1
$$

The output shape along axis $k$ is $c_k = \max(a_k, b_k)$. Any axis where an operand had length $1$ receives effective stride $s_k^{\text{eff}} = 0$, so the same element is reused across the broadcast dimension without allocating an expanded intermediate array.

## Step-by-Step Implementation Guide

### Step 1: Create Arrays and Inspect Strides and Contiguity

Start by constructing a 2D array from a native `up` list and inspecting its shape, strides, and view offset.

```up
import { toNdArray } from up.num

func main() {
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].toNdArray()
    topRow = a.sliceAxis0(0, 1)
    bottomRow = a.sliceAxis0(1, 2)
    print("shape:", a.shape, "strides:", a.strides, "contiguous:", a.isContiguous())
    print("top offset:", topRow.offset, "bottom offset:", bottomRow.offset)
}
```

### Step 2: Apply Broadcasting Without Manual Loops

Normalize each column of a feature matrix by subtracting column means and dividing by column standard deviations. Because `colMean` has shape `[3]` and `x` has shape `[4, 3]`, trailing-dimension broadcasting aligns `[3]` to `[1, 3]` automatically.

```up
import { toNdArray } from up.num

func main() {
    x = [
        [10.0, 100.0, 1.0],
        [12.0, 110.0, 2.0],
        [14.0, 120.0, 3.0],
        [16.0, 130.0, 4.0]
    ].toNdArray()
    colMean = x.meanAxis(axis = 0)
    centered = x.sub(colMean)
    print("colMean:", colMean.toStr())
    print("centered row 0:", centered.sliceAxis0(0, 1).toStr())
}
```

### Step 3: Advanced Slicing, Boolean Masking, and Conditional Selection

Use negative indices and strides with `sliceAxis`, filter entries with boolean masks or block lambdas (`whereMask`, `filter`), and branch elementwise with `ndWhere` or `ndSelect`.

```up
import { ndArange, ndArgwhere, ndFull, ndGt, ndWhere } from up.num

func main() {
    m = ndArange(0.0, 12.0, 1.0).reshape([3, 4])
    # Reverse columns with step -1 and take every 2nd row
    revCols = m.sliceAxis(1, 3, -1, -1)
    # Boolean masking and conditional replacement
    clipped = ndWhere(ndGt(m, ndFull([3, 4], 5.0)), ndFull([3, 4], 5.0), m)
    positives = m.filter { it > 7.0 }
    coords = ndArgwhere(ndGt(m, ndFull([3, 4], 9.0)))
    print("revCols row 0:", revCols.sliceAxis0(0, 1).toStr())
    print("positives:", positives.toStr())
    print("argwhere > 9 count:", len(coords), "clipped max:", formatFloat(clipped.max(), 2))
}
```

### Step 4: Verify Broadcast and View Invariants

Verify that `ndBroadcastArrays` produces identical shapes and that `toContiguous()` preserves every value after transposition and slicing.

```up
import { ndBroadcastArrays, toNdArray } from up.num

func main() {
    col = [[1.0], [2.0], [3.0]].toNdArray()
    row = [[10.0, 20.0, 30.0]].toNdArray()
    pair = ndBroadcastArrays(col, row)
    sumGrid = pair[0].add(pair[1])
    transposed = sumGrid.transpose().toContiguous()
    print("broadcast shape:", pair[0].shape, "sumGrid[2,1]:", formatFloat(sumGrid.get2(2, 1), 1))
    print("transposed[1,2]:", formatFloat(transposed.get2(1, 2), 1))
}
```

## Further Reading

- [Guide 2: Einsum and Tensor Contractions](./02_einsum_tensor_contractions.md)
- [Guide 8: Sparse Matrices and Performance Optimization](./08_sparse_and_performance.md)
- [NumPy 1:1 Parity Matrix](../numpy_parity.md)
