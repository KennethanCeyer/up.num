# up.num API Reference

Complete API reference for `up.num` covering 254 exported symbols across 9 modules.

## Modules

| Module | Source | Symbols | Description |
| --- | --- | ---: | --- |
| [Package Entry Point](#mod) | `src/mod.up` | 1 | Unified module re-exporting every up.num subsystem and package version metadata. |
| [NdArray and Shape Ops](#ndarray) | `src/ndarray.up` | 53 | Strided row-major float64 arrays, views, broadcasting, slicing, reshaping, concatenation, and masking. |
| [Elementwise Ops and Statistics](#ops) | `src/ops.up` | 82 | Broadcasting arithmetic, transcendental ufuncs, activations, comparisons, axis reductions, quantiles, and histograms. |
| [Linear Algebra](#linalg) | `src/linalg.up` | 36 | Cache-blocked and multi-threaded GEMM, batched matmul, LU, Cholesky, QR, Jacobi eigendecomposition, SVD, and solvers. |
| [FFT and Spectral Analysis](#fft) | `src/fft.up` | 29 | Radix-2 Cooley-Tukey FFT, inverse FFT, real half-spectrum transforms, frequency grids, and 1D convolution. |
| [Random Number Generation](#random) | `src/random.up` | 16 | Deterministic Xoshiro256** generator with uniform, normal, exponential, Bernoulli, Poisson, Gamma, and Beta samplers. |
| [Calculus and ODE Solvers](#calculus) | `src/calculus.up` | 22 | Polynomial fitting, discrete gradients, trapezoidal and adaptive Simpson quadrature, RK4 ODE integration, root finding, and optimization. |
| [Sparse Matrices](#sparse) | `src/sparse.up` | 9 | Compressed Sparse Row (CSR) storage, sparse matrix-vector products, exact transpose, and Conjugate Gradient solver. |
| [NumPy and CSV I/O](#io) | `src/io.up` | 6 | Binary NumPy .npy (v1.0/v2.0, <f8 and <f4) encoder/decoder and 2D CSV reader/writer. |

<a id="mod"></a>
## Package Entry Point

Unified module re-exporting every up.num subsystem and package version metadata.

### `upNumVersion`

```up
func upNumVersion() -> str
```

Return the current semantic version string of the up.num package.

Returns: Package version string (for example "0.1.0").

```up
ver = upNumVersion()
```

<a id="ndarray"></a>
## NdArray and Shape Ops

Strided row-major float64 arrays, views, broadcasting, slicing, reshaping, concatenation, and masking.

### `ndComputeStrides`

```up
func ndComputeStrides(shape: List<int>) -> List<int>
```

Compute contiguous C-order (row-major) strides for a given shape.

Parameters:
- `shape`: Dimension sizes from outermost to innermost axis.

Returns: Stride list matching the length of shape.

### `ndComputeSize`

```up
func ndComputeSize(shape: List<int>) -> int
```

Compute the total element count represented by a shape tuple.

Parameters:
- `shape`: Dimension sizes (every axis must be >= 0).

Returns: Product of all axis sizes (1 for an empty 0D shape).

### `ndBroadcastShape`

```up
func ndBroadcastShape(a: List<int>, b: List<int>) -> List<int>
```

Resolve the NumPy-compatible broadcasted output shape for two input shapes.

Parameters:
- `a`: First input shape.
- `b`: Second input shape.

Returns: Broadcasted shape, or throws an Error when dimensions are incompatible.

### `ndShapesEqual`

```up
func ndShapesEqual(a: List<int>, b: List<int>) -> bool
```

Compare two shape lists for exact rank and dimension equality.

Parameters:
- `a`: First shape.
- `b`: Second shape.

Returns: True when both shapes have the same length and matching dimensions.

### `NdArray`

```up
class NdArray
```

Strided row-major N-dimensional IEEE 754 float64 array container.

Fields:
- `shape: List<int>`
- `strides: List<int>`
- `data: List<float>`
- `offset: int`
- `size: int`

### `NdArray.init`

```up
func NdArray.init(shape: List<int>, data: List<float>) -> NdArray
```

Construct an NdArray from a shape and backing float64 data buffer.

Parameters:
- `shape`: Axis dimensions.
- `data`: Flat row-major backing List<float>.

### `NdArray.ndim`

```up
func NdArray.ndim() -> int
```

Return the number of dimensions (rank) of this array.

Returns: Axis count.

### `NdArray.rows`

```up
func NdArray.rows() -> int
```

Return the size of axis 0 (row count for 2D matrices).

Returns: First dimension length, or 0 for 0D arrays.

### `NdArray.cols`

```up
func NdArray.cols() -> int
```

Return the size of axis 1 (column count for 2D matrices).

Returns: Second dimension length, or 1 for 1D arrays.

### `NdArray.flatIndex`

```up
func NdArray.flatIndex(indices: List<int>) -> int
```

Translate a multi-axis index list (supporting negative indices) into a flat backing offset.

Parameters:
- `indices`: Per-axis integer coordinates matching ndim().

Returns: Flat index into this.data.

### `NdArray.at`

```up
func NdArray.at(indices: List<int>) -> float
```

Read the element at the given multi-axis index.

Parameters:
- `indices`: Per-axis integer coordinates.

Returns: Float64 element value.

### `NdArray.set`

```up
func NdArray.set(indices: List<int>, v: float) -> nil
```

Write a value at the given multi-axis index.

Parameters:
- `indices`: Per-axis integer coordinates.
- `v`: Replacement float64 value.

Returns: Nil.

### `NdArray.get1`

```up
func NdArray.get1(i: int) -> float
```

Fast 1D indexed read supporting negative wrap-around indices.

Parameters:
- `i`: Element index along axis 0.

Returns: Float64 element value.

### `NdArray.set1`

```up
func NdArray.set1(i: int, v: float) -> nil
```

Fast 1D indexed write supporting negative wrap-around indices.

Parameters:
- `i`: Element index along axis 0.
- `v`: Replacement float64 value.

Returns: Nil.

### `NdArray.get2`

```up
func NdArray.get2(r: int, c: int) -> float
```

Fast 2D indexed read at row r and column c.

Parameters:
- `r`: Row index.
- `c`: Column index.

Returns: Float64 element value.

### `NdArray.set2`

```up
func NdArray.set2(r: int, c: int, v: float) -> nil
```

Fast 2D indexed write at row r and column c.

Parameters:
- `r`: Row index.
- `c`: Column index.
- `v`: Replacement float64 value.

Returns: Nil.

### `NdArray.isContiguous`

```up
func NdArray.isContiguous() -> bool
```

Report whether this array has zero offset and tightly packed C-order strides.

Returns: True if contiguous in row-major order.

### `NdArray.asContiguous`

```up
func NdArray.asContiguous() -> NdArray
```

Return this array directly when already contiguous, or materialize a contiguous copy otherwise.

Returns: Contiguous row-major NdArray without unnecessary cloning.

### `NdArray.toContiguous`

```up
func NdArray.toContiguous() -> NdArray
```

Return a contiguous row-major NdArray copy with zero offset.

Returns: Contiguous NdArray preserving shape and element values.

### `NdArray.clone`

```up
func NdArray.clone() -> NdArray
```

Deep-copy the array shape, strides, offset, and backing data buffer.

Returns: Independent NdArray clone.

### `NdArray.reshape`

```up
func NdArray.reshape(newShape: List<int>) -> NdArray
```

Return an array with the same elements arranged in newShape (supporting one -1 inferred axis).

Parameters:
- `newShape`: Target shape list with matching total element count.

Returns: Reshaped contiguous NdArray.

### `NdArray.flatten`

```up
func NdArray.flatten() -> NdArray
```

Collapse all dimensions into a contiguous 1D array of shape [size].

Returns: 1D NdArray.

### `NdArray.squeeze`

```up
func NdArray.squeeze() -> NdArray
```

Remove all axes of length 1 (retaining [1] if all axes had length 1).

Returns: Squeezed NdArray.

### `NdArray.unsqueeze`

```up
func NdArray.unsqueeze(axis: int) -> NdArray
```

Insert a new axis of length 1 at the given position (supports negative axes).

Parameters:
- `axis`: Insertion axis index in [-(ndim + 1), ndim].

Returns: Expanded NdArray.

### `NdArray.transpose2D`

```up
func NdArray.transpose2D() -> NdArray
```

Transpose a 2D matrix by swapping rows and columns.

Returns: Transposed 2D NdArray of shape [cols, rows].

### `NdArray.T`

```up
func NdArray.T() -> NdArray
```

Reverse all axes of this array (matrix transpose for 2D arrays).

Returns: Transposed NdArray.

### `NdArray.permute`

```up
func NdArray.permute(axes: List<int>) -> NdArray
```

Reorder array axes according to the given permutation list.

Parameters:
- `axes`: Axis permutation of length ndim().

Returns: Contiguous NdArray with permuted axes.

### `NdArray.sliceAxis0`

```up
func NdArray.sliceAxis0(start: int, stop: int) -> NdArray
```

Slice a contiguous subrange [start, stop) along axis 0 (supports negative indices).

Parameters:
- `start`: Inclusive start index along axis 0.
- `stop`: Exclusive stop index along axis 0.

Returns: Contiguous sliced NdArray.

### `NdArray.diag`

```up
func NdArray.diag() -> NdArray
```

Extract the main diagonal from a 2D matrix, or construct a diagonal 2D matrix from a 1D vector.

Returns: 1D diagonal vector or 2D diagonal matrix.

### `NdArray.trace`

```up
func NdArray.trace() -> float
```

Sum the elements along the main diagonal of a 2D matrix.

Returns: Scalar trace value.

### `NdArray.toStr`

```up
func NdArray.toStr() -> str
```

Format a compact human-readable summary showing shape and up to 12 elements.

Returns: Formatted string representation.

### `ndZeros`

```up
func ndZeros(shape: List<int>) -> NdArray
```

Allocate an NdArray filled with 0.0 of the given shape.

Parameters:
- `shape`: Output array dimensions.

Returns: Zero-initialized NdArray.

```up
z = ndZeros([3, 4])
```

### `ndOnes`

```up
func ndOnes(shape: List<int>) -> NdArray
```

Allocate an NdArray filled with 1.0 of the given shape.

Parameters:
- `shape`: Output array dimensions.

Returns: Ones-initialized NdArray.

### `ndFull`

```up
func ndFull(shape: List<int>, val: float) -> NdArray
```

Allocate an NdArray filled with a constant scalar value.

Parameters:
- `shape`: Output array dimensions.
- `val`: Constant fill value.

Returns: Filled NdArray.

### `ndArange`

```up
func ndArange(start: float, stop: float, step: float) -> NdArray
```

Create a 1D NdArray of evenly spaced values within the half-open interval [start, stop).

Parameters:
- `start`: Start value (inclusive).
- `stop`: Stop value (exclusive).
- `step`: Nonzero increment between consecutive samples.

Returns: 1D NdArray sequence.

### `ndLinspace`

```up
func ndLinspace(start: float, stop: float, n: int) -> NdArray
```

Create a 1D NdArray of n linearly spaced samples over the closed interval [start, stop].

Parameters:
- `start`: Start endpoint.
- `stop`: End endpoint (included when n > 1).
- `n`: Number of samples.

Returns: 1D NdArray of length max(0, n).

```up
t = ndLinspace(0.0, 1.0, 101)
```

### `ndLogspace`

```up
func ndLogspace(start: float, stop: float, n: int, base: float) -> NdArray
```

Create a 1D NdArray of n logarithmically spaced values from base^start to base^stop.

Parameters:
- `start`: Starting exponent.
- `stop`: Ending exponent.
- `n`: Number of samples.
- `base`: Logarithm base (commonly 10.0 or 2.0).

Returns: 1D NdArray of length n.

### `ndEye`

```up
func ndEye(n: int) -> NdArray
```

Create an n x n identity matrix with 1.0 on the main diagonal and 0.0 elsewhere.

Parameters:
- `n`: Matrix dimension.

Returns: 2D identity NdArray of shape [n, n].

### `ndDiag`

```up
func ndDiag(vals: List<float>) -> NdArray
```

Create a square diagonal matrix from a list of diagonal entries.

Parameters:
- `vals`: Diagonal entries of length n.

Returns: 2D diagonal NdArray of shape [n, n].

### `ndVec`

```up
func ndVec(vals: List<float>) -> NdArray
```

Create a 1D NdArray vector from a List<float>.

Parameters:
- `vals`: Element values.

Returns: 1D NdArray of shape [len(vals)].

### `ndMat`

```up
func ndMat(rows: int, cols: int, vals: List<float>) -> NdArray
```

Create a 2D NdArray matrix from explicit dimensions and row-major flat values.

Parameters:
- `rows`: Number of rows.
- `cols`: Number of columns.
- `vals`: Flat row-major data of length rows * cols.

Returns: 2D NdArray of shape [rows, cols].

### `ndFrom2D`

```up
func ndFrom2D(rows: List<List<float>>) -> NdArray
```

Create a 2D NdArray from a rectangular nested list of rows.

Parameters:
- `rows`: Nested list where every inner list has identical length.

Returns: 2D NdArray of shape [len(rows), len(rows[0])].

### `ndBroadcastTo`

```up
func ndBroadcastTo(a: NdArray, targetShape: List<int>) -> NdArray
```

Broadcast an NdArray to targetShape following NumPy trailing-dimension rules.

Parameters:
- `a`: Source NdArray.
- `targetShape`: Destination shape compatible with a.shape.

Returns: Contiguous NdArray of shape targetShape.

### `ndConcat`

```up
func ndConcat(arrays: List<NdArray>, axis: int) -> NdArray
```

Concatenate a list of NdArrays along an existing axis.

Parameters:
- `arrays`: Non-empty list of NdArrays matching in all dimensions except axis.
- `axis`: Concatenation axis (supports negative indexing).

Returns: Concatenated NdArray.

### `ndStack`

```up
func ndStack(arrays: List<NdArray>) -> NdArray
```

Stack a list of equal-shape NdArrays along a new leading axis 0.

Parameters:
- `arrays`: Non-empty list of equal-shape NdArrays.

Returns: Stacked NdArray with rank + 1.

### `ndVstack`

```up
func ndVstack(a: NdArray, b: NdArray) -> NdArray
```

Vertically stack two arrays along axis 0.

Parameters:
- `a`: Top array.
- `b`: Bottom array.

Returns: Concatenated NdArray along axis 0.

### `ndHstack`

```up
func ndHstack(a: NdArray, b: NdArray) -> NdArray
```

Horizontally stack two arrays (axis 0 for 1D vectors, axis 1 for 2D+ arrays).

Parameters:
- `a`: Left array.
- `b`: Right array.

Returns: Horizontally concatenated NdArray.

### `ndTake`

```up
func ndTake(a: NdArray, indices: List<int>) -> NdArray
```

Gather elements from a flattened array by integer index list (supporting negative indices).

Parameters:
- `a`: Source NdArray.
- `indices`: Flat element positions to gather.

Returns: 1D NdArray of gathered values.

### `ndTile`

```up
func ndTile(a: NdArray, reps: int) -> NdArray
```

Repeat an array reps times along axis 0.

Parameters:
- `a`: Source NdArray.
- `reps`: Number of repetitions.

Returns: Tiled NdArray with shape[0] multiplied by reps.

### `ndPad1D`

```up
func ndPad1D(a: NdArray, padBefore: int, padAfter: int, val: float) -> NdArray
```

Pad a 1D flattened array with a constant value before and after its elements.

Parameters:
- `a`: Input NdArray (flattened).
- `padBefore`: Number of leading pad elements.
- `padAfter`: Number of trailing pad elements.
- `val`: Constant padding value.

Returns: Padded 1D NdArray.

### `ndWhere`

```up
func ndWhere(cond: NdArray, a: NdArray, b: NdArray) -> NdArray
```

Elementwise conditional selection returning a where cond != 0.0 and b otherwise, with broadcasting.

Parameters:
- `cond`: Condition mask NdArray (nonzero is true).
- `a`: Values selected where cond != 0.0.
- `b`: Values selected where cond == 0.0.

Returns: Broadcasted NdArray containing selected values.

### `ndPad2D`

```up
func ndPad2D(a: NdArray, padTop: int, padBottom: int, padLeft: int, padRight: int, val: float) -> NdArray
```

Pad a 2D matrix with a constant value along top, bottom, left, and right borders.

Parameters:
- `a`: Input 2D NdArray of shape [rows, cols].
- `padTop`: Number of rows added above.
- `padBottom`: Number of rows added below.
- `padLeft`: Number of columns added on the left.
- `padRight`: Number of columns added on the right.
- `val`: Constant fill value for padded cells.

Returns: Padded 2D NdArray of shape [rows + padTop + padBottom, cols + padLeft + padRight].

```up
padded = ndPad2D(ndOnes([2, 2]), 1, 1, 1, 1, 0.0)
```

### `ndMaskSelect`

```up
func ndMaskSelect(a: NdArray, mask: NdArray) -> NdArray
```

Extract elements from a where the corresponding mask entry is nonzero, returning a 1D NdArray.

Parameters:
- `a`: Source NdArray.
- `mask`: Boolean mask NdArray (same total size as a; nonzero selects the element).

Returns: 1D NdArray containing the selected elements in row-major order.

```up
x = ndVec([-2.0, 4.5, 0.0, 9.1])
positives = ndMaskSelect(x, ndGt(x, ndFull(x.shape, 0.0)))
```

<a id="ops"></a>
## Elementwise Ops and Statistics

Broadcasting arithmetic, transcendental ufuncs, activations, comparisons, axis reductions, quantiles, and histograms.

### `ndRowBroadcastPair`

```up
func ndRowBroadcastPair(mat: NdArray, row: NdArray, op: int, flip: bool) -> NdArray
```

Apply a binary arithmetic operation between a contiguous 2D matrix [m, n] and a 1D row vector [n].

Parameters:
- `mat`: Contiguous 2D NdArray of shape [m, n].
- `row`: Contiguous 1D or [1, n] NdArray of length n.
- `op`: Operation code: 0 add, 1 sub, 2 mul, 3 div, 4 pow.
- `flip`: When true, computes row op mat instead of mat op row.

Returns: Result NdArray of shape [m, n].

### `ndFastPair`

```up
func ndFastPair(a: NdArray, b: NdArray, op: int) -> NdArray
```

Dispatch a binary arithmetic operation across matching contiguous or broadcasted NdArrays.

Parameters:
- `a`: Left operand NdArray.
- `b`: Right operand NdArray.
- `op`: Operation code: 0 add, 1 sub, 2 mul, 3 div, 4 pow.

Returns: Elementwise result NdArray with broadcasted shape.

### `ndAdd`

```up
func ndAdd(a: NdArray, b: NdArray) -> NdArray
```

Elementwise addition a + b with NumPy broadcasting.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Sum NdArray.

### `ndSub`

```up
func ndSub(a: NdArray, b: NdArray) -> NdArray
```

Elementwise subtraction a - b with NumPy broadcasting.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Difference NdArray.

### `ndMul`

```up
func ndMul(a: NdArray, b: NdArray) -> NdArray
```

Elementwise multiplication a * b with NumPy broadcasting.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Product NdArray.

### `ndDiv`

```up
func ndDiv(a: NdArray, b: NdArray) -> NdArray
```

Elementwise division a / b with NumPy broadcasting.

Parameters:
- `a`: Numerator array.
- `b`: Denominator array.

Returns: Quotient NdArray.

### `ndPow`

```up
func ndPow(a: NdArray, b: NdArray) -> NdArray
```

Elementwise exponentiation a^b with NumPy broadcasting.

Parameters:
- `a`: Base array.
- `b`: Exponent array.

Returns: Power NdArray.

### `ndAddScalar`

```up
func ndAddScalar(a: NdArray, s: float) -> NdArray
```

Add a scalar constant to every element of an NdArray.

Parameters:
- `a`: Input NdArray.
- `s`: Scalar addend.

Returns: Shifted NdArray.

### `ndSubScalar`

```up
func ndSubScalar(a: NdArray, s: float) -> NdArray
```

Subtract a scalar constant from every element of an NdArray.

Parameters:
- `a`: Input NdArray.
- `s`: Scalar subtrahend.

Returns: Shifted NdArray.

### `ndMulScalar`

```up
func ndMulScalar(a: NdArray, s: float) -> NdArray
```

Multiply every element of an NdArray by a scalar factor.

Parameters:
- `a`: Input NdArray.
- `s`: Scalar multiplier.

Returns: Scaled NdArray.

### `ndDivScalar`

```up
func ndDivScalar(a: NdArray, s: float) -> NdArray
```

Divide every element of an NdArray by a scalar divisor.

Parameters:
- `a`: Input NdArray.
- `s`: Nonzero scalar divisor.

Returns: Scaled NdArray.

### `ndPowScalar`

```up
func ndPowScalar(a: NdArray, p: float) -> NdArray
```

Raise every element of an NdArray to a scalar power p.

Parameters:
- `a`: Base NdArray.
- `p`: Scalar exponent.

Returns: Elementwise power NdArray.

### `ndFma`

```up
func ndFma(a: NdArray, b: NdArray, c: NdArray) -> NdArray
```

Compute fused elementwise multiply-add a * b + c with 3-way broadcasting.

Parameters:
- `a`: First multiplicand.
- `b`: Second multiplicand.
- `c`: Addend array.

Returns: Broadcasted NdArray containing a * b + c.

### `ndNeg`

```up
func ndNeg(a: NdArray) -> NdArray
```

Negate every element of an NdArray (-a).

Parameters:
- `a`: Input NdArray.

Returns: Negated NdArray.

### `ndAbs`

```up
func ndAbs(a: NdArray) -> NdArray
```

Compute the elementwise absolute value |a|.

Parameters:
- `a`: Input NdArray.

Returns: Non-negative NdArray.

### `ndClip`

```up
func ndClip(a: NdArray, lo: float, hi: float) -> NdArray
```

Clamp every element of an NdArray into the closed interval [lo, hi].

Parameters:
- `a`: Input NdArray.
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.

Returns: Clamped NdArray.

### `ndExp`

```up
func ndExp(a: NdArray) -> NdArray
```

Compute elementwise natural exponential e^x.

Parameters:
- `a`: Input NdArray.

Returns: Exponential NdArray.

### `ndLog`

```up
func ndLog(a: NdArray) -> NdArray
```

Compute elementwise natural logarithm ln(x).

Parameters:
- `a`: Input NdArray of positive values.

Returns: Logarithm NdArray.

### `ndLog2`

```up
func ndLog2(a: NdArray) -> NdArray
```

Compute elementwise base-2 logarithm log2(x).

Parameters:
- `a`: Input NdArray of positive values.

Returns: Base-2 logarithm NdArray.

### `ndLog10`

```up
func ndLog10(a: NdArray) -> NdArray
```

Compute elementwise base-10 logarithm log10(x).

Parameters:
- `a`: Input NdArray of positive values.

Returns: Base-10 logarithm NdArray.

### `ndSqrt`

```up
func ndSqrt(a: NdArray) -> NdArray
```

Compute elementwise square root sqrt(x).

Parameters:
- `a`: Input NdArray of non-negative values.

Returns: Square root NdArray.

### `ndSin`

```up
func ndSin(a: NdArray) -> NdArray
```

Compute elementwise sine sin(x) for angles in radians.

Parameters:
- `a`: Input NdArray of radian angles.

Returns: Sine NdArray.

### `ndCos`

```up
func ndCos(a: NdArray) -> NdArray
```

Compute elementwise cosine cos(x) for angles in radians.

Parameters:
- `a`: Input NdArray of radian angles.

Returns: Cosine NdArray.

### `ndTan`

```up
func ndTan(a: NdArray) -> NdArray
```

Compute elementwise tangent tan(x) for angles in radians.

Parameters:
- `a`: Input NdArray of radian angles.

Returns: Tangent NdArray.

### `ndTanh`

```up
func ndTanh(a: NdArray) -> NdArray
```

Compute elementwise hyperbolic tangent tanh(x) with overflow clamping at +/- 20.

Parameters:
- `a`: Input NdArray.

Returns: Hyperbolic tangent NdArray in [-1.0, 1.0].

### `ndSinh`

```up
func ndSinh(a: NdArray) -> NdArray
```

Compute elementwise hyperbolic sine sinh(x).

Parameters:
- `a`: Input NdArray.

Returns: Hyperbolic sine NdArray.

### `ndCosh`

```up
func ndCosh(a: NdArray) -> NdArray
```

Compute elementwise hyperbolic cosine cosh(x).

Parameters:
- `a`: Input NdArray.

Returns: Hyperbolic cosine NdArray.

### `ndErfScalar`

```up
func ndErfScalar(x: float) -> float
```

Approximate the scalar Gauss error function erf(x) using Abramowitz and Stegun 7.1.26.

Parameters:
- `x`: Scalar input.

Returns: Approximate erf(x) with maximum absolute error under 1.5e-7.

### `ndErf`

```up
func ndErf(a: NdArray) -> NdArray
```

Compute the elementwise Gauss error function erf(x).

Parameters:
- `a`: Input NdArray.

Returns: Error function NdArray in [-1.0, 1.0].

### `ndSigmoid`

```up
func ndSigmoid(a: NdArray) -> NdArray
```

Compute the numerically stable logistic sigmoid 1 / (1 + exp(-x)).

Parameters:
- `a`: Input NdArray.

Returns: Probability NdArray in (0.0, 1.0).

### `ndRelu`

```up
func ndRelu(a: NdArray) -> NdArray
```

Compute elementwise rectified linear activation max(0.0, x).

Parameters:
- `a`: Input NdArray.

Returns: Non-negative NdArray.

### `ndSoftplus`

```up
func ndSoftplus(a: NdArray) -> NdArray
```

Compute numerically stable elementwise softplus ln(1 + exp(x)).

Parameters:
- `a`: Input NdArray.

Returns: Softplus NdArray.

### `ndFloor`

```up
func ndFloor(a: NdArray) -> NdArray
```

Compute elementwise floor (largest integer <= x).

Parameters:
- `a`: Input NdArray.

Returns: Floored NdArray.

### `ndCeil`

```up
func ndCeil(a: NdArray) -> NdArray
```

Compute elementwise ceiling (smallest integer >= x).

Parameters:
- `a`: Input NdArray.

Returns: Ceiled NdArray.

### `ndRound`

```up
func ndRound(a: NdArray) -> NdArray
```

Round every element to the nearest integer value.

Parameters:
- `a`: Input NdArray.

Returns: Rounded NdArray.

### `ndSign`

```up
func ndSign(a: NdArray) -> NdArray
```

Return elementwise sign indicators (-1.0, 0.0, or 1.0).

Parameters:
- `a`: Input NdArray.

Returns: Sign NdArray.

### `ndSoftmax`

```up
func ndSoftmax(a: NdArray) -> NdArray
```

Compute numerically stable softmax normalized along the trailing axis.

Parameters:
- `a`: Input NdArray of logits.

Returns: Probability NdArray whose slices along the last axis sum to 1.0.

### `ndCmp`

```up
func ndCmp(a: NdArray, b: NdArray, kind: int) -> NdArray
```

Evaluate a broadcasted elementwise comparison returning 1.0 for true and 0.0 for false.

Parameters:
- `a`: Left operand.
- `b`: Right operand.
- `kind`: Comparison code: 0 eq, 1 gt, 2 ge, 3 lt, 4 le.

Returns: Mask NdArray containing 0.0 and 1.0 values.

### `ndEq`

```up
func ndEq(a: NdArray, b: NdArray) -> NdArray
```

Elementwise equality comparison (a == b) returning a 0.0 / 1.0 mask.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Broadcasted mask NdArray.

### `ndGt`

```up
func ndGt(a: NdArray, b: NdArray) -> NdArray
```

Elementwise greater-than comparison (a > b) returning a 0.0 / 1.0 mask.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Broadcasted mask NdArray.

### `ndGe`

```up
func ndGe(a: NdArray, b: NdArray) -> NdArray
```

Elementwise greater-than-or-equal comparison (a >= b) returning a 0.0 / 1.0 mask.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Broadcasted mask NdArray.

### `ndLt`

```up
func ndLt(a: NdArray, b: NdArray) -> NdArray
```

Elementwise less-than comparison (a < b) returning a 0.0 / 1.0 mask.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Broadcasted mask NdArray.

### `ndLe`

```up
func ndLe(a: NdArray, b: NdArray) -> NdArray
```

Elementwise less-than-or-equal comparison (a <= b) returning a 0.0 / 1.0 mask.

Parameters:
- `a`: Left operand.
- `b`: Right operand.

Returns: Broadcasted mask NdArray.

### `ndAllClose`

```up
func ndAllClose(a: NdArray, b: NdArray, atol: float, rtol: float) -> bool
```

Check whether two equal-shape arrays agree within |a - b| <= atol + rtol * |b|.

Parameters:
- `a`: First NdArray.
- `b`: Reference NdArray.
- `atol`: Absolute tolerance.
- `rtol`: Relative tolerance.

Returns: True when shapes match and every element satisfies the tolerance bound.

### `ndAny`

```up
func ndAny(a: NdArray) -> bool
```

Return true if at least one element of the array is nonzero.

Parameters:
- `a`: Input NdArray.

Returns: Boolean reduction result.

### `ndAll`

```up
func ndAll(a: NdArray) -> bool
```

Return true if every element of the array is nonzero.

Parameters:
- `a`: Input NdArray.

Returns: Boolean reduction result.

### `ndSum`

```up
func ndSum(a: NdArray) -> float
```

Sum all elements of an NdArray.

Parameters:
- `a`: Input NdArray.

Returns: Scalar sum.

### `ndProd`

```up
func ndProd(a: NdArray) -> float
```

Multiply all elements of an NdArray.

Parameters:
- `a`: Input NdArray.

Returns: Scalar product.

### `ndMean`

```up
func ndMean(a: NdArray) -> float
```

Compute the arithmetic mean of all elements (0.0 for empty arrays).

Parameters:
- `a`: Input NdArray.

Returns: Scalar mean.

### `ndVar`

```up
func ndVar(a: NdArray, ddof: int) -> float
```

Compute the variance of all elements with delta degrees of freedom ddof.

Parameters:
- `a`: Input NdArray.
- `ddof`: Divisor offset (0 for population variance, 1 for unbiased sample variance).

Returns: Scalar variance.

### `ndStd`

```up
func ndStd(a: NdArray, ddof: int) -> float
```

Compute the standard deviation sqrt(ndVar(a, ddof)).

Parameters:
- `a`: Input NdArray.
- `ddof`: Delta degrees of freedom (0 population, 1 sample).

Returns: Scalar standard deviation.

### `ndMin`

```up
func ndMin(a: NdArray) -> float
```

Return the minimum element value in a non-empty NdArray.

Parameters:
- `a`: Input non-empty NdArray.

Returns: Minimum scalar value.

### `ndMax`

```up
func ndMax(a: NdArray) -> float
```

Return the maximum element value in a non-empty NdArray.

Parameters:
- `a`: Input non-empty NdArray.

Returns: Maximum scalar value.

### `ndArgmin`

```up
func ndArgmin(a: NdArray) -> int
```

Return the flat index of the first minimum element in a non-empty NdArray.

Parameters:
- `a`: Input non-empty NdArray.

Returns: Zero-based flat index of the minimum value.

### `ndArgmax`

```up
func ndArgmax(a: NdArray) -> int
```

Return the flat index of the first maximum element in a non-empty NdArray.

Parameters:
- `a`: Input non-empty NdArray.

Returns: Zero-based flat index of the maximum value.

### `ndSumAxis`

```up
func ndSumAxis(a: NdArray, axis: int) -> NdArray
```

Sum array elements along a single axis, removing that axis from the output shape.

Parameters:
- `a`: Input NdArray.
- `axis`: Reduction axis (supports negative indexing).

Returns: Reduced NdArray.

### `ndMeanAxis`

```up
func ndMeanAxis(a: NdArray, axis: int) -> NdArray
```

Compute the arithmetic mean along a single axis.

Parameters:
- `a`: Input NdArray.
- `axis`: Reduction axis (supports negative indexing).

Returns: Reduced NdArray of means.

### `ndCumsum`

```up
func ndCumsum(a: NdArray) -> NdArray
```

Compute the cumulative prefix sum of the flattened array.

Parameters:
- `a`: Input NdArray.

Returns: 1D NdArray of cumulative sums.

### `ndCumprod`

```up
func ndCumprod(a: NdArray) -> NdArray
```

Compute the cumulative prefix product of the flattened array.

Parameters:
- `a`: Input NdArray.

Returns: 1D NdArray of cumulative products.

### `ndNorm`

```up
func ndNorm(a: NdArray) -> float
```

Compute the Euclidean (L2 / Frobenius) norm sqrt(sum(x_i^2)).

Parameters:
- `a`: Input NdArray.

Returns: Scalar L2 norm.

### `ndSortCopy`

```up
func ndSortCopy(vals: List<float>) -> List<float>
```

Return an ascending sorted copy of a List<float>.

Parameters:
- `vals`: Input list of floats.

Returns: New sorted List<float>.

### `ndQuantile`

```up
func ndQuantile(a: NdArray, q: float) -> float
```

Compute the q-th quantile (q in [0.0, 1.0]) using linear interpolation.

Parameters:
- `a`: Input non-empty NdArray.
- `q`: Quantile level in [0.0, 1.0].

Returns: Interpolated quantile scalar.

### `ndPercentile`

```up
func ndPercentile(a: NdArray, p: float) -> float
```

Compute the p-th percentile (p in [0.0, 100.0]) using linear interpolation.

Parameters:
- `a`: Input non-empty NdArray.
- `p`: Percentile in [0.0, 100.0].

Returns: Interpolated percentile scalar.

### `ndMedian`

```up
func ndMedian(a: NdArray) -> float
```

Compute the median (50th percentile) of a non-empty NdArray.

Parameters:
- `a`: Input non-empty NdArray.

Returns: Median scalar value.

### `ndCov`

```up
func ndCov(x: NdArray, y: NdArray) -> float
```

Compute the unbiased sample covariance between two equal-length arrays.

Parameters:
- `x`: First sample NdArray (length >= 2).
- `y`: Second sample NdArray matching x.size.

Returns: Sample covariance divided by (n - 1).

### `ndCorrcoef`

```up
func ndCorrcoef(x: NdArray, y: NdArray) -> float
```

Compute the Pearson product-moment correlation coefficient in [-1.0, 1.0].

Parameters:
- `x`: First sample NdArray.
- `y`: Second sample NdArray.

Returns: Pearson r (0.0 if either input has zero variance).

### `HistogramResult`

```up
class HistogramResult
```

Result container returned by ndHistogram holding per-bin counts and bin edge coordinates.

Fields:
- `counts: List<int>`
- `edges: List<float>`

### `HistogramResult.init`

```up
func HistogramResult.init(c: List<int>, e: List<float>) -> HistogramResult
```

Construct a HistogramResult from bin counts and edges.

Parameters:
- `c`: Frequency counts of length bins.
- `e`: Monotonic bin boundary coordinates of length bins + 1.

### `ndHistogram`

```up
func ndHistogram(a: NdArray, bins: int) -> HistogramResult
```

Compute a uniform-width histogram of array elements over [min, max].

Parameters:
- `a`: Input non-empty NdArray.
- `bins`: Positive number of equal-width bins.

Returns: HistogramResult containing bin counts and edges.

### `NdArray.add`

```up
func NdArray.add(other: NdArray) -> NdArray
```

Fluent elementwise addition wrapper calling ndAdd(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Broadcasted sum NdArray.

### `NdArray.sub`

```up
func NdArray.sub(other: NdArray) -> NdArray
```

Fluent elementwise subtraction wrapper calling ndSub(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Broadcasted difference NdArray.

### `NdArray.mul`

```up
func NdArray.mul(other: NdArray) -> NdArray
```

Fluent elementwise multiplication wrapper calling ndMul(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Broadcasted product NdArray.

### `NdArray.div`

```up
func NdArray.div(other: NdArray) -> NdArray
```

Fluent elementwise division wrapper calling ndDiv(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Broadcasted quotient NdArray.

### `NdArray.scale`

```up
func NdArray.scale(s: float) -> NdArray
```

Fluent scalar scaling wrapper calling ndMulScalar(this, s).

Parameters:
- `s`: Scalar multiplier.

Returns: Scaled NdArray.

### `NdArray.sum`

```up
func NdArray.sum() -> float
```

Fluent total sum wrapper calling ndSum(this).

Returns: Scalar sum of all elements.

### `NdArray.mean`

```up
func NdArray.mean() -> float
```

Fluent arithmetic mean wrapper calling ndMean(this).

Returns: Scalar mean of all elements.

### `NdArray.std`

```up
func NdArray.std() -> float
```

Fluent population standard deviation wrapper calling ndStd(this, 0).

Returns: Scalar population standard deviation.

### `NdArray.norm`

```up
func NdArray.norm() -> float
```

Fluent Euclidean L2 norm wrapper calling ndNorm(this).

Returns: Scalar L2 norm.

### `NdArray.relu`

```up
func NdArray.relu() -> NdArray
```

Fluent ReLU activation wrapper calling ndRelu(this).

Returns: Non-negative activated NdArray.

### `NdArray.sigmoid`

```up
func NdArray.sigmoid() -> NdArray
```

Fluent logistic sigmoid wrapper calling ndSigmoid(this).

Returns: Probability NdArray in (0.0, 1.0).

### `NdArray.softmax`

```up
func NdArray.softmax() -> NdArray
```

Fluent trailing-axis softmax wrapper calling ndSoftmax(this).

Returns: Normalized probability NdArray.

### `ndArgsort`

```up
func ndArgsort(a: NdArray) -> List<int>
```

Return the indices that would sort a flattened array in ascending order. Uses bottom-up merge sort for O(n log n) guaranteed runtime and stable ordering.

Parameters:
- `a`: Input NdArray.

Returns: List of 0-based integer indices sorting a in ascending order.

```up
order = ndArgsort(ndVec([30.0, 10.0, 20.0]))
```

<a id="linalg"></a>
## Linear Algebra

Cache-blocked and multi-threaded GEMM, batched matmul, LU, Cholesky, QR, Jacobi eigendecomposition, SVD, and solvers.

### `ndDot`

```up
func ndDot(a: NdArray, b: NdArray) -> float
```

Compute the 4-way unrolled inner (dot) product of two equal-length arrays.

Parameters:
- `a`: First input NdArray (flattened).
- `b`: Second input NdArray (flattened, matching a.size).

Returns: Scalar inner product sum(a_i * b_i).

### `ndOuter`

```up
func ndOuter(a: NdArray, b: NdArray) -> NdArray
```

Compute the outer product a * b^T of two vectors.

Parameters:
- `a`: First vector of length m.
- `b`: Second vector of length n.

Returns: 2D NdArray of shape [m, n].

### `ndMatvec`

```up
func ndMatvec(a: NdArray, x: NdArray) -> NdArray
```

Multiply a 2D matrix A [m, k] by a vector x [k].

Parameters:
- `a`: 2D matrix NdArray of shape [m, k].
- `x`: Input vector NdArray of length k.

Returns: Result vector NdArray of shape [m].

### `ndGemmStripPtr`

```up
func ndGemmStripPtr(pa: Ptr, pb: Ptr, pc: Ptr, r0: int, r1: int, k: int, n: int) -> int
```

Compute a row strip [r0, r1) of C = A * B directly on shared raw CMem pointers for parallel GEMM.

Parameters:
- `pa`: Raw pointer to contiguous float64 matrix A [m, k].
- `pb`: Raw pointer to contiguous float64 matrix B [k, n].
- `pc`: Raw pointer to zero-initialized output matrix C [m, n].
- `r0`: Inclusive start row index.
- `r1`: Exclusive end row index.
- `k`: Shared inner dimension.
- `n`: Column count of B and C.

Returns: Number of rows processed (r1 - r0).

### `ndMatmul`

```up
func ndMatmul(a: NdArray, b: NdArray) -> NdArray
```

Multiply 1D/2D arrays using row-panel 4-way p-unrolled GEMM. Packs B rows into direct-indexed panels and accumulates each output row in a local contiguous buffer so every inner-loop access uses direct loop-variable indexing (0 bounds checks, full LLVM 18 auto-vectorization).

Parameters:
- `a`: Left operand (1D vector or 2D matrix [m, k]).
- `b`: Right operand (1D vector or 2D matrix [k, n]).

Returns: Matrix product NdArray.

```up
c = ndMatmul(ndEye(64), ndOnes([64, 64]))
```

### `ndMatmulPar`

```up
func ndMatmulPar(a: NdArray, b: NdArray, workers: int) -> NdArray
```

Multiply two 2D matrices across multiple OS threads via up/down flows on shared CMem buffers.

Parameters:
- `a`: Left 2D matrix [m, k].
- `b`: Right 2D matrix [k, n].
- `workers`: Number of parallel worker tasks (falls back to ndMatmul when <= 1 or m < 16).

Returns: Matrix product NdArray of shape [m, n].

### `ndBmm`

```up
func ndBmm(a: NdArray, b: NdArray) -> NdArray
```

Perform batched matrix multiplication on 3D tensors [B, M, K] and [B, K, N].

Parameters:
- `a`: Left 3D tensor of shape [B, M, K].
- `b`: Right 3D tensor of shape [B, K, N].

Returns: Batched product tensor of shape [B, M, N].

### `ndKron`

```up
func ndKron(a: NdArray, b: NdArray) -> NdArray
```

Compute the Kronecker product of two 2D matrices.

Parameters:
- `a`: First 2D matrix [m1, n1].
- `b`: Second 2D matrix [m2, n2].

Returns: 2D block matrix of shape [m1 * m2, n1 * n2].

### `LuResult`

```up
class LuResult
```

Result container for partial-pivoting LU factorization P * A = L * U.

Fields:
- `lu: NdArray`
- `piv: List<int>`
- `sign: float`

### `LuResult.init`

```up
func LuResult.init(lu: NdArray, piv: List<int>, sign: float) -> LuResult
```

Construct an LuResult holding packed L/U factors, row permutation, and parity sign.

Parameters:
- `lu`: Packed square matrix with U on/above diagonal and unit-lower L below diagonal.
- `piv`: Row permutation indices.
- `sign`: Permutation parity (+1.0 or -1.0).

### `luDecomp`

```up
func luDecomp(a: NdArray) -> LuResult
```

Factor a nonsingular square matrix via Doolittle LU decomposition with partial pivoting.

Parameters:
- `a`: Square 2D NdArray of shape [n, n].

Returns: LuResult containing packed LU matrix, pivot indices, and permutation sign.

### `linalgDet`

```up
func linalgDet(a: NdArray) -> float
```

Compute the determinant of a square matrix using LU factorization (returns 0.0 if singular).

Parameters:
- `a`: Square 2D NdArray.

Returns: Scalar determinant.

### `linalgSolve`

```up
func linalgSolve(a: NdArray, b: NdArray) -> NdArray
```

Solve a nonsingular dense linear system A * x = b using LU factorization with partial pivoting.

Parameters:
- `a`: Square 2D coefficient matrix [n, n].
- `b`: Right-hand side vector of length n.

Returns: Solution vector x of shape [n].

```up
a = ndMat(2, 2, [4.0, 1.0, 1.0, 3.0])
b = ndVec([5.0, 4.0])
x = linalgSolve(a, b)
```

### `linalgInv`

```up
func linalgInv(a: NdArray) -> NdArray
```

Compute the exact matrix inverse A^-1 by solving A * X = I via LU factorization.

Parameters:
- `a`: Nonsingular square 2D matrix [n, n].

Returns: Inverse matrix of shape [n, n].

### `cholesky`

```up
func cholesky(a: NdArray) -> NdArray
```

Compute the lower-triangular Cholesky factor L satisfying A = L * L^T for a symmetric positive definite matrix.

Parameters:
- `a`: Square symmetric positive definite 2D matrix [n, n].

Returns: Lower-triangular matrix L of shape [n, n].

### `QrResult`

```up
class QrResult
```

Result container for Householder QR decomposition A = Q * R.

Fields:
- `q: NdArray`
- `r: NdArray`

### `QrResult.init`

```up
func QrResult.init(q: NdArray, r: NdArray) -> QrResult
```

Construct a QrResult from orthogonal Q and upper-triangular R factors.

Parameters:
- `q`: Orthogonal matrix [m, m].
- `r`: Upper-triangular matrix [m, n].

### `qrDecomp`

```up
func qrDecomp(a: NdArray) -> QrResult
```

Compute the full Householder QR decomposition A = Q * R of an m x n matrix.

Parameters:
- `a`: Input 2D matrix of shape [m, n].

Returns: QrResult containing orthogonal Q [m, m] and upper-triangular R [m, n].

### `linalgLstsq`

```up
func linalgLstsq(a: NdArray, b: NdArray) -> NdArray
```

Solve a linear least-squares problem min ||A * x - b||_2 via QR factorization.

Parameters:
- `a`: Design matrix of shape [m, n] with m >= n.
- `b`: Observation vector of length m.

Returns: Least-squares parameter vector x of shape [n].

### `EighResult`

```up
class EighResult
```

Result container for symmetric eigendecomposition A = V * diag(values) * V^T.

Fields:
- `values: NdArray`
- `vectors: NdArray`

### `EighResult.init`

```up
func EighResult.init(vals: NdArray, vecs: NdArray) -> EighResult
```

Construct an EighResult from ascending eigenvalues and orthonormal eigenvector columns.

Parameters:
- `vals`: 1D NdArray of sorted eigenvalues.
- `vecs`: 2D NdArray whose columns are corresponding unit eigenvectors.

### `eigh`

```up
func eigh(a: NdArray) -> EighResult
```

Compute all eigenvalues and eigenvectors of a real symmetric matrix using cyclic Jacobi rotations.

Parameters:
- `a`: Square symmetric 2D matrix [n, n].

Returns: EighResult with eigenvalues sorted ascending and matching eigenvector columns.

### `SvdResult`

```up
class SvdResult
```

Result container for thin Singular Value Decomposition A = U * diag(s) * V^T.

Fields:
- `u: NdArray`
- `s: NdArray`
- `vt: NdArray`

### `SvdResult.init`

```up
func SvdResult.init(u: NdArray, s: NdArray, vt: NdArray) -> SvdResult
```

Construct an SvdResult from left singular vectors, singular values, and transposed right vectors.

Parameters:
- `u`: Left singular vectors [m, k].
- `s`: Descending singular values [k].
- `vt`: Transposed right singular vectors [k, n].

### `svd`

```up
func svd(a: NdArray) -> SvdResult
```

Compute the thin Singular Value Decomposition A = U * diag(s) * V^T of an m x n matrix.

Parameters:
- `a`: Input 2D matrix of shape [m, n].

Returns: SvdResult with singular values sorted descending.

### `linalgPinv`

```up
func linalgPinv(a: NdArray, rcond: float) -> NdArray
```

Compute the Moore-Penrose pseudoinverse A^+ via SVD, zeroing singular values below rcond * max(s).

Parameters:
- `a`: Input 2D matrix [m, n].
- `rcond`: Relative cutoff ratio for small singular values.

Returns: Pseudoinverse matrix of shape [n, m].

### `linalgMatrixRank`

```up
func linalgMatrixRank(a: NdArray, tol: float) -> int
```

Estimate the numerical rank of a 2D matrix by counting singular values strictly greater than tol.

Parameters:
- `a`: Input 2D matrix.
- `tol`: Absolute singular value threshold.

Returns: Integer matrix rank.

### `linalgCond`

```up
func linalgCond(a: NdArray) -> float
```

Compute the 2-norm condition number sigma_max / sigma_min of a 2D matrix (clamped at 1e15 when singular).

Parameters:
- `a`: Input 2D matrix.

Returns: Scalar condition number.

### `linalgNormFrob`

```up
func linalgNormFrob(a: NdArray) -> float
```

Compute the Frobenius norm sqrt(sum(A_ij^2)) of an array.

Parameters:
- `a`: Input NdArray.

Returns: Scalar Frobenius norm.

### `NdArray.matmul`

```up
func NdArray.matmul(other: NdArray) -> NdArray
```

Fluent matrix multiplication wrapper calling ndMatmul(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Matrix product NdArray.

### `NdArray.dot`

```up
func NdArray.dot(other: NdArray) -> float
```

Fluent inner product wrapper calling ndDot(this, other).

Parameters:
- `other`: Right operand NdArray.

Returns: Scalar inner product.

### `linalgTrace`

```up
func linalgTrace(a: NdArray) -> float
```

Compute the trace (sum of main diagonal entries) of a 2D matrix.

Parameters:
- `a`: Input 2D matrix.

Returns: Scalar sum of diagonal elements a[i, i].

```up
tr = linalgTrace(ndEye(4))
```

### `linalgNorm`

```up
func linalgNorm(a: NdArray, ord: str) -> float
```

Compute a vector or matrix norm selected by order string ("l1", "l2", "inf", or "fro").

Parameters:
- `a`: Input NdArray.
- `ord`: Norm selector: "l1" (sum of |x|), "l2" (Euclidean), "inf" (max |x|), or "fro" (Frobenius).

Returns: Non-negative scalar norm value.

```up
nInf = linalgNorm(ndVec([-3.0, 1.0, 2.0]), "inf")
```

### `PowerIterResult`

```up
class PowerIterResult
```

Dominant eigenpair returned by powerIteration.

Fields:
- `eigenvalue: float`
- `eigenvector: NdArray`
- `iterations: int`

### `PowerIterResult.init`

```up
func PowerIterResult.init(eigenvalue: float, eigenvector: NdArray, iterations: int) -> PowerIterResult
```

Construct a PowerIterResult holding the dominant eigenvalue, unit eigenvector, and iteration count.

Parameters:
- `eigenvalue`: Estimated dominant eigenvalue via Rayleigh quotient.
- `eigenvector`: Normalized 1D eigenvector.
- `iterations`: Number of power iterations performed.

### `powerIteration`

```up
func powerIteration(a: NdArray, tol: float, maxIter: int) -> PowerIterResult
```

Estimate the dominant eigenvalue and unit eigenvector of a square matrix via power iteration.

Parameters:
- `a`: Input square 2D matrix of shape [n, n].
- `tol`: Convergence tolerance on successive eigenvalue change.
- `maxIter`: Maximum number of power iterations.

Returns: PowerIterResult with dominant eigenvalue, unit eigenvector, and iteration count.

```up
dom = powerIteration(ndMat(2, 2, [4.0, 1.0, 1.0, 3.0]), 1e-10, 100)
```

<a id="fft"></a>
## FFT and Spectral Analysis

Radix-2 Cooley-Tukey FFT, inverse FFT, real half-spectrum transforms, frequency grids, and 1D convolution.

### `NUM_PI`

```up
const NUM_PI: float = 3.14159265358979323846
```

Mathematical constant pi in IEEE 754 float64 precision.

### `ComplexVec`

```up
class ComplexVec
```

Split-array complex vector storing parallel real and imaginary float64 lanes.

Fields:
- `re: List<float>`
- `im: List<float>`

### `ComplexVec.init`

```up
func ComplexVec.init(re: List<float>, im: List<float>) -> ComplexVec
```

Construct a ComplexVec from equal-length real and imaginary lists.

Parameters:
- `re`: Real component values.
- `im`: Imaginary component values.

### `ComplexVec.len`

```up
func ComplexVec.len() -> int
```

Return the number of complex elements in the vector.

Returns: Element count.

### `ComplexVec.magnitude`

```up
func ComplexVec.magnitude() -> NdArray
```

Compute elementwise complex magnitude sqrt(re^2 + im^2).

Returns: 1D NdArray of magnitudes.

### `ComplexVec.phase`

```up
func ComplexVec.phase() -> NdArray
```

Compute elementwise phase angle atan2(im, re) in radians.

Returns: 1D NdArray of phase angles in [-pi, pi].

### `ComplexVec.real`

```up
func ComplexVec.real() -> NdArray
```

Return a cloned 1D NdArray of the real components.

Returns: 1D NdArray containing real parts.

### `ComplexVec.imag`

```up
func ComplexVec.imag() -> NdArray
```

Return a cloned 1D NdArray of the imaginary components.

Returns: 1D NdArray containing imaginary parts.

### `fftIsPow2`

```up
func fftIsPow2(n: int) -> bool
```

Test whether n is a positive power of 2.

Parameters:
- `n`: Integer length to inspect.

Returns: True when n > 0 and n is an exact power of 2.

### `fftNextPow2`

```up
func fftNextPow2(n: int) -> int
```

Return the smallest power of 2 greater than or equal to n.

Parameters:
- `n`: Minimum transform length.

Returns: Power-of-2 integer >= n.

### `fftRadix2`

```up
func fftRadix2(reIn: List<float>, imIn: List<float>, inverse: bool) -> ComplexVec
```

Compute an in-place iterative radix-2 Cooley-Tukey FFT or inverse FFT. Uses single-pass bit-reversal copy, multiplication-free stages 2 and 4, and precomputed per-stage twiddle tables to enable vectorization of inner butterflies.

Parameters:
- `reIn`: Input real components (length must be a power of 2).
- `imIn`: Input imaginary components (same length as reIn).
- `inverse`: When true, computes the inverse transform scaled by 1/n.

Returns: Transformed ComplexVec.

### `dftDirect`

```up
func dftDirect(reIn: List<float>, imIn: List<float>, inverse: bool) -> ComplexVec
```

Compute a direct O(n^2) Discrete Fourier Transform for arbitrary non-power-of-2 lengths.

Parameters:
- `reIn`: Input real components.
- `imIn`: Input imaginary components.
- `inverse`: When true, computes the inverse DFT scaled by 1/n.

Returns: Transformed ComplexVec.

### `fft`

```up
func fft(x: NdArray) -> ComplexVec
```

Compute the 1D forward Discrete Fourier Transform of a real NdArray. Uses O(n log n) radix-2 Cooley-Tukey when the length is a power of 2 and falls back to direct DFT otherwise.

Parameters:
- `x`: Real input NdArray (flattened if multidimensional).

Returns: Complex spectrum of length x.size.

```up
spec = fft(ndLinspace(0.0, 1.0, 1024))
```

### `ifft`

```up
func ifft(spec: ComplexVec) -> ComplexVec
```

Compute the 1D inverse Discrete Fourier Transform of a ComplexVec spectrum.

Parameters:
- `spec`: Complex frequency-domain spectrum.

Returns: Reconstructed time-domain ComplexVec.

### `rfft`

```up
func rfft(x: NdArray) -> ComplexVec
```

Compute the one-sided real FFT returning the first n/2 + 1 non-negative frequency bins.

Parameters:
- `x`: Real input NdArray.

Returns: Half-spectrum ComplexVec of length x.size / 2 + 1.

### `irfft`

```up
func irfft(spec: ComplexVec, n: int) -> NdArray
```

Compute the inverse one-sided real FFT by reconstructing Hermitian symmetry.

Parameters:
- `spec`: One-sided ComplexVec returned by rfft.
- `n`: Target real output signal length.

Returns: Reconstructed 1D real NdArray of length n.

### `fftFreq`

```up
func fftFreq(n: int, sampleSpacing: float) -> NdArray
```

Return the Discrete Fourier Transform sample frequencies in cycles per unit spacing.

Parameters:
- `n`: Window length (number of samples).
- `sampleSpacing`: Time step between consecutive samples (1 / sampleRate).

Returns: 1D NdArray of length n containing bin center frequencies.

### `fftShift`

```up
func fftShift(a: NdArray) -> NdArray
```

Shift the zero-frequency component to the center of a 1D spectrum.

Parameters:
- `a`: Input 1D spectrum array.

Returns: Circularly shifted 1D NdArray.

### `ndConvolve1D`

```up
func ndConvolve1D(a: NdArray, b: NdArray) -> NdArray
```

Compute the full discrete linear 1D convolution of two arrays.

Parameters:
- `a`: First 1D input signal.
- `b`: Second 1D kernel or signal.

Returns: 1D NdArray of length a.size + b.size - 1.

### `ndCorrelate1D`

```up
func ndCorrelate1D(a: NdArray, b: NdArray) -> NdArray
```

Compute the full discrete 1D cross-correlation of two arrays.

Parameters:
- `a`: First 1D input signal.
- `b`: Second 1D template signal.

Returns: 1D NdArray of length a.size + b.size - 1.

### `windowHann`

```up
func windowHann(n: int) -> NdArray
```

Generate a Hann (raised-cosine) tapering window of length n.

Parameters:
- `n`: Window length in samples.

Returns: 1D NdArray of length n with values in [0, 1].

```up
w = windowHann(256)
```

### `windowHamming`

```up
func windowHamming(n: int) -> NdArray
```

Generate a Hamming window of length n for reduced first side-lobe leakage.

Parameters:
- `n`: Window length in samples.

Returns: 1D NdArray of length n.

```up
w = windowHamming(256)
```

### `windowBlackman`

```up
func windowBlackman(n: int) -> NdArray
```

Generate a Blackman three-term window of length n for high side-lobe attenuation.

Parameters:
- `n`: Window length in samples.

Returns: 1D NdArray of length n.

```up
w = windowBlackman(256)
```

### `rfftPower`

```up
func rfftPower(x: NdArray) -> NdArray
```

Compute the one-sided Power Spectral Density (periodogram) |RFFT(x)|^2 / n.

Parameters:
- `x`: Real 1D input signal NdArray.

Returns: 1D NdArray of length x.size / 2 + 1 containing spectral power per bin.

```up
signal = ndLinspace(0.0, 1.0, 64)
power = rfftPower(signal)
```

### `ComplexMat`

```up
class ComplexMat
```

Split-array 2D complex matrix returned by fft2 and consumed by ifft2.

Fields:
- `rows: int`
- `cols: int`
- `re: NdArray`
- `im: NdArray`

### `ComplexMat.init`

```up
func ComplexMat.init(rows: int, cols: int, re: NdArray, im: NdArray) -> ComplexMat
```

Construct a ComplexMat from matching 2D real and imaginary NdArrays.

Parameters:
- `rows`: Matrix row count.
- `cols`: Matrix column count.
- `re`: 2D NdArray of real parts.
- `im`: 2D NdArray of imaginary parts.

### `ComplexMat.magnitude`

```up
func ComplexMat.magnitude() -> NdArray
```

Compute the 2D elementwise magnitude matrix sqrt(re^2 + im^2).

Returns: 2D NdArray of shape [rows, cols].

### `fft2`

```up
func fft2(a: NdArray) -> ComplexMat
```

Compute the separable 2D forward Discrete Fourier Transform of a real 2D matrix. Applies 1D transforms along every row followed by every column.

Parameters:
- `a`: Input 2D real NdArray of shape [rows, cols].

Returns: ComplexMat frequency spectrum of shape [rows, cols].

```up
spec2d = fft2(ndOnes([16, 16]))
```

### `ifft2`

```up
func ifft2(spec: ComplexMat) -> ComplexMat
```

Compute the separable 2D inverse Discrete Fourier Transform of a ComplexMat spectrum.

Parameters:
- `spec`: Input 2D ComplexMat returned by fft2.

Returns: Reconstructed 2D ComplexMat in the spatial domain.

<a id="random"></a>
## Random Number Generation

Deterministic Xoshiro256** generator with uniform, normal, exponential, Bernoulli, Poisson, Gamma, and Beta samplers.

### `splitMix64Next`

```up
func splitMix64Next(state: List<int>) -> int
```

Advance a single-element SplitMix64 state and return the next 64-bit pseudo-random integer.

Parameters:
- `state`: Single-element mutable List<int> holding the SplitMix64 counter.

Returns: Mixed 64-bit integer used for seeding Xoshiro256** lanes.

### `NumRng`

```up
class NumRng
```

Deterministic Xoshiro256** pseudo-random number generator with common continuous and discrete distributions.

Fields:
- `s0: int`
- `s1: int`
- `s2: int`
- `s3: int`
- `hasSpare: bool`
- `spare: float`

### `NumRng.init`

```up
func NumRng.init(seed: int) -> NumRng
```

Initialize a new NumRng seeded through SplitMix64 expansion.

Parameters:
- `seed`: 64-bit integer seed for reproducible sampling.

### `NumRng.nextInt64`

```up
func NumRng.nextInt64() -> int
```

Generate the next 64-bit signed integer from the Xoshiro256** engine.

Returns: Raw 64-bit integer sample.

### `NumRng.nextFloat`

```up
func NumRng.nextFloat() -> float
```

Draw a uniform float64 in [0.0, 1.0) with 53 bits of significand precision.

Returns: Uniform sample in [0.0, 1.0).

### `NumRng.uniform`

```up
func NumRng.uniform(lo: float, hi: float) -> float
```

Draw a uniform float64 in [lo, hi).

Parameters:
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).

Returns: Uniform sample in [lo, hi).

### `NumRng.randint`

```up
func NumRng.randint(lo: int, hi: int) -> int
```

Draw a uniform integer in [lo, hi).

Parameters:
- `lo`: Lower integer bound (inclusive).
- `hi`: Upper integer bound (exclusive).

Returns: Integer sample in [lo, hi).

### `NumRng.normal`

```up
func NumRng.normal(mean: float, std: float) -> float
```

Draw a Gaussian sample using the Box-Muller transform.

Parameters:
- `mean`: Distribution mean.
- `std`: Standard deviation.

Returns: Normal sample N(mean, std^2).

### `NumRng.exponential`

```up
func NumRng.exponential(rate: float) -> float
```

Draw a sample from an exponential distribution with the given rate lambda.

Parameters:
- `rate`: Positive rate parameter (1 / scale).

Returns: Exponential sample >= 0.

### `NumRng.bernoulli`

```up
func NumRng.bernoulli(p: float) -> float
```

Draw a Bernoulli trial returning 1.0 with probability p and 0.0 otherwise.

Parameters:
- `p`: Success probability in [0.0, 1.0].

Returns: 1.0 or 0.0.

### `NumRng.poisson`

```up
func NumRng.poisson(lam: float) -> int
```

Draw a Poisson count using Knuth's algorithm.

Parameters:
- `lam`: Positive expected event rate (lambda).

Returns: Non-negative integer count.

### `NumRng.gamma`

```up
func NumRng.gamma(shape: float, scale: float) -> float
```

Draw a Gamma distribution sample using the Marsaglia and Tsang method.

Parameters:
- `shape`: Positive shape parameter (alpha / k).
- `scale`: Positive scale parameter (theta).

Returns: Gamma sample > 0.

### `NumRng.beta`

```up
func NumRng.beta(a: float, b: float) -> float
```

Draw a Beta(a, b) sample in [0.0, 1.0] from two independent Gamma draws.

Parameters:
- `a`: First positive shape parameter.
- `b`: Second positive shape parameter.

Returns: Beta sample in [0.0, 1.0].

### `NumRng.ndUniform`

```up
func NumRng.ndUniform(shape: List<int>, lo: float, hi: float) -> NdArray
```

Fill a new NdArray with uniform random floats in [lo, hi).

Parameters:
- `shape`: Output array dimensions.
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).

Returns: NdArray populated with uniform draws.

### `NumRng.ndRandn`

```up
func NumRng.ndRandn(shape: List<int>) -> NdArray
```

Fill a new NdArray with standard normal N(0, 1) draws.

Parameters:
- `shape`: Output array dimensions.

Returns: NdArray populated with standard normal draws.

### `NumRng.permutation`

```up
func NumRng.permutation(n: int) -> List<int>
```

Generate a random Fisher-Yates permutation of integers 0 through n - 1.

Parameters:
- `n`: Length of the permutation.

Returns: Shuffled List<int> containing each index in [0, n) once.

<a id="calculus"></a>
## Calculus and ODE Solvers

Polynomial fitting, discrete gradients, trapezoidal and adaptive Simpson quadrature, RK4 ODE integration, root finding, and optimization.

### `polyval`

```up
func polyval(coeffs: List<float>, x: float) -> float
```

Evaluate a polynomial at x using Horner's method.

Parameters:
- `coeffs`: Coefficients in descending powers: c[0]*x^(n-1) + ... + c[n-1].
- `x`: Evaluation point.

Returns: Scalar polynomial value p(x).

```up
y = polyval([2.0, -3.0, 1.0], 2.0)
```

### `polyfit`

```up
func polyfit(x: NdArray, y: NdArray, deg: int) -> List<float>
```

Fit a degree-deg polynomial to (x, y) samples by QR least squares.

Parameters:
- `x`: 1D NdArray of sample coordinates.
- `y`: 1D NdArray of observed values (same length as x).
- `deg`: Polynomial degree (requires at least deg + 1 points).

Returns: Fitted coefficients in descending powers.

### `polyder`

```up
func polyder(coeffs: List<float>) -> List<float>
```

Compute the analytical first derivative of a polynomial.

Parameters:
- `coeffs`: Polynomial coefficients in descending powers.

Returns: Derivative coefficients in descending powers.

### `polyint`

```up
func polyint(coeffs: List<float>, c0: float) -> List<float>
```

Compute the analytical antiderivative of a polynomial with integration constant c0.

Parameters:
- `coeffs`: Polynomial coefficients in descending powers.
- `c0`: Constant of integration appended as the degree-0 term.

Returns: Integrated polynomial coefficients in descending powers.

### `ndDiff`

```up
func ndDiff(a: NdArray) -> NdArray
```

Compute first-order discrete differences out[i] = a[i + 1] - a[i].

Parameters:
- `a`: Input 1D NdArray.

Returns: 1D NdArray of length max(0, a.size - 1).

### `ndGradient`

```up
func ndGradient(y: NdArray, dx: float) -> NdArray
```

Estimate the numerical derivative dy/dx on a uniformly spaced grid using central differences.

Parameters:
- `y`: Sampled function values (at least 2 points).
- `dx`: Uniform spacing between adjacent samples.

Returns: 1D NdArray of derivative estimates matching y.size.

### `trapz`

```up
func trapz(y: NdArray, x: NdArray) -> float
```

Integrate sampled data y(x) over possibly non-uniform coordinates using the composite trapezoidal rule.

Parameters:
- `y`: Sampled ordinate values.
- `x`: Sampled abscissa coordinates (same length as y).

Returns: Definite integral approximation.

### `simpson`

```up
func simpson(f: (float) -> float,
```

Integrate a scalar function f over [a, b] using composite Simpson's 1/3 rule.

Parameters:
- `f`: Integrand callback f(x).
- `a`: Lower integration bound.
- `b`: Upper integration bound.
- `n`: Number of subintervals (rounded up to an even integer >= 2).

Returns: Definite integral approximation.

### `quadAdaptiveRec`

```up
func quadAdaptiveRec(f: (float) -> float,
```

Recursive adaptive Simpson quadrature worker with Richardson extrapolation.

Parameters:
- `f`: Integrand callback f(x).
- `a`: Interval start.
- `b`: Interval end.
- `fa`: Precomputed f(a).
- `fm`: Precomputed f((a + b) / 2).
- `fb`: Precomputed f(b).
- `whole`: Coarse Simpson estimate on [a, b].
- `tol`: Local error tolerance.
- `depth`: Remaining recursion depth.

Returns: Refined integral estimate on [a, b].

### `quadAdaptive`

```up
func quadAdaptive(f: (float) -> float,
```

Integrate a scalar function f over [a, b] using adaptive Simpson quadrature.

Parameters:
- `f`: Integrand callback f(x).
- `a`: Lower integration bound.
- `b`: Upper integration bound.
- `tol`: Target absolute error tolerance.

Returns: Definite integral approximation.

```up
area = quadAdaptive((x: float) -> float => math.sin(x), 0.0, 3.14159265, 1e-9)
```

### `odeRk4`

```up
func odeRk4(f: (float, float) -> float,
```

Solve a scalar first-order ODE dy/dt = f(t, y) via classical 4th-order Runge-Kutta (RK4).

Parameters:
- `f`: Derivative callback f(t, y).
- `y0`: Initial state value at t0.
- `t0`: Start time.
- `t1`: End time.
- `steps`: Number of uniform integration steps.

Returns: 1D NdArray of length steps + 1 containing the trajectory y(t_i).

```up
traj = odeRk4((t: float, y: float) -> float => y, 1.0, 0.0, 1.0, 100)
```

### `rootBisect`

```up
func rootBisect(f: (float) -> float,
```

Find a scalar root of f(x) = 0 on a sign-changing bracket [a, b] by bisection.

Parameters:
- `f`: Continuous scalar function.
- `a`: Left bracket endpoint.
- `b`: Right bracket endpoint (f(a) and f(b) must have opposite signs).
- `tol`: Convergence tolerance on |f(x)| or interval width.
- `maxIter`: Maximum bisection iterations.

Returns: Approximate root location.

### `rootNewton`

```up
func rootNewton(f: (float) -> float,
```

Find a scalar root of f(x) = 0 starting at x0 via Newton-Raphson iteration.

Parameters:
- `f`: Differentiable scalar function.
- `df`: Derivative callback f'(x).
- `x0`: Initial root guess.
- `tol`: Stopping tolerance on |f(x)|.
- `maxIter`: Maximum Newton iterations.

Returns: Approximate root location.

### `minimizeGradDescent`

```up
func minimizeGradDescent(f: (List<float>) -> float,
```

Minimize a multivariate objective f(x) via central-difference gradient descent.

Parameters:
- `f`: Objective callback taking a List<float> parameter vector.
- `x0`: Initial parameter vector.
- `lr`: Constant step size (learning rate).
- `maxIter`: Maximum gradient descent steps.

Returns: Optimized parameter vector.

### `interp1dLinear`

```up
func interp1dLinear(xs: NdArray, ys: NdArray, xq: float) -> float
```

Perform piecewise linear 1D interpolation at query coordinate xq with boundary clamping.

Parameters:
- `xs`: Sorted ascending 1D NdArray of knot coordinates.
- `ys`: 1D NdArray of knot values matching xs.
- `xq`: Query point.

Returns: Interpolated scalar value at xq.

### `CubicSpline`

```up
class CubicSpline
```

Natural cubic spline coefficients over ascending knot coordinates.

Fields:
- `xs: List<float>`
- `a: List<float>`
- `b: List<float>`
- `c: List<float>`
- `d: List<float>`

### `CubicSpline.init`

```up
func CubicSpline.init(xs: List<float>, a: List<float>, b: List<float>, c: List<float>, d: List<float>) -> CubicSpline
```

Construct a CubicSpline holding knot coordinates and piecewise cubic coefficients.

Parameters:
- `xs`: Strictly ascending knot coordinates.
- `a`: Constant coefficients (knot values).
- `b`: Linear coefficients per interval.
- `c`: Quadratic coefficients per interval.
- `d`: Cubic coefficients per interval.

### `CubicSpline.eval`

```up
func CubicSpline.eval(xq: float) -> float
```

Evaluate the fitted natural cubic spline at query coordinate xq.

Parameters:
- `xq`: Query point (clamped to the endpoint interval if outside [xs[0], xs[n-1]]).

Returns: Interpolated scalar value S(xq).

### `cubicSplineFit`

```up
func cubicSplineFit(xs: NdArray, ys: NdArray) -> CubicSpline
```

Fit a natural cubic spline (zero second derivative at endpoints) to (xs, ys) knots. Solves the tridiagonal system in O(n) time via the Thomas algorithm.

Parameters:
- `xs`: Strictly ascending 1D NdArray of knot coordinates (length >= 3).
- `ys`: 1D NdArray of knot values matching xs.

Returns: Fitted CubicSpline object supporting fast O(log n) evaluation.

```up
sp = cubicSplineFit(ndVec([0.0, 1.0, 2.0, 3.0]), ndVec([0.0, 1.0, 0.0, 1.0]))
val = sp.eval(1.5)
```

### `interp1dCubic`

```up
func interp1dCubic(xs: NdArray, ys: NdArray, xq: float) -> float
```

Perform one-shot natural cubic spline 1D interpolation at query coordinate xq.

Parameters:
- `xs`: Strictly ascending 1D NdArray of knot coordinates (length >= 3).
- `ys`: 1D NdArray of knot values matching xs.
- `xq`: Query point.

Returns: Interpolated scalar value at xq.

### `rootBrentq`

```up
func rootBrentq(f: (float) -> float,
```

Find a scalar root of f(x) = 0 on [a, b] using Brent's method (inverse quadratic interpolation + secant + bisection). Guarantees bracketed convergence while achieving superlinear speed on smooth functions.

Parameters:
- `f`: Continuous scalar function.
- `a`: Left bracket endpoint.
- `b`: Right bracket endpoint (f(a) and f(b) must have opposite signs).
- `tol`: Absolute root tolerance.
- `maxIter`: Maximum iterations.

Returns: Approximate root location.

```up
r = rootBrentq((x: float) -> float => x * x - 2.0, 1.0, 2.0, 1e-12, 100)
```

### `minimizeNelderMead`

```up
func minimizeNelderMead(f: (List<float>) -> float,
```

Minimize a multivariate objective f(x) without derivatives via the Nelder-Mead downhill simplex algorithm.

Parameters:
- `f`: Objective callback taking a List<float> parameter vector.
- `x0`: Initial parameter vector of length n >= 1.
- `tol`: Convergence tolerance on simplex function spread.
- `maxIter`: Maximum simplex iterations.

Returns: Optimized parameter vector.

```up
opt = minimizeNelderMead((p: List<float>) -> float => (p[0] - 2.0)*(p[0] - 2.0) + (p[1] + 1.0)*(p[1] + 1.0), [0.0, 0.0], 1e-8, 500)
```

<a id="sparse"></a>
## Sparse Matrices

Compressed Sparse Row (CSR) storage, sparse matrix-vector products, exact transpose, and Conjugate Gradient solver.

### `CsrMatrix`

```up
class CsrMatrix
```

Compressed Sparse Row (CSR) matrix storing only nonzero entries for memory-efficient linear algebra.

Fields:
- `rows: int`
- `cols: int`
- `values: List<float>`
- `colIdx: List<int>`
- `rowPtr: List<int>`

### `CsrMatrix.init`

```up
func CsrMatrix.init(rows: int, cols: int, values: List<float>, colIdx: List<int>, rowPtr: List<int>) -> CsrMatrix
```

Construct a CSR matrix from explicit dimensions and raw index arrays.

Parameters:
- `rows`: Number of matrix rows.
- `cols`: Number of matrix columns.
- `values`: Nonzero entry values in row-major order.
- `colIdx`: Column index for each entry in values.
- `rowPtr`: Row start offsets of length rows + 1.

### `CsrMatrix.nnz`

```up
func CsrMatrix.nnz() -> int
```

Return the total number of stored nonzero elements.

Returns: Nonzero element count.

### `CsrMatrix.density`

```up
func CsrMatrix.density() -> float
```

Return the fraction of nonzero entries relative to total matrix dimensions.

Returns: Density ratio in [0.0, 1.0].

### `CsrMatrix.toDense`

```up
func CsrMatrix.toDense() -> NdArray
```

Materialize the sparse matrix into a dense 2D NdArray.

Returns: Dense NdArray of shape [rows, cols].

### `CsrMatrix.spmv`

```up
func CsrMatrix.spmv(x: NdArray) -> NdArray
```

Multiply this sparse matrix by a dense vector (y = A * x).

Parameters:
- `x`: Input vector NdArray of length cols.

Returns: Result vector NdArray of shape [rows].

### `CsrMatrix.transpose`

```up
func CsrMatrix.transpose() -> CsrMatrix
```

Compute the exact CSR transpose A^T in O(nnz + cols) time.

Returns: Transposed CsrMatrix of shape [cols, rows].

### `csrFromDense`

```up
func csrFromDense(a: NdArray, tol: float) -> CsrMatrix
```

Convert a dense 2D NdArray into a CsrMatrix, dropping entries with |v| <= tol.

Parameters:
- `a`: Input 2D NdArray.
- `tol`: Zero threshold; entries with abs(v) <= tol are omitted.

Returns: Compressed Sparse Row representation of a.

```up
sp = csrFromDense(ndEye(100), 1e-12)
```

### `csrCgSolve`

```up
func csrCgSolve(a: CsrMatrix, b: NdArray, tol: float, maxIter: int) -> NdArray
```

Solve a symmetric positive definite sparse linear system A * x = b via Conjugate Gradient.

Parameters:
- `a`: Symmetric positive definite CsrMatrix of shape [n, n].
- `b`: Right-hand side vector NdArray of length n.
- `tol`: Residual L2 norm stopping tolerance.
- `maxIter`: Maximum number of Conjugate Gradient iterations.

Returns: Approximate solution vector x of shape [n].

```up
spMat = csrFromDense(ndDiag([4.0, 5.0, 6.0, 7.0]), 1e-12)
rhs = ndOnes([4])
x = csrCgSolve(spMat, rhs, 1e-10, 500)
```

<a id="io"></a>
## NumPy and CSV I/O

Binary NumPy .npy (v1.0/v2.0, <f8 and <f4) encoder/decoder and 2D CSV reader/writer.

### `npyEncode`

```up
func npyEncode(a: NdArray) -> Bytes
```

Encode an NdArray into a little-endian float64 NumPy .npy v1.0 byte buffer.

Parameters:
- `a`: Input NdArray of any rank (copied to contiguous row-major order if needed).

Returns: Bytes buffer containing the 64-byte aligned NPY header and raw IEEE 754 float64 payload.

```up
buf = npyEncode(ndLinspace(0.0, 1.0, 5))
```

### `npyDecode`

```up
func npyDecode(buf: Bytes) -> NdArray
```

Decode a NumPy .npy (v1.0 or v2.0) byte buffer with <f8 or <f4 dtype into an NdArray.

Parameters:
- `buf`: Raw Bytes buffer read from a .npy file or npyEncode.

Returns: Decoded float64 NdArray preserving the original shape.

### `npySave`

```up
func npySave(path: str, a: NdArray) -> int
```

Serialize an NdArray and write it directly to a NumPy .npy file on disk.

Parameters:
- `path`: Destination file path.
- `a`: Input NdArray to save.

Returns: Number of bytes written to disk.

```up
npySave("weights.npy", ndEye(4))
```

### `npyLoad`

```up
func npyLoad(path: str) -> NdArray
```

Load a NumPy .npy file from disk into an NdArray.

Parameters:
- `path`: Source .npy file path.

Returns: Loaded float64 NdArray.

```up
_ = npySave("weights.npy", ndEye(4))
w = npyLoad("weights.npy")
```

### `csvSave`

```up
func csvSave(path: str, a: NdArray) -> int
```

Write a 2D NdArray to a comma-separated values (CSV) file.

Parameters:
- `path`: Destination CSV file path.
- `a`: Input 2D NdArray.

Returns: Number of bytes written.

```up
csvSave("table.csv", ndMat(2, 2, [1.0, 2.0, 3.0, 4.0]))
```

### `csvLoad`

```up
func csvLoad(path: str) -> NdArray
```

Parse a numeric CSV file into a 2D NdArray.

Parameters:
- `path`: Source CSV file path with uniform column count per row.

Returns: Loaded 2D float64 NdArray.

```up
_ = csvSave("table.csv", ndMat(2, 2, [1.0, 2.0, 3.0, 4.0]))
m = csvLoad("table.csv")
```
