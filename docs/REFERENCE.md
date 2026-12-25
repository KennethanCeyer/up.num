# up.num API Reference

Complete API reference for `up.num` covering 1175 exported symbols across 14 modules.

## Modules

| Module | Source | Symbols | Description |
| --- | --- | ---: | --- |
| [Package Entry Point](#mod) | `src/mod.up` | 1 | Unified module re-exporting every up.num subsystem and package version metadata. |
| [NdArray, Zero-Copy Views, and Shape Ops](#ndarray) | `src/ndarray.up` | 148 | Strided row-major float64 arrays, zero-copy views, Ellipsis/negative-step sliceSpec, fancy/boolean indexing, N-D broadcasting, and fluent shape chaining. |
| [Elementwise Ops, Reductions, and Einsum](#ops) | `src/ops.up` | 225 | General N-D strided broadcasting arithmetic, transcendental ufuncs, comparisons, axis reductions, sorting/sets/histograms, and N-D einsum contraction engine with greedy path planning. |
| [Runtime BLAS/LAPACK Acceleration](#blas) | `src/blas.up` | 62 | Optional zero-dependency runtime probe and CBLAS/LAPACK bridge (Accelerate, OpenBLAS, MKL, BLIS) with automatic pure-up fallback. |
| [Linear Algebra](#linalg) | `src/linalg.up` | 135 | BLIS 4x8 SIMD GEMM, LU, Cholesky, Householder QR, symmetric Eigh, Gram/One-Sided Jacobi SVD, Real Schur & Complex Eig, pinv, lstsq, and Pade [13/13] matrix exponential. |
| [FFT, Bluestein, DCT/DST, and Spectral Analysis](#fft) | `src/fft.up` | 110 | Radix-2/4 Cooley-Tukey FFT, Bluestein O(n log n) arbitrary/prime-length FFT, 2D/N-D FFT, DCT/DST Type-II/III, FFTW3 plans, Welch PSD, and 1D convolution. |
| [Random Number Generation](#random) | `src/random.up` | 43 | Deterministic Xoshiro256** and multi-stream PCG64 generators with uniform, normal, exponential, Bernoulli, Poisson, Gamma, and Beta samplers. |
| [Probability Distributions and Statistical Tests](#stats) | `src/stats.up` | 61 | Special functions, Normal/Exponential/Student-t/Chi-squared/F/Multivariate Normal distributions, t-tests, ANOVA, Mann-Whitney U, Kolmogorov-Smirnov, Pearson/Spearman/Kendall correlations, and fluent statistical chaining. |
| [Calculus, Optimization, and ODE Solvers](#calculus) | `src/calculus.up` | 111 | Fluent Polynomial, ScalarProblem, Optimizer, LeastSquaresProblem, and OdeProblem builders alongside gradients, Jacobian, splines, L-BFGS, Levenberg-Marquardt, RK45, and stiff Implicit Euler/BDF ODE solvers. |
| [Sparse Matrices and Krylov Solvers](#sparse) | `src/sparse.up` | 70 | CSR, CSC, and COO formats with lossless conversions, Gustavson SpGEMM, CG/Jacobi-PCG/IC(0)-PCG, and non-symmetric BiCGSTAB/GMRES with ILU(0) preconditioning. |
| [NumPy and CSV I/O](#io) | `src/io.up` | 30 | Binary NumPy .npy (v1.0/v2.0, <f8 and <f4), multi-array .npz ZIP archives, and CSV/TSV loadtxt/savetxt helpers. |
| [Lazy Kernel Fusion and upflow Parallelism](#lazy) | `src/lazy.up` | 64 | Zero-allocation deferred LazyArray pipelines with algebraic affine fusion and upflow multi-threaded ParallelArray execution controls. |
| [Reactive Numeric Streams](#stream) | `src/stream.up` | 37 | Watch-style reactive numeric signals (WatchValue, WatchArray) and composable NumStream pipelines with rolling mean/std, EMA, z-score, and threshold alerts. |
| [Hardware Device Acceleration and @device Annotations](#device) | `src/device.up` | 78 | Zero-error @device("...") annotation dispatch (MPS, GPU/CUDA, ROCm, TPU, NPU, Accelerate AMX/vDSP, BLAS, SIMD, CPU) with runtime capability probing and fluent DeviceArray execution. |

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
## NdArray, Zero-Copy Views, and Shape Ops

Strided row-major float64 arrays, zero-copy views, Ellipsis/negative-step sliceSpec, fancy/boolean indexing, N-D broadcasting, and fluent shape chaining.

### `ndComputeStrides`

```up
func ndComputeStrides(shape: List<int>) -> List<int>
```

Compute contiguous C-order (row-major) strides for a given shape.

Parameters:
- `shape`: Dimension sizes from outermost to innermost axis.

Returns: Stride list matching the length of shape.

### `ndShapeStr`

```up
func ndShapeStr(shape: List<int>) -> str
```

Format a shape dimension list as a bracketed tuple string such as "[3, 4]".

Parameters:
- `shape`: Dimension sizes.

Returns: Human-readable shape string.

### `ndFmtElem`

```up
func ndFmtElem(v: float) -> str
```

Format a single float64 element for NdArray pretty-printing, preserving NaN and Inf literals.

Parameters:
- `v`: Scalar float64 value.

Returns: Formatted string representation.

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

Resolve the NumPy-compatible broadcasted output shape for 2 input shapes.

Parameters:
- `a`: First input shape.
- `b`: Second input shape.

Returns: Broadcasted shape, or throws an Error when dimensions are incompatible.

### `ndShapesEqual`

```up
func ndShapesEqual(a: List<int>, b: List<int>) -> bool
```

Compare 2 shape lists for exact rank and dimension equality.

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
func NdArray.set(indices: List<int>, v: float) -> NdArray
```

Write a value at the given multi-axis index and return this array for fluent chaining.

Parameters:
- `indices`: Per-axis integer coordinates.
- `v`: Replacement float64 value.

Returns: This NdArray for chaining.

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
func NdArray.set1(i: int, v: float) -> NdArray
```

Fast 1D indexed write supporting negative wrap-around indices, returning this array for chaining.

Parameters:
- `i`: Element index along axis 0.
- `v`: Replacement float64 value.

Returns: This NdArray for chaining.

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
func NdArray.set2(r: int, c: int, v: float) -> NdArray
```

Fast 2D indexed write at row r and column c, returning this array for chaining.

Parameters:
- `r`: Row index.
- `c`: Column index.
- `v`: Replacement float64 value.

Returns: This NdArray for chaining.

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

### `NdArray.transpose`

```up
func NdArray.transpose() -> NdArray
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

### `NdArray.toString`

```up
func NdArray.toString() -> str
```

Pretty-print this NdArray with shape, dtype=float64 header, and automatic ellipsis summarization for large arrays.

Returns: Human-readable summary string.

### `NdArray.toStr`

```up
func NdArray.toStr() -> str
```

Alias for toString() returning the pretty-printed NdArray summary.

Returns: Formatted string representation.

### `NdArray.item`

```up
func NdArray.item() -> float
```

Return the scalar float64 value from a 0D or single-element NdArray.

Returns: Scalar float64 element.

### `NdArray.sharesMemory`

```up
func NdArray.sharesMemory(other: NdArray) -> bool
```

Return true when this array shares the same backing data buffer pointer as other.

Parameters:
- `other`: Another NdArray to compare memory backing against.

Returns: True if both arrays reference the same underlying data buffer.

### `NdArray.viewSliceAxis`

```up
func NdArray.viewSliceAxis(axis: int, start: int, stop: int, step: int = 1) -> NdArray
```

Return a zero-copy strided view slicing a single axis with start, stop, and nonzero step (supports negative steps).

Parameters:
- `axis`: Target axis (supports negative indexing).
- `start`: Inclusive start index (use -2147483648 for default start).
- `stop`: Exclusive stop index (use -2147483648 for default stop).
- `step`: Nonzero stride step (default 1; negative reverses the axis without copying).

Returns: Zero-copy strided NdArray view sharing backing memory.

### `NdArray.viewSliceND`

```up
func NdArray.viewSliceND(starts: List<int>, stops: List<int>, steps: List<int>) -> NdArray
```

Return a zero-copy strided view slicing all dimensions simultaneously.

Parameters:
- `starts`: Per-axis inclusive start indices.
- `stops`: Per-axis exclusive stop indices.
- `steps`: Per-axis nonzero stride steps.

Returns: Zero-copy strided NdArray view.

### `NdArray.viewPermute`

```up
func NdArray.viewPermute(axes: List<int>) -> NdArray
```

Return a zero-copy strided view with axes reordered according to axes permutation.

Parameters:
- `axes`: Axis permutation of length ndim().

Returns: Zero-copy permuted NdArray view sharing backing memory.

### `NdArray.viewTranspose`

```up
func NdArray.viewTranspose() -> NdArray
```

Return a zero-copy strided view with all axes reversed (2D transpose without copying).

Returns: Zero-copy transposed NdArray view.

### `NdArray.viewBroadcastTo`

```up
func NdArray.viewBroadcastTo(targetShape: List<int>) -> NdArray
```

Return a zero-copy O(1) broadcast view to targetShape using stride-0 along expanded axes.

Parameters:
- `targetShape`: Destination shape compatible with this.shape under NumPy rules.

Returns: Zero-copy broadcast NdArray view sharing backing memory.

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

### `ndEye`

```up
func ndEye(n: int) -> NdArray
```

Create an n x n identity matrix with 1.0 on the main diagonal and 0.0 elsewhere.

Parameters:
- `n`: Matrix dimension.

Returns: 2D identity NdArray of shape [n, n].

### `ndScalar`

```up
func ndScalar(val: float) -> NdArray
```

Create a 0-dimensional scalar NdArray containing a single float64 value.

Parameters:
- `val`: Scalar float64 value.

Returns: 0D NdArray with shape [] and size 1.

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

### `[float].toNdArray`

```up
func [float].toNdArray() -> NdArray
```

Convert a native [float] list directly into a 1D NdArray via receiver syntax.

Returns: 1D NdArray containing a cloned copy of the float list.

```up
v = [1.0, 2.0, 3.0].toNdArray()
```

### `[[float]].toNdArray`

```up
func [[float]].toNdArray() -> NdArray
```

Convert a nested [[float]] matrix literal directly into a 2D NdArray via receiver syntax.

Returns: 2D NdArray of shape [rows, cols].

```up
m = [[1.0, 2.0], [3.0, 4.0]].toNdArray()
```

### `[int].toNdArray`

```up
func [int].toNdArray() -> NdArray
```

Convert a native [int] list directly into a 1D float64 NdArray via receiver syntax.

Returns: 1D NdArray with elements promoted to float64.

```up
v = [1, 2, 3, 4].toNdArray()
```

### `NdArray.toList`

```up
func NdArray.toList() -> List<float>
```

Return a flat contiguous List<float> copy of all elements in row-major order.

Returns: Flat List<float> of length this.size.

### `NdArray.frozen`

```up
func NdArray.frozen() -> Frozen<NdArray>
```

Freeze this NdArray into an immutable Frozen<NdArray> value verified at compile time.

Returns: Immutable Frozen<NdArray>.

### `ndZerosLike`

```up
func ndZerosLike(a: NdArray) -> NdArray
```

Return a zero-filled NdArray with the same shape as the template array.

Parameters:
- `a`: Template NdArray.

Returns: Zero-initialized NdArray matching a.shape.

### `ndOnesLike`

```up
func ndOnesLike(a: NdArray) -> NdArray
```

Return a ones-filled NdArray with the same shape as the template array.

Parameters:
- `a`: Template NdArray.

Returns: Ones-initialized NdArray matching a.shape.

### `ndFullLike`

```up
func ndFullLike(a: NdArray, val: float) -> NdArray
```

Return a constant-filled NdArray with the same shape as the template array.

Parameters:
- `a`: Template NdArray.
- `val`: Fill constant.

Returns: Filled NdArray matching a.shape.

### `ndIdentity`

```up
func ndIdentity(n: int) -> NdArray
```

Construct an n x n identity matrix, matching NumPy identity(n).

Parameters:
- `n`: Matrix dimension.

Returns: 2D identity NdArray of shape [n, n].

### `Meshgrid2D`

```up
class Meshgrid2D
```

Pair of 2D coordinate grid matrices produced by ndMeshgrid or ndMgrid.

Fields:
- `x: NdArray`
- `y: NdArray`

### `Meshgrid2D.init`

```up
func Meshgrid2D.init(x: NdArray, y: NdArray) -> Meshgrid2D
```

Initialize a Meshgrid2D container with X and Y coordinate grids.

Parameters:
- `x`: 2D grid of x-coordinates.
- `y`: 2D grid of y-coordinates.

### `ndMeshgrid`

```up
func ndMeshgrid(x: NdArray, y: NdArray) -> Meshgrid2D
```

Build 2D Cartesian coordinate matrices (X, Y) from 1D coordinate vectors x and y.

Parameters:
- `x`: 1D vector of length nx.
- `y`: 1D vector of length ny.

Returns: Meshgrid2D with x and y each of shape [ny, nx].

### `ndMgrid`

```up
func ndMgrid(xStart: float, xStop: float, nx: int, yStart: float, yStop: float, ny: int) -> Meshgrid2D
```

Build a dense 2D mesh grid from evenly spaced start/stop bounds, matching NumPy mgrid.

Parameters:
- `xStart`: Start coordinate along X.
- `xStop`: End coordinate along X.
- `nx`: Number of X samples.
- `yStart`: Start coordinate along Y.
- `yStop`: End coordinate along Y.
- `ny`: Number of Y samples.

Returns: Meshgrid2D with coordinate grids of shape [ny, nx].

### `ndTri`

```up
func ndTri(n: int, m: int = -1, k: int = 0) -> NdArray
```

Construct a 2D lower-triangular matrix of ones at and below the k-th diagonal.

Parameters:
- `n`: Number of rows.
- `m`: Number of columns (defaults to n when < 0).
- `k`: Diagonal offset (0 main, > 0 above, < 0 below).

Returns: 2D NdArray of shape [n, m].

### `ndTril`

```up
func ndTril(a: NdArray, k: int = 0) -> NdArray
```

Return the lower triangle of a 2D matrix, zeroing elements above the k-th diagonal.

Parameters:
- `a`: Input 2D NdArray.
- `k`: Diagonal offset (default 0).

Returns: Lower-triangular 2D NdArray.

### `ndTriu`

```up
func ndTriu(a: NdArray, k: int = 0) -> NdArray
```

Return the upper triangle of a 2D matrix, zeroing elements below the k-th diagonal.

Parameters:
- `a`: Input 2D NdArray.
- `k`: Diagonal offset (default 0).

Returns: Upper-triangular 2D NdArray.

### `NdArray.tril`

```up
func NdArray.tril(k: int = 0) -> NdArray
```

Fluent lower-triangle receiver calling ndTril(this, k).

Parameters:
- `k`: Diagonal offset (default 0).

Returns: Lower-triangular 2D NdArray.

### `NdArray.triu`

```up
func NdArray.triu(k: int = 0) -> NdArray
```

Fluent upper-triangle receiver calling ndTriu(this, k).

Parameters:
- `k`: Diagonal offset (default 0).

Returns: Upper-triangular 2D NdArray.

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

Vertically stack 2 arrays along axis 0.

Parameters:
- `a`: Top array.
- `b`: Bottom array.

Returns: Concatenated NdArray along axis 0.

### `ndHstack`

```up
func ndHstack(a: NdArray, b: NdArray) -> NdArray
```

Horizontally stack 2 arrays (axis 0 for 1D vectors, axis 1 for 2D+ arrays).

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

### `NdArray.sliceAxis`

```up
func NdArray.sliceAxis(axis: int, start: int, stop: int, step: int = 1) -> NdArray
```

Slice an NdArray along a single axis with Python/NumPy start, stop, step, and negative index semantics.

Parameters:
- `axis`: Target axis (supports negative indexing).
- `start`: Inclusive start index (negative counts from axis length).
- `stop`: Exclusive stop index (negative counts from axis length).
- `step`: Nonzero stride step (default 1; supports negative reversal).

Returns: Contiguous sliced NdArray.

### `NdArray.sliceND`

```up
func NdArray.sliceND(starts: List<int>, stops: List<int>, steps: List<int>) -> NdArray
```

Slice an NdArray across all dimensions simultaneously using per-axis start, stop, and step lists.

Parameters:
- `starts`: Per-axis inclusive start indices.
- `stops`: Per-axis exclusive stop indices.
- `steps`: Per-axis nonzero stride steps.

Returns: Contiguous N-D sliced NdArray.

### `NdArray.squeezeAxis`

```up
func NdArray.squeezeAxis(axis: int = -999) -> NdArray
```

Remove unit-length axes, either all of them (default) or a single specified axis.

Parameters:
- `axis`: Optional axis to squeeze (pass -999 to squeeze all unit axes).

Returns: Squeezed NdArray.

### `NdArray.swapaxes`

```up
func NdArray.swapaxes(axis1: int, axis2: int) -> NdArray
```

Interchange 2 axes of an NdArray.

Parameters:
- `axis1`: First axis index (supports negative indexing).
- `axis2`: Second axis index (supports negative indexing).

Returns: Permuted NdArray.

### `NdArray.moveaxis`

```up
func NdArray.moveaxis(srcAxis: int, dstAxis: int) -> NdArray
```

Move an axis of an NdArray to a new position while keeping other axes in order.

Parameters:
- `srcAxis`: Source axis index.
- `dstAxis`: Destination axis index.

Returns: Permuted NdArray.

### `NdArray.roll`

```up
func NdArray.roll(shift: int, axis: int = -999) -> NdArray
```

Circularly shift elements along a given axis (or flattened when axis == -999).

Parameters:
- `shift`: Number of positions to roll (positive shifts right/down, negative shifts left/up).
- `axis`: Target axis, or -999 to roll flattened data and restore original shape.

Returns: Rolled NdArray.

### `NdArray.flip`

```up
func NdArray.flip(axis: int = -999) -> NdArray
```

Reverse the order of elements along a given axis (or along all axes when axis == -999).

Parameters:
- `axis`: Target axis, or -999 to reverse every axis.

Returns: Flipped NdArray.

### `NdArray.rot90`

```up
func NdArray.rot90(k: int = 1) -> NdArray
```

Rotate a 2D matrix counter-clockwise by 90 degrees k times, matching NumPy rot90.

Parameters:
- `k`: Number of 90 degree counter-clockwise rotations (default 1).

Returns: Rotated 2D NdArray.

### `ndRepeat`

```up
func ndRepeat(a: NdArray, repeats: int, axis: int = -999) -> NdArray
```

Repeat elements of an NdArray along an optional axis (or flattened when axis == -999).

Parameters:
- `a`: Input NdArray.
- `repeats`: Number of times each element is repeated.
- `axis`: Optional target axis (default -999 flattens).

Returns: Repeated NdArray.

### `NdArray.repeatElements`

```up
func NdArray.repeatElements(repeats: int, axis: int = -999) -> NdArray
```

Fluent element repetition receiver calling ndRepeat(this, repeats, axis).

Parameters:
- `repeats`: Number of repetitions.
- `axis`: Optional axis (default -999 flattens).

Returns: Repeated NdArray.

### `ndTileND`

```up
func ndTileND(a: NdArray, reps: List<int>) -> NdArray
```

Tile an NdArray across arbitrary N dimensions, matching NumPy tile(a, reps).

Parameters:
- `a`: Input NdArray.
- `reps`: List of repetition factors for trailing (or all) axes.

Returns: Tiled NdArray.

### `NdArray.tileND`

```up
func NdArray.tileND(reps: List<int>) -> NdArray
```

Fluent N-D tiling receiver calling ndTileND(this, reps).

Parameters:
- `reps`: Repetition counts per axis.

Returns: Tiled NdArray.

### `ndSplit`

```up
func ndSplit(a: NdArray, sections: int, axis: int = 0) -> List<NdArray>
```

Split an NdArray into equal-sized sub-arrays along an axis, throwing if not evenly divisible.

Parameters:
- `a`: Input NdArray.
- `sections`: Number of equal sections (> 0).
- `axis`: Split axis (default 0).

Returns: List of sub-NdArrays.

### `ndArraySplit`

```up
func ndArraySplit(a: NdArray, sections: int, axis: int = 0) -> List<NdArray>
```

Split an NdArray into near-equal sub-arrays along an axis (allowing uneven division), matching NumPy array_split.

Parameters:
- `a`: Input NdArray.
- `sections`: Number of sections (> 0).
- `axis`: Split axis (default 0).

Returns: List of sub-NdArrays.

### `ndHsplit`

```up
func ndHsplit(a: NdArray, sections: int) -> List<NdArray>
```

Split an array horizontally (column-wise) into equal sections, matching NumPy hsplit.

Parameters:
- `a`: Input 1D or 2D NdArray.
- `sections`: Number of equal sections.

Returns: List of sub-NdArrays.

### `ndVsplit`

```up
func ndVsplit(a: NdArray, sections: int) -> List<NdArray>
```

Split a 2D array vertically (row-wise) into equal sections, matching NumPy vsplit.

Parameters:
- `a`: Input 2D+ NdArray.
- `sections`: Number of equal sections.

Returns: List of sub-NdArrays.

### `ndDstack`

```up
func ndDstack(a: NdArray, b: NdArray) -> NdArray
```

Stack 2 arrays depth-wise along the third axis (axis 2), matching NumPy dstack.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: 3D NdArray stacked along axis 2.

### `ndColumnStack`

```up
func ndColumnStack(a: NdArray, b: NdArray) -> NdArray
```

Stack a pair of 1D or 2D arrays as columns into a 2D matrix, matching NumPy column_stack.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: 2D NdArray with columns stacked side by side.

### `ndBroadcastArrays`

```up
func ndBroadcastArrays(a: NdArray, b: NdArray) -> List<NdArray>
```

Broadcast 2 NdArrays against each other to their common broadcasted shape.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: 2 element list [aBroadcast, bBroadcast] sharing the common broadcasted shape.

### `ndPadMode`

```up
func ndPadMode(a: NdArray, padBefore: int, padAfter: int, mode: str = "constant", val: float = 0.0) -> NdArray
```

Pad a 1D array with configurable NumPy boundary mode: constant, edge, reflect, or symmetric.

Parameters:
- `a`: Input NdArray (flattened to 1D).
- `padBefore`: Number of leading elements to add.
- `padAfter`: Number of trailing elements to add.
- `mode`: Padding mode: "constant", "edge", "reflect", or "symmetric" (default "constant").
- `val`: Constant fill value used when mode == "constant" (default 0.0).

Returns: Padded 1D NdArray.

### `NdArray.pad`

```up
func NdArray.pad(padBefore: int, padAfter: int, mode: str = "constant", val: float = 0.0) -> NdArray
```

Fluent 1D padding receiver calling ndPadMode(this, padBefore, padAfter, mode, val).

Parameters:
- `padBefore`: Leading pad length.
- `padAfter`: Trailing pad length.
- `mode`: Padding mode: "constant", "edge", "reflect", or "symmetric" (default "constant").
- `val`: Constant fill value (default 0.0).

Returns: Padded 1D NdArray.

### `ndFlatnonzero`

```up
func ndFlatnonzero(a: NdArray) -> List<int>
```

Return flat 0 based indices of all nonzero elements, matching NumPy flatnonzero.

Parameters:
- `a`: Input NdArray.

Returns: List of flat integer indices where element != 0.0.

### `ndArgwhere`

```up
func ndArgwhere(a: NdArray) -> List<List<int>>
```

Return the N-D coordinate tuples of all nonzero elements, matching NumPy argwhere.

Parameters:
- `a`: Input NdArray.

Returns: List of coordinate lists (each of length a.ndim()).

### `ndNonzero`

```up
func ndNonzero(a: NdArray) -> List<List<int>>
```

Return per-axis index arrays of all nonzero elements, matching NumPy nonzero.

Parameters:
- `a`: Input NdArray.

Returns: List of ndim lists, where entry d holds the axis-d indices of nonzero elements.

### `ndPut`

```up
func ndPut(a: NdArray, indices: List<int>, values: List<float>) -> NdArray
```

Return a copy of an NdArray with specified flat indices replaced by given values, matching NumPy put.

Parameters:
- `a`: Source NdArray.
- `indices`: Flat element indices (supports negative indexing).
- `values`: Replacement values (cycled if shorter than indices).

Returns: Updated NdArray preserving a.shape.

### `ndChoose`

```up
func ndChoose(indices: List<int>, choices: List<NdArray>) -> NdArray
```

Construct an array by selecting elements from a list of choice arrays according to an index list, matching NumPy choose.

Parameters:
- `indices`: Choice index per element position.
- `choices`: List of NdArrays to select from.

Returns: 1D NdArray of chosen elements.

### `ndSelect`

```up
func ndSelect(conds: List<NdArray>, choices: List<NdArray>, defaultVal: float = 0.0) -> NdArray
```

Select elements from a list of choice arrays according to a list of condition masks, matching NumPy select.

Parameters:
- `conds`: List of condition mask NdArrays (first nonzero condition wins).
- `choices`: Matching list of choice NdArrays.
- `defaultVal`: Fallback value where no condition holds (default 0.0).

Returns: NdArray of selected values.

### `ndParseSliceInt`

```up
func ndParseSliceInt(s: str, fullSpec: str) -> int
```

Parse a single integer token from a slice expression component.

Parameters:
- `s`: Trimmed numeric token string.
- `fullSpec`: Full slice specification string for diagnostics.

Returns: Parsed integer value.

### `ndBroadcastView`

```up
func ndBroadcastView(a: NdArray, targetShape: List<int>) -> NdArray
```

Return a zero-copy O(1) broadcast view of an NdArray to targetShape via stride-0 expansion.

Parameters:
- `a`: Source NdArray.
- `targetShape`: Destination shape compatible with a.shape.

Returns: Zero-copy broadcast NdArray view.

### `NdArray.sliceSpec`

```up
func NdArray.sliceSpec(spec: str) -> NdArray
```

Slice an NdArray using a NumPy-style string specification returning a zero-copy strided view. Supports full axes (":"), start:stop:step ranges, negative steps ("::-1"), single integer indices (dropping that axis), Ellipsis ("..."), and "newaxis"/"None" (inserting a length-1 axis).

Parameters:
- `spec`: Comma-separated slice expression (for example "..., ::-1, 1:4:2").

Returns: Zero-copy strided NdArray view sharing backing memory.

```up
v = ndArange(0.0, 12.0, 1.0).reshape([3, 4]).sliceSpec("::-1, 1:3")
```

### `NdArray.fancyIndex`

```up
func NdArray.fancyIndex(axis: int, indices: List<int>) -> NdArray
```

Gather elements along a specified axis using an integer index list (NumPy fancy indexing).

Parameters:
- `axis`: Target axis (supports negative indexing).
- `indices`: List of integer indices along axis (supports negative indices).

Returns: Contiguous NdArray with axis replaced by len(indices).

### `ndFancyIndex2D`

```up
func ndFancyIndex2D(a: NdArray, rows: List<int>, cols: List<int>) -> NdArray
```

Extract elements from a 2D NdArray at paired (rows[k], cols[k]) coordinates (NumPy A[rows, cols]).

Parameters:
- `a`: Source 2D NdArray.
- `rows`: Row index list.
- `cols`: Column index list of the same length as rows.

Returns: 1D NdArray of gathered values.

### `NdArray.maskGet`

```up
func NdArray.maskGet(mask: NdArray) -> NdArray
```

Return a 1D NdArray of elements selected where boolean mask is nonzero (strict N-D shape match).

Parameters:
- `mask`: NdArray with identical shape to this array (nonzero entries select elements).

Returns: 1D NdArray containing the selected elements in row-major order.

### `NdArray.maskSet`

```up
func NdArray.maskSet(mask: NdArray, values: NdArray) -> NdArray
```

Return a copy of this array with masked positions replaced by values from a 1D replacement array.

Parameters:
- `mask`: Boolean mask NdArray with the same shape as this array.
- `values`: Replacement values (length must equal number of nonzero entries in mask, or 1).

Returns: Updated contiguous NdArray.

### `NdArray.maskFill`

```up
func NdArray.maskFill(mask: NdArray, value: float) -> NdArray
```

Return a copy of this array with masked positions filled with a scalar constant.

Parameters:
- `mask`: Boolean mask NdArray with the same shape as this array.
- `value`: Scalar replacement value.

Returns: Updated contiguous NdArray.

### `NdArray.zerosLike`

```up
func NdArray.zerosLike() -> NdArray
```

Return a zero-filled NdArray matching this array's shape.

Returns: Zero-initialized NdArray with the same shape.

### `NdArray.onesLike`

```up
func NdArray.onesLike() -> NdArray
```

Return a ones-filled NdArray matching this array's shape.

Returns: One-initialized NdArray with the same shape.

### `NdArray.fullLike`

```up
func NdArray.fullLike(val: float) -> NdArray
```

Return an NdArray filled with val matching this array's shape.

Parameters:
- `val`: Constant fill value.

Returns: Constant-filled NdArray with the same shape.

### `NdArray.broadcastTo`

```up
func NdArray.broadcastTo(targetShape: List<int>) -> NdArray
```

Broadcast this array to targetShape, materializing a contiguous array.

Parameters:
- `targetShape`: Destination shape compatible under NumPy rules.

Returns: Broadcasted contiguous NdArray.

### `NdArray.broadcastWith`

```up
func NdArray.broadcastWith(other: NdArray) -> List<NdArray>
```

Broadcast this array and other to their common broadcasted shape.

Parameters:
- `other`: Second NdArray operand.

Returns: Two-element List<NdArray> sharing the broadcasted shape.

### `NdArray.concat`

```up
func NdArray.concat(other: NdArray, axis: int = 0) -> NdArray
```

Concatenate this array with other along the given axis.

Parameters:
- `other`: Array to append along axis.
- `axis`: Concatenation axis (default 0).

Returns: Concatenated NdArray.

### `NdArray.vstack`

```up
func NdArray.vstack(other: NdArray) -> NdArray
```

Stack this array and other vertically along axis 0.

Parameters:
- `other`: Bottom NdArray.

Returns: Vertically stacked 2D NdArray.

### `NdArray.hstack`

```up
func NdArray.hstack(other: NdArray) -> NdArray
```

Stack this array and other horizontally along the trailing axis.

Parameters:
- `other`: Right NdArray.

Returns: Horizontally stacked NdArray.

### `NdArray.dstack`

```up
func NdArray.dstack(other: NdArray) -> NdArray
```

Stack this array and other depth-wise along axis 2.

Parameters:
- `other`: Second NdArray.

Returns: Depth-stacked 3D NdArray.

### `NdArray.columnStack`

```up
func NdArray.columnStack(other: NdArray) -> NdArray
```

Stack two 1D or 2D arrays as columns into a 2D NdArray.

Parameters:
- `other`: Second column NdArray.

Returns: Column-stacked 2D NdArray.

### `NdArray.take`

```up
func NdArray.take(indices: List<int>) -> NdArray
```

Gather elements at flat indices into a 1D NdArray.

Parameters:
- `indices`: Flat integer positions.

Returns: 1D NdArray of gathered elements.

### `NdArray.tile`

```up
func NdArray.tile(reps: int) -> NdArray
```

Repeat this array reps times along axis 0.

Parameters:
- `reps`: Repetition count.

Returns: Tiled NdArray.

### `NdArray.repeat`

```up
func NdArray.repeat(repeats: int, axis: int = -999) -> NdArray
```

Repeat each element repeats times along the given axis (or flattened when axis is -999).

Parameters:
- `repeats`: Repetition factor per element.
- `axis`: Optional target axis (default -999 for flattened repeat).

Returns: Repeated NdArray.

### `NdArray.pad1D`

```up
func NdArray.pad1D(padBefore: int, padAfter: int, val: float = 0.0) -> NdArray
```

Pad a 1D array on both ends with a constant value.

Parameters:
- `padBefore`: Elements to prepend.
- `padAfter`: Elements to append.
- `val`: Constant fill value (default 0.0).

Returns: Padded 1D NdArray.

### `NdArray.pad2D`

```up
func NdArray.pad2D(padTop: int, padBottom: int, padLeft: int, padRight: int, val: float = 0.0) -> NdArray
```

Pad a 2D array on all four borders with a constant value.

Parameters:
- `padTop`: Rows prepended at top.
- `padBottom`: Rows appended at bottom.
- `padLeft`: Columns prepended at left.
- `padRight`: Columns appended at right.
- `val`: Constant fill value (default 0.0).

Returns: Padded 2D NdArray.

### `NdArray.selectWhere`

```up
func NdArray.selectWhere(a: NdArray, b: NdArray) -> NdArray
```

Select elements from a where this mask is nonzero, or from b otherwise.

Parameters:
- `a`: True-branch NdArray.
- `b`: False-branch NdArray.

Returns: Elementwise selected NdArray.

```up
m = [1.0, 6.0, 3.0].toNdArray()
out = m.gtScalar(4.0).selectWhere(m.fullLike(4.0), m)
```

### `NdArray.maskSelect`

```up
func NdArray.maskSelect(mask: NdArray) -> NdArray
```

Extract all elements where mask is nonzero into a 1D NdArray.

Parameters:
- `mask`: Boolean-like 0.0/1.0 mask NdArray.

Returns: 1D NdArray of selected elements.

### `NdArray.split`

```up
func NdArray.split(sections: int, axis: int = 0) -> List<NdArray>
```

Split this array into equal-sized sections along axis.

Parameters:
- `sections`: Number of equal partitions.
- `axis`: Split axis (default 0).

Returns: List of partitioned NdArrays.

### `NdArray.arraySplit`

```up
func NdArray.arraySplit(sections: int, axis: int = 0) -> List<NdArray>
```

Split this array into sections along axis, allowing near-equal chunk sizes.

Parameters:
- `sections`: Number of partitions.
- `axis`: Split axis (default 0).

Returns: List of partitioned NdArrays.

### `NdArray.hsplit`

```up
func NdArray.hsplit(sections: int) -> List<NdArray>
```

Split a 2D array horizontally into sections along columns.

Parameters:
- `sections`: Number of column chunks.

Returns: List of 2D NdArray slices.

### `NdArray.vsplit`

```up
func NdArray.vsplit(sections: int) -> List<NdArray>
```

Split a 2D array vertically into sections along rows.

Parameters:
- `sections`: Number of row chunks.

Returns: List of 2D NdArray slices.

### `NdArray.flatnonzero`

```up
func NdArray.flatnonzero() -> List<int>
```

Return flat indices of all nonzero elements in this array.

Returns: List of 0-based flat indices.

### `NdArray.argwhere`

```up
func NdArray.argwhere() -> List<List<int>>
```

Return multi-dimensional coordinate tuples for all nonzero elements.

Returns: List of coordinate lists matching ndim().

### `NdArray.nonzero`

```up
func NdArray.nonzero() -> List<List<int>>
```

Return per-axis index lists for all nonzero elements (NumPy nonzero convention).

Returns: List of ndim() parallel index lists.

### `NdArray.put`

```up
func NdArray.put(indices: List<int>, values: List<float>) -> NdArray
```

Return a copy of this array with flat indices replaced by values.

Parameters:
- `indices`: Flat target positions.
- `values`: Replacement float64 values.

Returns: Updated NdArray copy.

### `NdArray.fancyIndex2D`

```up
func NdArray.fancyIndex2D(rows: List<int>, cols: List<int>) -> NdArray
```

Gather paired (row, col) coordinates from a 2D NdArray into a 1D result.

Parameters:
- `rows`: Row index list.
- `cols`: Matching column index list.

Returns: 1D NdArray of gathered entries.

### `NdArray.meshgrid`

```up
func NdArray.meshgrid(other: NdArray) -> Meshgrid2D
```

Build a 2D coordinate meshgrid from this 1D x-vector and another 1D y-vector.

Parameters:
- `other`: 1D y-coordinate NdArray.

Returns: Meshgrid2D holding xx and yy grids.

### `[NdArray].concat`

```up
func [NdArray].concat(axis: int = 0) -> NdArray
```

Concatenate a list of NdArrays along the given axis.

Parameters:
- `axis`: Concatenation axis (default 0).

Returns: Concatenated NdArray.

### `[NdArray].stack`

```up
func [NdArray].stack() -> NdArray
```

Stack a list of equal-shape NdArrays along a new leading axis 0.

Returns: Stacked NdArray of rank ndim + 1.

### `[NdArray].choose`

```up
func [NdArray].choose(indices: List<int>) -> NdArray
```

Select elements from this list of choice NdArrays according to per-element indices.

Parameters:
- `indices`: Per-element index into this choice list.

Returns: Selected NdArray.

### `[NdArray].select`

```up
func [NdArray].select(choices: List<NdArray>, defaultVal: float = 0.0) -> NdArray
```

Evaluate a prioritized list of condition masks against matching choice arrays with fallback defaultVal.

Parameters:
- `choices`: Matching list of value NdArrays.
- `defaultVal`: Fallback scalar where no condition is nonzero (default 0.0).

Returns: Selected NdArray.

<a id="ops"></a>
## Elementwise Ops, Reductions, and Einsum

General N-D strided broadcasting arithmetic, transcendental ufuncs, comparisons, axis reductions, sorting/sets/histograms, and N-D einsum contraction engine with greedy path planning.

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

### `ndStridedBroadcastPair`

```up
func ndStridedBroadcastPair(a: NdArray, b: NdArray, op: int) -> NdArray
```

Evaluate a binary arithmetic operation over arbitrary N-D broadcasted strided views without materializing intermediate copies. Uses zero-copy stride-0 broadcast views and tight inner-axis loops for 0D, 1D, 2D, 3D, and higher-rank tensors.

Parameters:
- `a`: Left operand NdArray.
- `b`: Right operand NdArray.
- `op`: Operation code: 0 add, 1 sub, 2 mul, 3 div, 4 pow.

Returns: Result NdArray with broadcasted shape.

### `ndFastPair`

```up
func ndFastPair(a: NdArray, b: NdArray, op: int) -> NdArray
```

Dispatch a binary elementwise arithmetic op using contiguous SIMD, 2D row broadcast, or zero-copy N-D strided broadcast.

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

Add a scalar constant to every element of an NdArray via <4 x double> SIMD.

Parameters:
- `a`: Input NdArray.
- `s`: Scalar addend.

Returns: Shifted NdArray.

### `ndSubScalar`

```up
func ndSubScalar(a: NdArray, s: float) -> NdArray
```

Subtract a scalar constant from every element of an NdArray via <4 x double> SIMD.

Parameters:
- `a`: Input NdArray.
- `s`: Scalar subtrahend.

Returns: Shifted NdArray.

### `ndMulScalar`

```up
func ndMulScalar(a: NdArray, s: float) -> NdArray
```

Multiply every element of an NdArray by a scalar factor via accel_simd <4 x double> scaling.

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

Compute fused elementwise multiply-add a * b + c with 3 way broadcasting via accel_simd FMA.

Parameters:
- `a`: First multiplicand.
- `b`: Second multiplicand.
- `c`: Addend array.

Returns: Broadcasted NdArray containing a * b + c.

### `ndNeg`

```up
func ndNeg(a: NdArray) -> NdArray
```

Negate every element of an NdArray (-a) via accel_simd.

Parameters:
- `a`: Input NdArray.

Returns: Negated NdArray.

### `ndAbs`

```up
func ndAbs(a: NdArray) -> NdArray
```

Compute the elementwise absolute value |a| via accel_simd.

Parameters:
- `a`: Input NdArray.

Returns: Non-negative NdArray.

### `ndClip`

```up
func ndClip(a: NdArray, lo: float, hi: float) -> NdArray
```

Clamp every element of an NdArray into the closed interval [lo, hi] via accel_simd.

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

Compute elementwise square root sqrt(x) via accel_simd.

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

Compute elementwise rectified linear activation max(0.0, x) via accel_simd.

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

Check whether 2 equal-shape arrays agree within |a - b| <= atol + rtol * |b|.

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

Sum all elements of an NdArray via pure-up accel_simd 16-wide <4 x double> SIMD reduction.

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

Compute the variance of all elements with delta degrees of freedom ddof via <4 x double> SIMD.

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

Compute the Euclidean (L2 / Frobenius) norm sqrt(sum(x_i^2)) via accel_simd.

Parameters:
- `a`: Input NdArray.

Returns: Scalar L2 norm.

### `ndSumAxisKeepdims`

```up
func ndSumAxisKeepdims(a: NdArray, axis: int = -1, keepdims: bool = false) -> NdArray
```

Sum along an axis with optional keepdims retention.

Parameters:
- `a`: Input NdArray.
- `axis`: Reduction axis (supports negative indexing, default -1).
- `keepdims`: When true, keep the reduced axis with size 1 (default false).

Returns: Reduced NdArray.

### `ndMeanAxisKeepdims`

```up
func ndMeanAxisKeepdims(a: NdArray, axis: int = -1, keepdims: bool = false) -> NdArray
```

Mean along an axis with optional keepdims retention.

Parameters:
- `a`: Input NdArray.
- `axis`: Reduction axis (supports negative indexing, default -1).
- `keepdims`: When true, keep the reduced axis with size 1 (default false).

Returns: Reduced NdArray of means.

### `ndAverage`

```up
func ndAverage(a: NdArray, weights: NdArray) -> float
```

Compute the weighted average of an NdArray, matching NumPy average.

Parameters:
- `a`: Input NdArray.
- `weights`: Non-negative weights NdArray matching a.size.

Returns: Weighted mean scalar.

### `ndDiffN`

```up
func ndDiffN(a: NdArray, n: int = 1) -> NdArray
```

Compute the n-th discrete forward difference along a 1D array, matching NumPy diff(a, n).

Parameters:
- `a`: Input NdArray (flattened).
- `n`: Order of difference (default 1).

Returns: 1D NdArray of length max(0, a.size - n).

### `ndEdiff1d`

```up
func ndEdiff1d(a: NdArray) -> NdArray
```

Compute the first differences between consecutive elements of a flattened array, matching NumPy ediff1d.

Parameters:
- `a`: Input NdArray.

Returns: 1D NdArray of first differences.

### `isNanVal`

```up
func isNanVal(x: float) -> bool
```

Test whether a single float64 value is IEEE 754 NaN.

Parameters:
- `x`: Float64 value.

Returns: True when x is NaN.

### `isInfVal`

```up
func isInfVal(x: float) -> bool
```

Test whether a single float64 value is positive or negative infinity.

Parameters:
- `x`: Float64 value.

Returns: True when |x| is infinite.

### `isFiniteVal`

```up
func isFiniteVal(x: float) -> bool
```

Test whether a single float64 value is finite (neither NaN nor infinite).

Parameters:
- `x`: Float64 value.

Returns: True when x is finite.

### `ndIsnan`

```up
func ndIsnan(a: NdArray) -> NdArray
```

Elementwise test for NaN returning a 0.0/1.0 mask, matching NumPy isnan.

Parameters:
- `a`: Input NdArray.

Returns: Mask NdArray with 1.0 where entries are NaN.

### `ndIsinf`

```up
func ndIsinf(a: NdArray) -> NdArray
```

Elementwise test for positive or negative infinity returning a 0.0/1.0 mask, matching NumPy isinf.

Parameters:
- `a`: Input NdArray.

Returns: Mask NdArray with 1.0 where entries are infinite.

### `ndIsfinite`

```up
func ndIsfinite(a: NdArray) -> NdArray
```

Elementwise test for finite numbers returning a 0.0/1.0 mask, matching NumPy isfinite.

Parameters:
- `a`: Input NdArray.

Returns: Mask NdArray with 1.0 where entries are finite.

### `ndNanToNum`

```up
func ndNanToNum(a: NdArray, nan: float = 0.0, posinf: float = 1e308, neginf: float = -1e308) -> NdArray
```

Replace NaN and +/-Inf entries with finite replacement numbers, matching NumPy nan_to_num.

Parameters:
- `a`: Input NdArray.
- `nan`: Replacement for NaN (default 0.0).
- `posinf`: Replacement for +Inf (default 1e308).
- `neginf`: Replacement for -Inf (default -1e308).

Returns: Sanitized NdArray.

### `ndNansum`

```up
func ndNansum(a: NdArray) -> float
```

Compute the sum of all non-NaN elements, matching NumPy nansum.

Parameters:
- `a`: Input NdArray.

Returns: Sum ignoring NaN values (0.0 if all NaN).

### `ndNanmean`

```up
func ndNanmean(a: NdArray) -> float
```

Compute the arithmetic mean of all non-NaN elements, matching NumPy nanmean.

Parameters:
- `a`: Input NdArray.

Returns: Mean ignoring NaN values.

### `ndNanvar`

```up
func ndNanvar(a: NdArray, ddof: int = 0) -> float
```

Compute the variance of all non-NaN elements, matching NumPy nanvar.

Parameters:
- `a`: Input NdArray.
- `ddof`: Delta degrees of freedom (default 0).

Returns: Variance ignoring NaN values.

### `ndNanstd`

```up
func ndNanstd(a: NdArray, ddof: int = 0) -> float
```

Compute the standard deviation of all non-NaN elements, matching NumPy nanstd.

Parameters:
- `a`: Input NdArray.
- `ddof`: Delta degrees of freedom (default 0).

Returns: Standard deviation ignoring NaN values.

### `ndNanmin`

```up
func ndNanmin(a: NdArray) -> float
```

Compute the minimum of all non-NaN elements, matching NumPy nanmin.

Parameters:
- `a`: Input NdArray.

Returns: Minimum non-NaN value.

### `ndNanmax`

```up
func ndNanmax(a: NdArray) -> float
```

Compute the maximum of all non-NaN elements, matching NumPy nanmax.

Parameters:
- `a`: Input NdArray.

Returns: Maximum non-NaN value.

### `ndSortQsortRange`

```up
func ndSortQsortRange(a: List<float>, lo0: int, hi0: int) -> nil
```

Sort a float64 subrange [lo0, hi0] in place via iterative median-of-3 quicksort with insertion-sort tail.

Parameters:
- `a`: Mutable list of float64 values.
- `lo0`: Inclusive start index.
- `hi0`: Inclusive end index.

### `ndSortCopy`

```up
func ndSortCopy(vals: List<float>) -> List<float>
```

Return an ascending sorted copy of a List<float> via L2-friendly bucket scatter + median-of-3 quicksort/insertion sort.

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

Compute the unbiased sample covariance between 2 equal-length arrays.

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

### `ndArgsort`

```up
func ndArgsort(a: NdArray) -> List<int>
```

Return the indices that would sort a flattened array in ascending order. Uses bottom-up merge sort for O(n log n) guaranteed runtime and stable ordering.

Parameters:
- `a`: Input NdArray.

Returns: List of 0 based integer indices sorting a in ascending order.

```up
order = ndArgsort(ndVec([30.0, 10.0, 20.0]))
```

### `ndSort`

```up
func ndSort(a: NdArray) -> NdArray
```

Return a new sorted 1D NdArray in ascending order, matching NumPy sort.

Parameters:
- `a`: Input NdArray.

Returns: Sorted 1D NdArray.

### `ndPartition`

```up
func ndPartition(a: NdArray, kth: int) -> NdArray
```

Partition a flattened array so that element kth is in its final sorted position, matching NumPy partition.

Parameters:
- `a`: Input NdArray.
- `kth`: Pivot index in [0, a.size).

Returns: Partitioned 1D NdArray.

### `ndArgpartition`

```up
func ndArgpartition(a: NdArray, kth: int) -> List<int>
```

Return indices that partition a flattened array around position kth, matching NumPy argpartition.

Parameters:
- `a`: Input NdArray.
- `kth`: Pivot index in [0, a.size).

Returns: Partitioning index list.

### `ndSearchsorted`

```up
func ndSearchsorted(sortedArr: NdArray, values: NdArray, searchSide: str = "left") -> List<int>
```

Find insertion indices to maintain sorted order in a 1D ascending array, matching NumPy searchsorted.

Parameters:
- `sortedArr`: 1D ascending sorted NdArray.
- `values`: Query values NdArray.
- `searchSide`: Either "left" (first index >= v) or "right" (first index > v).

Returns: List of insertion indices for each query value.

### `UniqueResult`

```up
class UniqueResult
```

Structured result from ndUniqueCounts containing sorted unique values, occurrence counts, and inverse mapping.

Fields:
- `values: NdArray`
- `counts: List<int>`
- `inverse: List<int>`

### `UniqueResult.init`

```up
func UniqueResult.init(values: NdArray, counts: List<int>, inverse: List<int>) -> UniqueResult
```

Initialize a UniqueResult container.

Parameters:
- `values`: Sorted 1D NdArray of unique values.
- `counts`: Occurrence count of each unique value.
- `inverse`: Index list reconstructing the original flattened array from values.

### `ndUniqueCounts`

```up
func ndUniqueCounts(a: NdArray) -> UniqueResult
```

Compute sorted unique values, counts, and inverse reconstruction indices, matching NumPy unique.

Parameters:
- `a`: Input NdArray.

Returns: UniqueResult containing values, counts, and inverse indices.

### `ndUnique`

```up
func ndUnique(a: NdArray) -> NdArray
```

Return the sorted unique elements of an NdArray as a 1D NdArray, matching NumPy unique.

Parameters:
- `a`: Input NdArray.

Returns: Sorted 1D NdArray of unique values.

### `ndBincount`

```up
func ndBincount(a: NdArray, minlength: int = 0) -> List<int>
```

Count occurrences of each non-negative integer value in a 1D array, matching NumPy bincount.

Parameters:
- `a`: Input NdArray of non-negative integer-valued floats.
- `minlength`: Minimum length of the output count list (default 0).

Returns: List of integer bin counts.

### `ndDigitize`

```up
func ndDigitize(x: NdArray, bins: NdArray, right: bool = false) -> List<int>
```

Return the indices of the bins to which each value in x belongs, matching NumPy digitize.

Parameters:
- `x`: Input values NdArray.
- `bins`: Monotonically increasing 1D bin edges NdArray.
- `right`: When true, intervals include the right edge (default false).

Returns: List of integer bin indices.

### `Histogram2DResult`

```up
class Histogram2DResult
```

Structured result from ndHistogram2d containing 2D bin counts and X/Y bin edge vectors.

Fields:
- `counts: NdArray`
- `xEdges: NdArray`
- `yEdges: NdArray`

### `Histogram2DResult.init`

```up
func Histogram2DResult.init(counts: NdArray, xEdges: NdArray, yEdges: NdArray) -> Histogram2DResult
```

Initialize a Histogram2DResult container.

Parameters:
- `counts`: 2D NdArray of shape [binsX, binsY] holding bin frequencies.
- `xEdges`: 1D NdArray of length binsX + 1.
- `yEdges`: 1D NdArray of length binsY + 1.

### `ndHistogram2d`

```up
func ndHistogram2d(x: NdArray, y: NdArray, binsX: int, binsY: int) -> Histogram2DResult
```

Compute the bi-dimensional histogram of 2 equal-length sample vectors, matching NumPy histogram2d.

Parameters:
- `x`: First sample NdArray.
- `y`: Second sample NdArray matching x.size.
- `binsX`: Number of X bins (> 0).
- `binsY`: Number of Y bins (> 0).

Returns: Histogram2DResult with 2D counts and X/Y bin edges.

### `ndCovMatrix`

```up
func ndCovMatrix(m: NdArray, ddof: int = 1) -> NdArray
```

Estimate the full [variables, variables] covariance matrix where each row of m is a variable, matching NumPy cov.

Parameters:
- `m`: 2D NdArray of shape [vars, observations].
- `ddof`: Delta degrees of freedom (default 1 for unbiased sample covariance).

Returns: Symmetric 2D covariance NdArray of shape [vars, vars].

### `ndCorrcoefMatrix`

```up
func ndCorrcoefMatrix(m: NdArray) -> NdArray
```

Compute the Pearson correlation coefficient matrix where each row of m is a variable, matching NumPy corrcoef.

Parameters:
- `m`: 2D NdArray of shape [vars, observations].

Returns: Symmetric 2D correlation NdArray of shape [vars, vars] with 1.0 on the diagonal.

### `ndNanmedian`

```up
func ndNanmedian(a: NdArray) -> float
```

Compute the median of all non-NaN elements, matching NumPy nanmedian.

Parameters:
- `a`: Input NdArray.

Returns: Median non-NaN value.

### `ndIntersect1d`

```up
func ndIntersect1d(a: NdArray, b: NdArray) -> NdArray
```

Find the sorted intersection of 2 arrays, matching NumPy intersect1d.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: Sorted 1D NdArray of common unique values.

### `ndUnion1d`

```up
func ndUnion1d(a: NdArray, b: NdArray) -> NdArray
```

Find the sorted union of 2 arrays, matching NumPy union1d.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: Sorted 1D NdArray of unique values present in either array.

### `ndSetdiff1d`

```up
func ndSetdiff1d(a: NdArray, b: NdArray) -> NdArray
```

Find sorted unique values in a that are not present in b, matching NumPy setdiff1d.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray to exclude.

Returns: Sorted 1D NdArray of elements in a \ b.

### `ndIsin`

```up
func ndIsin(a: NdArray, testElements: NdArray) -> NdArray
```

Test elementwise membership of a in testElements, returning a 0.0/1.0 mask, matching NumPy isin.

Parameters:
- `a`: Input NdArray.
- `testElements`: Reference NdArray of allowed values.

Returns: Mask NdArray matching a.shape with 1.0 where element is in testElements.

### `EinsumSpec`

```up
class EinsumSpec
```

Parsed representation of an einsum subscript specification.

Fields:
- `inputs: List<str>`
- `output: str`
- `hasEllipsis: bool`

### `EinsumSpec.init`

```up
func EinsumSpec.init(inputs: List<str>, output: str, hasEllipsis: bool) -> EinsumSpec
```

Initialize an EinsumSpec container.

Parameters:
- `inputs`: Normalized per-operand subscript strings.
- `output`: Normalized output subscript string.
- `hasEllipsis`: True when Ellipsis (...) appeared in the expression.

### `einsumParseSpec`

```up
func einsumParseSpec(rawInputs: List<str>, rawOutput: str, explicitOut: bool, operands: List<NdArray>) -> EinsumSpec
```

Replace Ellipsis (...) in subscript strings with synthetic broadcast index labels from unused ASCII letters.

Parameters:
- `rawInputs`: Raw per-operand subscript strings.
- `rawOutput`: Raw output subscript string (empty if implicit).
- `explicitOut`: True when "->" was present in the expression.
- `operands`: Operand NdArrays.

Returns: Normalized EinsumSpec with concrete single-character labels per axis.

### `einsumUnary`

```up
func einsumUnary(a: NdArray, subIn: str, subOut: str) -> NdArray
```

Reduce repeated indices (trace/diagonal) and sum unreferenced indices on a single operand.

Parameters:
- `a`: Input NdArray.
- `subIn`: Input subscript string matching a.ndim().
- `subOut`: Target output subscript string (unique characters subset of subIn).

Returns: Reduced/transposed NdArray matching subOut.

### `einsumUniqueChars`

```up
func einsumUniqueChars(s: str) -> str
```

Extract unique characters in string order from a subscript string.

Parameters:
- `s`: Input subscript string.

Returns: Subscript string containing each distinct character once.

### `einsumBinary`

```up
func einsumBinary(a: NdArray, subA: str, b: NdArray, subB: str, subOut: str) -> NdArray
```

Contract two NdArrays along arbitrary subscripts by lowering to batched/dense BLIS SIMD GEMM. Reduces any repeated/unreferenced indices first, permutes operands into [batch, free, contract] layout, multiplies via ndMatmul, and permutes into subOut order.

Parameters:
- `a`: First NdArray.
- `subA`: Subscript string for a.
- `b`: Second NdArray.
- `subB`: Subscript string for b.
- `subOut`: Target output subscript string.

Returns: Contracted NdArray.

### `ndEinsumPath`

```up
func ndEinsumPath(subscripts: str, operands: List<NdArray>) -> List<List<int>>
```

Plan a greedy minimum-FLOP pairwise contraction sequence for multi-operand einsum expressions.

Parameters:
- `subscripts`: Einstein summation notation string with N >= 2 comma-separated inputs.
- `operands`: List of NdArray operands matching the subscripts.

Returns: List of [i, j] index pairs describing the greedy contraction order (indexed into the active list).

### `ndEinsumList`

```up
func ndEinsumList(subscripts: str, operands: List<NdArray>) -> NdArray
```

Evaluate an arbitrary multi-operand Einstein summation contraction with greedy optimal path planning. Supports 1, 2, or N operands, arbitrary N-D tensors, explicit or implicit output notation, Ellipsis (...) batch broadcasting, repeated trace/diagonal indices, and GEMM lowering.

Parameters:
- `subscripts`: Einstein summation notation string (for example "ij,jk,kl->il" or "...ij,...jk->...ik").
- `operands`: Non-empty list of NdArray operands.

Returns: Resulting contracted NdArray.

### `ndEinsum`

```up
func ndEinsum(subscripts: str, a: NdArray, b: NdArray) -> NdArray
```

Evaluate an Einstein summation contraction on 1 or 2 NdArrays with BLIS SIMD fast paths and general N-D fallback. Supports arbitrary N-D subscripts (including Ellipsis "...", repeated trace/diagonal indices, implicit and explicit "->" output) while accelerating common 2D/batched patterns directly.

Parameters:
- `subscripts`: Einstein summation notation string.
- `a`: First NdArray operand.
- `b`: Second NdArray operand (pass a for unary contractions).

Returns: Resulting contracted NdArray.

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
func NdArray.std(ddof: int = 0) -> float
```

Fluent standard deviation wrapper calling ndStd(this, ddof) with default population ddof = 0.

Parameters:
- `ddof`: Delta degrees of freedom (0 population, 1 sample, default 0).

Returns: Scalar standard deviation.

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

### `NdArray.pow`

```up
func NdArray.pow(other: NdArray) -> NdArray
```

Fluent elementwise power wrapper calling ndPow(this, other).

Parameters:
- `other`: Exponent NdArray.

Returns: Broadcasted power NdArray.

### `NdArray.addScalar`

```up
func NdArray.addScalar(s: float) -> NdArray
```

Fluent scalar addition wrapper calling ndAddScalar(this, s).

Parameters:
- `s`: Scalar addend.

Returns: Shifted NdArray.

### `NdArray.subScalar`

```up
func NdArray.subScalar(s: float) -> NdArray
```

Fluent scalar subtraction wrapper calling ndSubScalar(this, s).

Parameters:
- `s`: Scalar subtrahend.

Returns: Shifted NdArray.

### `NdArray.mulScalar`

```up
func NdArray.mulScalar(s: float) -> NdArray
```

Fluent scalar multiplication wrapper calling ndMulScalar(this, s).

Parameters:
- `s`: Scalar multiplier.

Returns: Scaled NdArray.

### `NdArray.divScalar`

```up
func NdArray.divScalar(s: float) -> NdArray
```

Fluent scalar division wrapper calling ndDivScalar(this, s).

Parameters:
- `s`: Nonzero scalar divisor.

Returns: Scaled NdArray.

### `NdArray.powScalar`

```up
func NdArray.powScalar(p: float) -> NdArray
```

Fluent scalar power wrapper calling ndPowScalar(this, p).

Parameters:
- `p`: Scalar exponent.

Returns: Power NdArray.

### `NdArray.neg`

```up
func NdArray.neg() -> NdArray
```

Fluent unary negation wrapper calling ndNeg(this).

Returns: Negated NdArray.

### `NdArray.abs`

```up
func NdArray.abs() -> NdArray
```

Fluent elementwise absolute value wrapper calling ndAbs(this).

Returns: Non-negative NdArray.

### `NdArray.clip`

```up
func NdArray.clip(lo: float, hi: float) -> NdArray
```

Fluent elementwise clamping wrapper calling ndClip(this, lo, hi).

Parameters:
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.

Returns: Clamped NdArray.

### `NdArray.exp`

```up
func NdArray.exp() -> NdArray
```

Fluent exponential wrapper calling ndExp(this).

Returns: Exponential NdArray.

### `NdArray.log`

```up
func NdArray.log() -> NdArray
```

Fluent natural logarithm wrapper calling ndLog(this).

Returns: Natural log NdArray.

### `NdArray.log2`

```up
func NdArray.log2() -> NdArray
```

Fluent base-2 logarithm wrapper calling ndLog2(this).

Returns: Base-2 log NdArray.

### `NdArray.log10`

```up
func NdArray.log10() -> NdArray
```

Fluent base-10 logarithm wrapper calling ndLog10(this).

Returns: Base-10 log NdArray.

### `NdArray.sqrt`

```up
func NdArray.sqrt() -> NdArray
```

Fluent square root wrapper calling ndSqrt(this).

Returns: Square root NdArray.

### `NdArray.sin`

```up
func NdArray.sin() -> NdArray
```

Fluent sine wrapper calling ndSin(this).

Returns: Sine NdArray.

### `NdArray.cos`

```up
func NdArray.cos() -> NdArray
```

Fluent cosine wrapper calling ndCos(this).

Returns: Cosine NdArray.

### `NdArray.tan`

```up
func NdArray.tan() -> NdArray
```

Fluent tangent wrapper calling ndTan(this).

Returns: Tangent NdArray.

### `NdArray.sinh`

```up
func NdArray.sinh() -> NdArray
```

Fluent hyperbolic sine wrapper calling ndSinh(this).

Returns: Sinh NdArray.

### `NdArray.cosh`

```up
func NdArray.cosh() -> NdArray
```

Fluent hyperbolic cosine wrapper calling ndCosh(this).

Returns: Cosh NdArray.

### `NdArray.tanh`

```up
func NdArray.tanh() -> NdArray
```

Fluent hyperbolic tangent wrapper calling ndTanh(this).

Returns: Tanh NdArray.

### `NdArray.erf`

```up
func NdArray.erf() -> NdArray
```

Fluent error function wrapper calling ndErf(this).

Returns: Erf NdArray.

### `NdArray.floor`

```up
func NdArray.floor() -> NdArray
```

Fluent floor wrapper calling ndFloor(this).

Returns: Floored NdArray.

### `NdArray.ceil`

```up
func NdArray.ceil() -> NdArray
```

Fluent ceiling wrapper calling ndCeil(this).

Returns: Ceiled NdArray.

### `NdArray.round`

```up
func NdArray.round() -> NdArray
```

Fluent rounding wrapper calling ndRound(this).

Returns: Rounded NdArray.

### `NdArray.sign`

```up
func NdArray.sign() -> NdArray
```

Fluent sign wrapper calling ndSign(this).

Returns: Sign NdArray.

### `NdArray.softplus`

```up
func NdArray.softplus() -> NdArray
```

Fluent softplus activation wrapper calling ndSoftplus(this).

Returns: Softplus NdArray.

### `NdArray.map`

```up
func NdArray.map(f: (float) -> float) -> NdArray
```

Apply a trailing block lambda elementwise to every entry of this NdArray.

Parameters:
- `f`: Element transform function (float) -> float.

Returns: New NdArray with the same shape containing f(x) for each element x.

```up
doubled = [1.0, 2.0, 3.0].toNdArray().map { it * 2.0 }
```

### `NdArray.whereMask`

```up
func NdArray.whereMask(pred: (float) -> bool) -> NdArray
```

Produce a 0.0/1.0 mask NdArray by evaluating a predicate block lambda on each element.

Parameters:
- `pred`: Element predicate (float) -> bool.

Returns: Mask NdArray with 1.0 where pred(x) is true and 0.0 otherwise.

```up
mask = [-1.0, 2.0, -3.0, 4.0].toNdArray().whereMask { it > 0.0 }
```

### `NdArray.filter`

```up
func NdArray.filter(pred: (float) -> bool) -> NdArray
```

Extract elements matching a predicate block lambda into a 1D NdArray.

Parameters:
- `pred`: Element predicate (float) -> bool.

Returns: 1D NdArray containing only elements for which pred(x) is true.

```up
pos = [-1.0, 2.0, -3.0, 4.0].toNdArray().filter { it > 0.0 }
```

### `NdArray.reduce`

```up
func NdArray.reduce(initVal: float, f: (float, float) -> float) -> float
```

Fold all elements of this NdArray from left to right using an initial accumulator and binary lambda.

Parameters:
- `initVal`: Initial accumulator value.
- `f`: Binary reducer (acc, x) -> nextAcc.

Returns: Final reduced float64 scalar.

### `NdArray.sumAxis`

```up
func NdArray.sumAxis(axis: int = -1, keepdims: bool = false) -> NdArray
```

Fluent axis sum with optional keepdims retention.

Parameters:
- `axis`: Reduction axis (default -1).
- `keepdims`: Retain reduced axis with size 1 when true (default false).

Returns: Reduced NdArray.

### `NdArray.meanAxis`

```up
func NdArray.meanAxis(axis: int = -1, keepdims: bool = false) -> NdArray
```

Fluent axis mean with optional keepdims retention.

Parameters:
- `axis`: Reduction axis (default -1).
- `keepdims`: Retain reduced axis with size 1 when true (default false).

Returns: Reduced NdArray of means.

### `NdArray.var`

```up
func NdArray.var(ddof: int = 0) -> float
```

Fluent variance wrapper calling ndVar(this, ddof).

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Scalar variance.

### `NdArray.min`

```up
func NdArray.min() -> float
```

Fluent minimum scalar wrapper calling ndMin(this).

Returns: Minimum scalar value.

### `NdArray.max`

```up
func NdArray.max() -> float
```

Fluent maximum scalar wrapper calling ndMax(this).

Returns: Maximum scalar value.

### `NdArray.argmin`

```up
func NdArray.argmin() -> int
```

Fluent flat argmin wrapper calling ndArgmin(this).

Returns: Zero-based flat index of minimum element.

### `NdArray.argmax`

```up
func NdArray.argmax() -> int
```

Fluent flat argmax wrapper calling ndArgmax(this).

Returns: Zero-based flat index of maximum element.

### `NdArray.prod`

```up
func NdArray.prod() -> float
```

Fluent product reduction wrapper calling ndProd(this).

Returns: Scalar product of all elements.

### `NdArray.all`

```up
func NdArray.all() -> bool
```

Fluent boolean all-nonzero wrapper calling ndAll(this).

Returns: True if every element is nonzero.

### `NdArray.any`

```up
func NdArray.any() -> bool
```

Fluent boolean any-nonzero wrapper calling ndAny(this).

Returns: True if at least one element is nonzero.

### `NdArray.allclose`

```up
func NdArray.allclose(other: NdArray, atol: float = 1e-8, rtol: float = 1e-5) -> bool
```

Fluent elementwise tolerance comparison calling ndAllClose(this, other, atol, rtol).

Parameters:
- `other`: Reference NdArray.
- `atol`: Absolute tolerance (default 1e-8).
- `rtol`: Relative tolerance (default 1e-5).

Returns: True when shapes match and every element is within tolerance.

### `NdArray.cumsum`

```up
func NdArray.cumsum() -> NdArray
```

Fluent cumulative sum wrapper calling ndCumsum(this).

Returns: 1D NdArray of cumulative sums.

### `NdArray.cumprod`

```up
func NdArray.cumprod() -> NdArray
```

Fluent cumulative product wrapper calling ndCumprod(this).

Returns: 1D NdArray of cumulative products.

### `NdArray.sort`

```up
func NdArray.sort() -> NdArray
```

Fluent ascending sort wrapper calling ndSort(this).

Returns: Sorted 1D NdArray.

### `NdArray.argsort`

```up
func NdArray.argsort() -> List<int>
```

Fluent ascending argsort wrapper calling ndArgsort(this).

Returns: List of 0 based sorting indices.

### `NdArray.fma`

```up
func NdArray.fma(b: NdArray, c: NdArray) -> NdArray
```

Fluent fused multiply-add computing this * b + c elementwise.

Parameters:
- `b`: Multiplicand NdArray.
- `c`: Addend NdArray.

Returns: Broadcasted fused multiply-add NdArray.

### `NdArray.eq`

```up
func NdArray.eq(other: NdArray) -> NdArray
```

Fluent elementwise equality mask (1.0 where this == other, 0.0 otherwise).

Parameters:
- `other`: Right operand NdArray.

Returns: Mask NdArray.

### `NdArray.gt`

```up
func NdArray.gt(other: NdArray) -> NdArray
```

Fluent elementwise greater-than mask (1.0 where this > other, 0.0 otherwise).

Parameters:
- `other`: Right operand NdArray.

Returns: Mask NdArray.

### `NdArray.ge`

```up
func NdArray.ge(other: NdArray) -> NdArray
```

Fluent elementwise greater-or-equal mask (1.0 where this >= other, 0.0 otherwise).

Parameters:
- `other`: Right operand NdArray.

Returns: Mask NdArray.

### `NdArray.lt`

```up
func NdArray.lt(other: NdArray) -> NdArray
```

Fluent elementwise less-than mask (1.0 where this < other, 0.0 otherwise).

Parameters:
- `other`: Right operand NdArray.

Returns: Mask NdArray.

### `NdArray.le`

```up
func NdArray.le(other: NdArray) -> NdArray
```

Fluent elementwise less-or-equal mask (1.0 where this <= other, 0.0 otherwise).

Parameters:
- `other`: Right operand NdArray.

Returns: Mask NdArray.

### `NdArray.eqScalar`

```up
func NdArray.eqScalar(s: float) -> NdArray
```

Fluent elementwise scalar equality mask (1.0 where this == s, 0.0 otherwise).

Parameters:
- `s`: Scalar comparison value.

Returns: Mask NdArray.

### `NdArray.gtScalar`

```up
func NdArray.gtScalar(s: float) -> NdArray
```

Fluent elementwise scalar greater-than mask (1.0 where this > s, 0.0 otherwise).

Parameters:
- `s`: Scalar threshold.

Returns: Mask NdArray.

### `NdArray.geScalar`

```up
func NdArray.geScalar(s: float) -> NdArray
```

Fluent elementwise scalar greater-or-equal mask (1.0 where this >= s, 0.0 otherwise).

Parameters:
- `s`: Scalar threshold.

Returns: Mask NdArray.

### `NdArray.ltScalar`

```up
func NdArray.ltScalar(s: float) -> NdArray
```

Fluent elementwise scalar less-than mask (1.0 where this < s, 0.0 otherwise).

Parameters:
- `s`: Scalar threshold.

Returns: Mask NdArray.

### `NdArray.leScalar`

```up
func NdArray.leScalar(s: float) -> NdArray
```

Fluent elementwise scalar less-or-equal mask (1.0 where this <= s, 0.0 otherwise).

Parameters:
- `s`: Scalar threshold.

Returns: Mask NdArray.

### `NdArray.average`

```up
func NdArray.average(weights: NdArray) -> float
```

Compute the weighted arithmetic average using matching weights.

Parameters:
- `weights`: Non-negative weight NdArray.

Returns: Weighted average scalar.

### `NdArray.diff`

```up
func NdArray.diff(n: int = 1) -> NdArray
```

Compute the n-th order discrete forward difference along the flattened 1D sequence.

Parameters:
- `n`: Difference order (default 1).

Returns: 1D NdArray of n-th differences.

### `NdArray.ediff1d`

```up
func NdArray.ediff1d() -> NdArray
```

Compute first-order consecutive differences of the flattened array.

Returns: 1D NdArray of consecutive differences.

### `NdArray.isnan`

```up
func NdArray.isnan() -> NdArray
```

Return a 0.0/1.0 mask identifying NaN elements.

Returns: Mask NdArray with 1.0 at NaN entries.

### `NdArray.isinf`

```up
func NdArray.isinf() -> NdArray
```

Return a 0.0/1.0 mask identifying +Inf and -Inf elements.

Returns: Mask NdArray with 1.0 at infinite entries.

### `NdArray.isfinite`

```up
func NdArray.isfinite() -> NdArray
```

Return a 0.0/1.0 mask identifying finite elements.

Returns: Mask NdArray with 1.0 at finite entries.

### `NdArray.nanToNum`

```up
func NdArray.nanToNum(nan: float = 0.0, posinf: float = 1e308, neginf: float = -1e308) -> NdArray
```

Replace NaN, +Inf, and -Inf entries with finite replacement scalars.

Parameters:
- `nan`: Replacement for NaN (default 0.0).
- `posinf`: Replacement for +Inf (default 1e308).
- `neginf`: Replacement for -Inf (default -1e308).

Returns: Sanitized NdArray.

### `NdArray.nansum`

```up
func NdArray.nansum() -> float
```

Sum all non-NaN elements of this array.

Returns: Scalar NaN-ignoring sum.

### `NdArray.nanmean`

```up
func NdArray.nanmean() -> float
```

Compute the arithmetic mean of all non-NaN elements.

Returns: Scalar NaN-ignoring mean.

### `NdArray.nanvar`

```up
func NdArray.nanvar(ddof: int = 0) -> float
```

Compute the variance of all non-NaN elements.

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Scalar NaN-ignoring variance.

### `NdArray.nanstd`

```up
func NdArray.nanstd(ddof: int = 0) -> float
```

Compute the standard deviation of all non-NaN elements.

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Scalar NaN-ignoring standard deviation.

### `NdArray.nanmin`

```up
func NdArray.nanmin() -> float
```

Return the minimum non-NaN element.

Returns: Scalar NaN-ignoring minimum.

### `NdArray.nanmax`

```up
func NdArray.nanmax() -> float
```

Return the maximum non-NaN element.

Returns: Scalar NaN-ignoring maximum.

### `NdArray.nanmedian`

```up
func NdArray.nanmedian() -> float
```

Compute the median of all non-NaN elements.

Returns: Scalar NaN-ignoring median.

### `NdArray.quantile`

```up
func NdArray.quantile(q: float) -> float
```

Compute the q-th quantile in [0.0, 1.0] via linear interpolation.

Parameters:
- `q`: Quantile level in [0.0, 1.0].

Returns: Interpolated quantile scalar.

### `NdArray.percentile`

```up
func NdArray.percentile(p: float) -> float
```

Compute the p-th percentile in [0.0, 100.0] via linear interpolation.

Parameters:
- `p`: Percentile level in [0.0, 100.0].

Returns: Interpolated percentile scalar.

### `NdArray.median`

```up
func NdArray.median() -> float
```

Compute the median of all elements.

Returns: Scalar median.

### `NdArray.cov`

```up
func NdArray.cov(other: NdArray) -> float
```

Compute the sample covariance between this 1D array and other.

Parameters:
- `other`: Second 1D NdArray.

Returns: Scalar sample covariance.

### `NdArray.corrcoef`

```up
func NdArray.corrcoef(other: NdArray) -> float
```

Compute the Pearson correlation coefficient between this 1D array and other.

Parameters:
- `other`: Second 1D NdArray.

Returns: Scalar correlation coefficient in [-1.0, 1.0].

### `NdArray.covMatrix`

```up
func NdArray.covMatrix(ddof: int = 1) -> NdArray
```

Compute the covariance matrix across rows (variables) of this 2D observation matrix.

Parameters:
- `ddof`: Delta degrees of freedom (default 1).

Returns: Symmetric 2D covariance NdArray.

### `NdArray.corrcoefMatrix`

```up
func NdArray.corrcoefMatrix() -> NdArray
```

Compute the Pearson correlation matrix across rows of this 2D observation matrix.

Returns: Symmetric 2D correlation NdArray.

### `NdArray.histogram`

```up
func NdArray.histogram(bins: int) -> HistogramResult
```

Compute a 1D histogram with the given number of equal-width bins.

Parameters:
- `bins`: Positive bin count.

Returns: HistogramResult holding counts and bin edges.

### `NdArray.histogram2d`

```up
func NdArray.histogram2d(other: NdArray, binsX: int, binsY: int) -> Histogram2DResult
```

Compute a 2D joint histogram of this x-array and other y-array.

Parameters:
- `other`: Matching y-coordinate NdArray.
- `binsX`: Number of x bins.
- `binsY`: Number of y bins.

Returns: Histogram2DResult holding 2D counts and x/y edges.

### `NdArray.partition`

```up
func NdArray.partition(kth: int) -> NdArray
```

Partially partition this array around the kth smallest element.

Parameters:
- `kth`: Pivot rank index.

Returns: Partitioned 1D NdArray.

### `NdArray.argpartition`

```up
func NdArray.argpartition(kth: int) -> List<int>
```

Return indices that partially partition this array around the kth smallest element.

Parameters:
- `kth`: Pivot rank index.

Returns: List of partitioned 0-based indices.

### `NdArray.searchsorted`

```up
func NdArray.searchsorted(values: NdArray, searchSide: str = "left") -> List<int>
```

Find insertion indices for values into this sorted 1D array.

Parameters:
- `values`: Query values NdArray.
- `searchSide`: Tie-breaking side ("left" or "right", default "left").

Returns: List of insertion indices.

### `NdArray.unique`

```up
func NdArray.unique() -> NdArray
```

Return the sorted 1D array of unique elements.

Returns: Sorted 1D NdArray of distinct values.

### `NdArray.uniqueCounts`

```up
func NdArray.uniqueCounts() -> UniqueResult
```

Return sorted unique elements along with their occurrence counts.

Returns: UniqueResult holding values and counts.

### `NdArray.bincount`

```up
func NdArray.bincount(minlength: int = 0) -> List<int>
```

Count occurrences of each non-negative integer value in this array.

Parameters:
- `minlength`: Minimum output bin length (default 0).

Returns: List of per-integer counts.

### `NdArray.digitize`

```up
func NdArray.digitize(bins: NdArray, right: bool = false) -> List<int>
```

Assign each element to its 1-based bin index relative to monotonically ordered bins.

Parameters:
- `bins`: Monotonic 1D bin edge array.
- `right`: Use right-closed intervals when true (default false).

Returns: List of bin indices.

### `NdArray.intersect1d`

```up
func NdArray.intersect1d(other: NdArray) -> NdArray
```

Return the sorted set intersection of this array and other.

Parameters:
- `other`: Second NdArray.

Returns: Sorted 1D NdArray of common elements.

### `NdArray.union1d`

```up
func NdArray.union1d(other: NdArray) -> NdArray
```

Return the sorted set union of this array and other.

Parameters:
- `other`: Second NdArray.

Returns: Sorted 1D NdArray of combined distinct elements.

### `NdArray.setdiff1d`

```up
func NdArray.setdiff1d(other: NdArray) -> NdArray
```

Return sorted unique elements present in this array but not in other.

Parameters:
- `other`: Exclusion NdArray.

Returns: Sorted 1D NdArray of remaining elements.

### `NdArray.isin`

```up
func NdArray.isin(testElements: NdArray) -> NdArray
```

Return a 0.0/1.0 mask indicating which elements of this array belong to testElements.

Parameters:
- `testElements`: Membership set NdArray.

Returns: Mask NdArray matching this array's shape.

### `NdArray.einsum`

```up
func NdArray.einsum(subscripts: str, other: NdArray) -> NdArray
```

Evaluate a 2-operand Einstein summation contraction between this array and other.

Parameters:
- `subscripts`: Einstein notation string (e.g. "ij,jk->ik", "bij,bjk->bik").
- `other`: Right operand NdArray.

Returns: Contracted NdArray.

```up
c = ndEye(3).einsum("ij,jk->ik", ndOnes([3, 3]))
```

### `NdArray.einsumSelf`

```up
func NdArray.einsumSelf(subscripts: str) -> NdArray
```

Evaluate a single-operand Einstein summation (trace, diagonal, transpose, axis sum).

Parameters:
- `subscripts`: Unary Einstein notation string (e.g. "ii->", "ij->ji", "ij->i").

Returns: Resulting NdArray.

```up
tr = ndEye(4).einsumSelf("ii->")
```

### `[NdArray].einsum`

```up
func [NdArray].einsum(subscripts: str) -> NdArray
```

Evaluate a multi-operand Einstein summation across this list of NdArrays with greedy contraction planning.

Parameters:
- `subscripts`: Einstein notation string (e.g. "ij,jk,kl->il").

Returns: Contracted NdArray.

### `[NdArray].einsumPath`

```up
func [NdArray].einsumPath(subscripts: str) -> List<List<int>>
```

Compute the greedy pairwise contraction order for this list of NdArrays under subscripts.

Parameters:
- `subscripts`: Einstein notation string.

Returns: List of [i, j] contraction pairs.

<a id="blas"></a>
## Runtime BLAS/LAPACK Acceleration

Optional zero-dependency runtime probe and CBLAS/LAPACK bridge (Accelerate, OpenBLAS, MKL, BLIS) with automatic pure-up fallback.

### `extGlibcMallocTrim`

```up
func extGlibcMallocTrim(pad: int64) -> int32
```

External glibc allocator heap-trim binding (malloc_trim, optional on Linux glibc).

### `ndTrimMemory`

```up
func ndTrimMemory() -> bool
```

Return unused freed heap pages back to the OS kernel when running under glibc malloc (safe no-op on macOS, Windows, and musl). Useful between large multi-stage numerical workloads to keep process Peak RSS minimal.

Returns: True when memory trimming was supported and executed, false otherwise.

### `extCblasDgemm`

```up
func extCblasDgemm(order: int32, ta: int32, tb: int32, m: int32, n: int32, k: int32, alpha: float64, a: Ptr, lda: int32, b: Ptr, ldb: int32, beta: float64, cBuf: Ptr, ldc: int32) -> nil
```

External LP64 CBLAS double-precision GEMM binding (cblas_dgemm).

### `extScipyDgemm64`

```up
func extScipyDgemm64(order: int32, ta: int32, tb: int32, m: int64, n: int64, k: int64, alpha: float64, a: Ptr, lda: int64, b: Ptr, ldb: int64, beta: float64, cBuf: Ptr, ldc: int64) -> nil
```

External ILP64 scipy-openblas64 double-precision GEMM binding (scipy_cblas_dgemm64_).

### `extCblasDgemv`

```up
func extCblasDgemv(order: int32, ta: int32, m: int32, n: int32, alpha: float64, a: Ptr, lda: int32, x: Ptr, incx: int32, beta: float64, y: Ptr, incy: int32) -> nil
```

External LP64 CBLAS double-precision matrix-vector product binding (cblas_dgemv).

### `extScipyDgemv64`

```up
func extScipyDgemv64(order: int32, ta: int32, m: int64, n: int64, alpha: float64, a: Ptr, lda: int64, x: Ptr, incx: int64, beta: float64, y: Ptr, incy: int64) -> nil
```

External ILP64 scipy-openblas64 double-precision matrix-vector product binding (scipy_cblas_dgemv64_).

### `extCblasDdot`

```up
func extCblasDdot(n: int32, x: Ptr, incx: int32, y: Ptr, incy: int32) -> float64
```

External LP64 CBLAS double-precision dot product binding (cblas_ddot).

### `extScipyDdot64`

```up
func extScipyDdot64(n: int64, x: Ptr, incx: int64, y: Ptr, incy: int64) -> float64
```

External ILP64 scipy-openblas64 double-precision dot product binding (scipy_cblas_ddot64_).

### `extCblasDtrsm`

```up
func extCblasDtrsm(order: int32, sd: int32, uplo: int32, transa: int32, diag: int32, m: int32, n: int32, alpha: float64, a: Ptr, lda: int32, b: Ptr, ldb: int32) -> nil
```

External LP64 CBLAS triangular matrix solve binding (cblas_dtrsm).

### `extScipyDtrsm64`

```up
func extScipyDtrsm64(order: int32, sd: int32, uplo: int32, transa: int32, diag: int32, m: int64, n: int64, alpha: float64, a: Ptr, lda: int64, b: Ptr, ldb: int64) -> nil
```

External ILP64 scipy-openblas64 triangular matrix solve binding (scipy_cblas_dtrsm64_).

### `extCblasDsyrk`

```up
func extCblasDsyrk(order: int32, uplo: int32, trans: int32, n: int32, k: int32, alpha: float64, a: Ptr, lda: int32, beta: float64, cBuf: Ptr, ldc: int32) -> nil
```

External LP64 CBLAS symmetric rank-k update binding (cblas_dsyrk).

### `extScipyDsyrk64`

```up
func extScipyDsyrk64(order: int32, uplo: int32, trans: int32, n: int64, k: int64, alpha: float64, a: Ptr, lda: int64, beta: float64, cBuf: Ptr, ldc: int64) -> nil
```

External ILP64 scipy-openblas64 symmetric rank-k update binding (scipy_cblas_dsyrk64_).

### `extCblasDtrmm`

```up
func extCblasDtrmm(order: int32, sd: int32, uplo: int32, transa: int32, diag: int32, m: int32, n: int32, alpha: float64, a: Ptr, lda: int32, b: Ptr, ldb: int32) -> nil
```

External LP64 CBLAS triangular matrix multiply binding (cblas_dtrmm).

### `extScipyDtrmm64`

```up
func extScipyDtrmm64(order: int32, sd: int32, uplo: int32, transa: int32, diag: int32, m: int64, n: int64, alpha: float64, a: Ptr, lda: int64, b: Ptr, ldb: int64) -> nil
```

External ILP64 scipy-openblas64 triangular matrix multiply binding (scipy_cblas_dtrmm64_).

### `extLapackDgetrf`

```up
func extLapackDgetrf(m: Ptr, n: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK LU factorization binding (dgetrf_).

### `extLapackDgetrs`

```up
func extLapackDgetrs(trans: Ptr, n: Ptr, nrhs: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, b: Ptr, ldb: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK LU triangular solver binding (dgetrs_).

### `extLapackDpotrf`

```up
func extLapackDpotrf(uplo: Ptr, n: Ptr, a: Ptr, lda: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK Cholesky factorization binding (dpotrf_).

### `extLapackDgetri`

```up
func extLapackDgetri(n: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK LU-based matrix inversion binding (dgetri_).

### `extLapackDgeqrf`

```up
func extLapackDgeqrf(m: Ptr, n: Ptr, a: Ptr, lda: Ptr, tau: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK QR factorization binding (dgeqrf_).

### `extLapackDorgqr`

```up
func extLapackDorgqr(m: Ptr, n: Ptr, k: Ptr, a: Ptr, lda: Ptr, tau: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK orthogonal Q reconstruction binding (dorgqr_).

### `extLapackDgesdd`

```up
func extLapackDgesdd(jobz: Ptr, m: Ptr, n: Ptr, a: Ptr, lda: Ptr, s: Ptr, u: Ptr, ldu: Ptr, vt: Ptr, ldvt: Ptr, work: Ptr, lwork: Ptr, iwork: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK divide-and-conquer SVD binding (dgesdd_).

### `extLapackDsyevd`

```up
func extLapackDsyevd(jobz: Ptr, uplo: Ptr, n: Ptr, a: Ptr, lda: Ptr, w: Ptr, work: Ptr, lwork: Ptr, iwork: Ptr, liwork: Ptr, info: Ptr) -> nil
```

External LP64 LAPACK divide-and-conquer symmetric eigensolver binding (dsyevd_).

### `extScipyDgetrf64`

```up
func extScipyDgetrf64(m: Ptr, n: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK LU factorization binding (scipy_dgetrf_64_).

### `extScipyDgetrs64`

```up
func extScipyDgetrs64(trans: Ptr, n: Ptr, nrhs: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, b: Ptr, ldb: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK LU triangular solver binding (scipy_dgetrs_64_).

### `extScipyDpotrf64`

```up
func extScipyDpotrf64(uplo: Ptr, n: Ptr, a: Ptr, lda: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK Cholesky factorization binding (scipy_dpotrf_64_).

### `extScipyDgetri64`

```up
func extScipyDgetri64(n: Ptr, a: Ptr, lda: Ptr, ipiv: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK LU-based matrix inversion binding (scipy_dgetri_64_).

### `extScipyDgeqrf64`

```up
func extScipyDgeqrf64(m: Ptr, n: Ptr, a: Ptr, lda: Ptr, tau: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK QR factorization binding (scipy_dgeqrf_64_).

### `extScipyDorgqr64`

```up
func extScipyDorgqr64(m: Ptr, n: Ptr, k: Ptr, a: Ptr, lda: Ptr, tau: Ptr, work: Ptr, lwork: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK orthogonal Q reconstruction binding (scipy_dorgqr_64_).

### `extScipyDgesdd64`

```up
func extScipyDgesdd64(jobz: Ptr, m: Ptr, n: Ptr, a: Ptr, lda: Ptr, s: Ptr, u: Ptr, ldu: Ptr, vt: Ptr, ldvt: Ptr, work: Ptr, lwork: Ptr, iwork: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK divide-and-conquer SVD binding (scipy_dgesdd_64_).

### `extScipyDsyevd64`

```up
func extScipyDsyevd64(jobz: Ptr, uplo: Ptr, n: Ptr, a: Ptr, lda: Ptr, w: Ptr, work: Ptr, lwork: Ptr, iwork: Ptr, liwork: Ptr, info: Ptr) -> nil
```

External ILP64 scipy-openblas64 LAPACK divide-and-conquer symmetric eigensolver binding (scipy_dsyevd_64_).

### `blasZeroF64`

```up
func blasZeroF64(p: Ptr, n: int) -> nil
```

Zero n float64 elements starting at raw pointer p using 16-wide SIMD stores.

Parameters:
- `p`: Destination float64 pointer.
- `n`: Number of float64 elements to zero.

### `blasTransposePtr`

```up
func blasTransposePtr(pSrc: Ptr, pDst: Ptr, rows: int, cols: int) -> nil
```

Cache-tiled 8x8 matrix transpose from row-major src [rows, cols] into dst [cols, rows] via raw pointers.

Parameters:
- `pSrc`: Source contiguous float64 pointer of shape [rows, cols].
- `pDst`: Destination contiguous float64 pointer of shape [cols, rows].
- `rows`: Source row count.
- `cols`: Source column count.

### `blasProbeLapackFlags`

```up
func blasProbeLapackFlags(is64: bool) -> nil
```

Register optional CBLAS/LAPACK routine flags for an already-loaded BLAS library alias.

Parameters:
- `is64`: True for ILP64 scipy-openblas64 symbols, false for standard LP64 CBLAS/LAPACK symbols.

### `blasProbeMode`

```up
func blasProbeMode() -> int
```

Probe and cache optional high-performance system BLAS/LAPACK libraries at runtime without compile-time dependencies. Honors UP_NUM_NO_BLAS=1 to force pure-up execution and UP_NUM_BLAS_LIB=/path/to/lib for custom OpenBLAS/MKL/Accelerate paths.

Returns: Mode code: 2 for LP64 CBLAS/LAPACK, 3 for ILP64 scipy-openblas64, or 1 for pure-up fallback.

### `blasResetProbe`

```up
func blasResetProbe() -> nil
```

Reset the cached BLAS runtime probe state (useful after changing UP_NUM_NO_BLAS or UP_NUM_BLAS_LIB).

### `blasHasLevel3`

```up
func blasHasLevel3() -> bool
```

Return true when Level-3 CBLAS kernels (dgemm, dtrsm, dsyrk, dtrmm) are available.

Returns: True if Level-3 CBLAS blocked decompositions can be invoked.

### `blasHasSolve`

```up
func blasHasSolve() -> bool
```

Check whether LAPACK LU linear solve and determinant routines are available.

Returns: True if native LAPACK LU solve/determinant routines can be invoked.

### `blasDgemmRaw`

```up
func blasDgemmRaw(ta: int, tb: int, m: int, n: int, k: int, alpha: float, pa: Ptr, lda: int, pb: Ptr, ldb: int, beta: float, pc: Ptr, ldc: int) -> nil
```

Dispatch raw row-major CBLAS dgemm (C = alpha * op(A) * op(B) + beta * C) across LP64 and ILP64 backends.

Parameters:
- `ta`: CBLAS transpose code for A (111=NoTrans, 112=Trans).
- `tb`: CBLAS transpose code for B (111=NoTrans, 112=Trans).
- `m`: Rows of op(A) and C.
- `n`: Columns of op(B) and C.
- `k`: Shared inner dimension.
- `alpha`: Scalar multiplier for A * B.
- `pa`: Raw pointer to A.
- `lda`: Leading dimension of A.
- `pb`: Raw pointer to B.
- `ldb`: Leading dimension of B.
- `beta`: Scalar multiplier for C.
- `pc`: Raw pointer to C.
- `ldc`: Leading dimension of C.

### `blasDtrsmRaw`

```up
func blasDtrsmRaw(sd: int, uplo: int, ta: int, diag: int, m: int, n: int, alpha: float, pa: Ptr, lda: int, pb: Ptr, ldb: int) -> nil
```

Dispatch raw row-major CBLAS dtrsm triangular solve across LP64 and ILP64 backends.

Parameters:
- `sd`: CBLAS side code (141=Left, 142=Right).
- `uplo`: CBLAS triangle code (121=Upper, 122=Lower).
- `ta`: CBLAS transpose code (111=NoTrans, 112=Trans).
- `diag`: CBLAS diagonal code (131=NonUnit, 132=Unit).
- `m`: Rows of B.
- `n`: Columns of B.
- `alpha`: Scalar multiplier.
- `pa`: Raw pointer to triangular matrix A.
- `lda`: Leading dimension of A.
- `pb`: Raw pointer to matrix B (overwritten with solution).
- `ldb`: Leading dimension of B.

### `blasDsyrkRaw`

```up
func blasDsyrkRaw(uplo: int, trans: int, n: int, k: int, alpha: float, pa: Ptr, lda: int, beta: float, pc: Ptr, ldc: int) -> nil
```

Dispatch raw row-major CBLAS dsyrk symmetric rank-k update across LP64 and ILP64 backends.

Parameters:
- `uplo`: CBLAS triangle code (121=Upper, 122=Lower).
- `trans`: CBLAS transpose code (111=NoTrans, 112=Trans).
- `n`: Order of symmetric matrix C.
- `k`: Rank of update.
- `alpha`: Scalar multiplier for A * A^T.
- `pa`: Raw pointer to A.
- `lda`: Leading dimension of A.
- `beta`: Scalar multiplier for C.
- `pc`: Raw pointer to C.
- `ldc`: Leading dimension of C.

### `blasDtrmmRaw`

```up
func blasDtrmmRaw(sd: int, uplo: int, ta: int, diag: int, m: int, n: int, alpha: float, pa: Ptr, lda: int, pb: Ptr, ldb: int) -> nil
```

Dispatch raw row-major CBLAS dtrmm triangular matrix multiply across LP64 and ILP64 backends.

Parameters:
- `sd`: CBLAS side code (141=Left, 142=Right).
- `uplo`: CBLAS triangle code (121=Upper, 122=Lower).
- `ta`: CBLAS transpose code (111=NoTrans, 112=Trans).
- `diag`: CBLAS diagonal code (131=NonUnit, 132=Unit).
- `m`: Rows of B.
- `n`: Columns of B.
- `alpha`: Scalar multiplier.
- `pa`: Raw pointer to triangular matrix A.
- `lda`: Leading dimension of A.
- `pb`: Raw pointer to matrix B (overwritten with product).
- `ldb`: Leading dimension of B.

### `blasIsAvailable`

```up
func blasIsAvailable() -> bool
```

Return true when a high-performance native BLAS backend (Accelerate, OpenBLAS, MKL, or BLIS) is active.

Returns: True if native CBLAS acceleration is available.

### `blasHasDot`

```up
func blasHasDot() -> bool
```

Return true when native CBLAS ddot is available on the probed BLAS library.

Returns: True if blasDot can be invoked.

### `blasHasQr`

```up
func blasHasQr() -> bool
```

Return true when native LAPACK QR (dgeqrf_ + dorgqr_) is available.

Returns: True if blasQr can be invoked.

### `blasHasSvd`

```up
func blasHasSvd() -> bool
```

Return true when native LAPACK divide-and-conquer SVD (dgesdd_) is available.

Returns: True if blasSvd can be invoked.

### `blasHasEigh`

```up
func blasHasEigh() -> bool
```

Return true when native LAPACK divide-and-conquer symmetric eigensolver (dsyevd_) is available.

Returns: True if blasEigh can be invoked.

### `blasBackend`

```up
func blasBackend() -> str
```

Return the active linear-algebra execution backend name ("cblas", "cblas64", or "pure-up").

Returns: Backend identifier string.

### `blasMatmulInto`

```up
func blasMatmulInto(a: NdArray, b: NdArray, out: NdArray) -> nil
```

Execute zero-copy, zero-allocation matrix multiplication C = A * B directly into pre-allocated out [m, n] via CBLAS dgemm.

Parameters:
- `a`: Contiguous 2D matrix [m, k].
- `b`: Contiguous 2D matrix [k, n].
- `out`: Pre-allocated contiguous 2D output matrix [m, n].

### `blasGramAtAInto`

```up
func blasGramAtAInto(a: NdArray, out: List<float>) -> nil
```

Execute zero-transpose Gram matrix product C = A^T * A [n, n] directly into out via CBLAS dgemm.

Parameters:
- `a`: Contiguous 2D matrix [m, n].
- `out`: Pre-allocated float64 buffer of length >= n * n.

### `blasMatmulABtInto`

```up
func blasMatmulABtInto(a: NdArray, b: NdArray, out: List<float>) -> nil
```

Execute zero-transpose matrix product C = A * B^T [m, n] directly into out via CBLAS dgemm.

Parameters:
- `a`: Contiguous 2D matrix [m, k].
- `b`: Contiguous 2D matrix [n, k].
- `out`: Pre-allocated float64 buffer of length >= m * n.

### `blasMatmul`

```up
func blasMatmul(a: NdArray, b: NdArray) -> NdArray
```

Execute zero-copy contiguous float64 matrix multiplication C = A * B via native CBLAS dgemm.

Parameters:
- `a`: Contiguous 2D matrix [m, k].
- `b`: Contiguous 2D matrix [k, n].

Returns: Product 2D NdArray [m, n].

### `blasMatvec`

```up
func blasMatvec(a: NdArray, x: NdArray) -> NdArray
```

Execute zero-copy contiguous float64 matrix-vector multiplication y = A * x via native CBLAS dgemv.

Parameters:
- `a`: Contiguous 2D matrix [m, k].
- `x`: Contiguous 1D vector [k].

Returns: Result vector NdArray [m] (or empty NdArray when dgemv symbol is unavailable).

### `blasDot`

```up
func blasDot(a: NdArray, b: NdArray) -> float
```

Compute zero-copy contiguous float64 dot product sum(a_i * b_i) via native CBLAS ddot.

Parameters:
- `a`: Contiguous 1D array [n].
- `b`: Contiguous 1D array [n].

Returns: Scalar inner product.

### `blasSolveInto`

```up
func blasSolveInto(a: NdArray, b: NdArray, xOut: List<float>, aWork: List<float>, ipiv: List<int>, meta: List<int>) -> bool
```

Solve A * x = b into caller-supplied reusable workspace buffers via zero-copy LAPACK dgetrf_ + dgetrs_('T').

Parameters:
- `a`: Contiguous square 2D matrix [n, n].
- `b`: Contiguous 1D RHS vector [n].
- `xOut`: Pre-allocated output float64 buffer of length >= n.
- `aWork`: Pre-allocated float64 scratch buffer of length >= n * n.
- `ipiv`: Pre-allocated int64 pivot buffer of length >= n.
- `meta`: Pre-allocated int64 metadata buffer of length >= 8.

Returns: True on success, false if LAPACK dgetrs_ is unavailable.

### `blasSolve`

```up
func blasSolve(a: NdArray, b: NdArray) -> NdArray
```

Solve a square linear system A * x = b via zero-copy LAPACK dgetrf_ + transpose dgetrs_('T') with zero matrix transpose.

Parameters:
- `a`: Contiguous square 2D matrix [n, n].
- `b`: Contiguous 1D RHS vector [n].

Returns: Solution vector NdArray [n] (or empty NdArray when LAPACK symbols are unavailable).

### `blasDet`

```up
func blasDet(a: NdArray) -> float
```

Compute exact determinant of a square matrix via zero-copy LAPACK dgetrf_.

Parameters:
- `a`: Contiguous square 2D matrix [n, n].

Returns: Scalar determinant (0.0 if singular).

### `blasCholeskyInto`

```up
func blasCholeskyInto(a: NdArray, out: List<float>, meta: List<int>) -> bool
```

Compute lower-triangular Cholesky factor L (A = L * L^T) directly into pre-allocated out [n, n] via LAPACK dpotrf_.

Parameters:
- `a`: Contiguous square SPD 2D matrix [n, n].
- `out`: Pre-allocated float64 buffer of length >= n * n.
- `meta`: Pre-allocated int64 metadata buffer of length >= 8.

Returns: True on success, false if LAPACK dpotrf_ is unavailable.

### `blasCholesky`

```up
func blasCholesky(a: NdArray) -> NdArray
```

Compute lower-triangular Cholesky factor L (A = L * L^T) in place via zero-copy LAPACK dpotrf_.

Parameters:
- `a`: Contiguous square SPD 2D matrix [n, n].

Returns: Lower-triangular NdArray [n, n] (or empty NdArray when LAPACK symbol is unavailable).

### `blasInv`

```up
func blasInv(a: NdArray) -> NdArray
```

Compute exact square matrix inverse A^-1 in place via zero-copy LAPACK dgetrf_ + dgetri_.

Parameters:
- `a`: Contiguous nonsingular square 2D matrix [n, n].

Returns: Inverse 2D NdArray [n, n] (or empty NdArray when LAPACK symbols are unavailable).

### `blasQrInto`

```up
func blasQrInto(a: NdArray, qOut: List<float>, rOut: List<float>, colWork: List<float>, tau: List<float>, work: List<float>, meta: List<int>) -> bool
```

Compute full Householder QR decomposition A = Q * R into caller-provided workspace buffers via LAPACK dgeqrf_ + dorgqr_.

Parameters:
- `a`: Contiguous 2D matrix [m, n].
- `qOut`: Pre-allocated row-major float64 buffer of length >= m * m.
- `rOut`: Pre-allocated row-major float64 buffer of length >= m * n.
- `colWork`: Pre-allocated float64 buffer of length >= m * max(m, n).
- `tau`: Pre-allocated float64 buffer of length >= min(m, n).
- `work`: Pre-allocated LAPACK workspace of length >= max(m, n) * 64.
- `meta`: Pre-allocated int64 metadata buffer of length >= 8.

Returns: True on success, false if LAPACK dgeqrf_/dorgqr_ are unavailable.

### `blasSvdInto`

```up
func blasSvdInto(a: NdArray, uOut: List<float>, sOut: List<float>, vtOut: List<float>, aWork: List<float>, work: List<float>, iwork: List<int>, meta: List<int>) -> bool
```

Compute thin SVD A = U * diag(s) * Vt directly into caller-provided buffers with ZERO matrix transposes via LAPACK dgesdd_. Exploits exact row-major/col-major duality: passing row-major A [m, n] directly as Fortran col-major A^T [n, m] yields U_f = Vt (row-major [k, n]) and Vt_f = U (row-major [m, k]) with zero input or output transposes.

Parameters:
- `a`: Contiguous 2D matrix [m, n].
- `uOut`: Pre-allocated row-major float64 buffer of length >= m * min(m, n).
- `sOut`: Pre-allocated float64 buffer of length >= min(m, n).
- `vtOut`: Pre-allocated row-major float64 buffer of length >= min(m, n) * n.
- `aWork`: Pre-allocated float64 copy buffer of length >= m * n.
- `work`: Pre-allocated LAPACK workspace of length >= 4 * k * k + 64 * (m + n).
- `iwork`: Pre-allocated int64 integer workspace of length >= 8 * k.
- `meta`: Pre-allocated int64 metadata buffer of length >= 8.

Returns: True on success, false if LAPACK dgesdd_ is unavailable.

### `blasEighInto`

```up
func blasEighInto(a: NdArray, valsOut: List<float>, vecsOut: List<float>, aWork: List<float>, work: List<float>, iwork: List<int>, meta: List<int>) -> bool
```

Compute symmetric eigendecomposition A = V * diag(w) * V^T into caller-provided buffers via LAPACK dsyevd_.

Parameters:
- `a`: Contiguous symmetric 2D matrix [n, n].
- `valsOut`: Pre-allocated float64 eigenvalues buffer of length >= n (ascending).
- `vecsOut`: Pre-allocated row-major float64 column-eigenvector buffer of length >= n * n.
- `aWork`: Pre-allocated float64 buffer of length >= n * n.
- `work`: Pre-allocated LAPACK workspace of length >= 1 + 6 * n + 2 * n * n + 64 * n.
- `iwork`: Pre-allocated int64 integer workspace of length >= 3 + 5 * n.
- `meta`: Pre-allocated int64 metadata buffer of length >= 8.

Returns: True on success, false if LAPACK dsyevd_ is unavailable.

<a id="linalg"></a>
## Linear Algebra

BLIS 4x8 SIMD GEMM, LU, Cholesky, Householder QR, symmetric Eigh, Gram/One-Sided Jacobi SVD, Real Schur & Complex Eig, pinv, lstsq, and Pade [13/13] matrix exponential.

### `LinalgWorkspace`

```up
class LinalgWorkspace
```

Reusable scratch workspace eliminating repeated heap allocations across linear algebra solves and decompositions.

Fields:
- `workA: List<float>`
- `workB: List<float>`
- `workLapack: List<float>`
- `tau: List<float>`
- `vec1: List<float>`
- `vec2: List<float>`
- `ipiv: List<int>`
- `iwork: List<int>`
- `meta: List<int>`

### `LinalgWorkspace.init`

```up
func LinalgWorkspace.init(maxDim: int = 64) -> LinalgWorkspace
```

Create a lightweight LinalgWorkspace whose internal scratch buffers grow lazily per operation.

Parameters:
- `maxDim`: Hint dimension (unused for eager large allocations to keep Peak RSS minimal; default 64).

### `LinalgWorkspace.ensureSolve`

```up
func LinalgWorkspace.ensureSolve(n: int) -> nil
```

Ensure scratch buffers for an n x n linear solve.

Parameters:
- `n`: Square system dimension.

### `LinalgWorkspace.ensureQr`

```up
func LinalgWorkspace.ensureQr(m: int, n: int, useLapack: bool) -> nil
```

Ensure scratch buffers for an m x n QR decomposition.

Parameters:
- `m`: Row count.
- `n`: Column count.
- `useLapack`: When true, also sizes the blocked/LAPACK work arrays.

### `LinalgWorkspace.ensureEigh`

```up
func LinalgWorkspace.ensureEigh(n: int, useLapack: bool) -> nil
```

Ensure scratch buffers for an n x n symmetric eigendecomposition.

Parameters:
- `n`: Square matrix dimension.
- `useLapack`: When true, sizes LAPACK dsyevd_ work arrays; otherwise sizes pure-up SIMD work arrays.

### `LinalgWorkspace.ensureSvd`

```up
func LinalgWorkspace.ensureSvd(m: int, n: int, useLapack: bool) -> nil
```

Ensure scratch buffers for an m x n thin SVD.

Parameters:
- `m`: Row count.
- `n`: Column count.
- `useLapack`: When true, sizes LAPACK dgesdd_ work arrays.

### `ndMatmulInto`

```up
func ndMatmulInto(a: NdArray, b: NdArray, out: NdArray) -> nil
```

Multiply 2D matrices A [m, k] and B [k, n] directly into pre-allocated contiguous out [m, n] with zero allocations. Uses zero-copy CBLAS dgemm when available, or pure-up cache-blocked FMA accumulation otherwise.

Parameters:
- `a`: Left 2D matrix [m, k].
- `b`: Right 2D matrix [k, n].
- `out`: Pre-allocated contiguous 2D matrix [m, n] overwritten with A * B.

### `ndDot`

```up
func ndDot(a: NdArray, b: NdArray) -> float
```

Compute the inner (dot) product of 2 equal-length arrays via zero-copy CBLAS ddot or pure-up accel_simd 16-wide <4 x double> FMA kernel.

Parameters:
- `a`: First input NdArray (flattened).
- `b`: Second input NdArray (flattened, matching a.size).

Returns: Scalar inner product sum(a_i * b_i).

### `ndOuter`

```up
func ndOuter(a: NdArray, b: NdArray) -> NdArray
```

Compute the outer product a * b^T of 2 vectors.

Parameters:
- `a`: First vector of length m.
- `b`: Second vector of length n.

Returns: 2D NdArray of shape [m, n].

### `ndMatvec`

```up
func ndMatvec(a: NdArray, x: NdArray) -> NdArray
```

Multiply a 2D matrix A [m, k] by a vector x [k] via zero-copy CBLAS dgemv or pure-up 4-row bounds-elided FMA loop.

Parameters:
- `a`: 2D matrix NdArray of shape [m, k].
- `x`: Input vector NdArray of length k.

Returns: Result vector NdArray of shape [m].

### `ndGemmStripPtr`

```up
func ndGemmStripPtr(pa: Ptr, pb: Ptr, pc: Ptr, r0: int, r1: int, k: int, n: int) -> int
```

Compute a row strip [r0, r1) of C = A * B directly on shared raw CMem pointers via L1-blocked 4x8 <4 x double> SIMD FMA microkernels.

Parameters:
- `pa`: Raw pointer to contiguous float64 matrix A [m, k].
- `pb`: Raw pointer to contiguous float64 matrix B [k, n].
- `pc`: Raw pointer to output matrix C [m, n] (rows [r0, r1) overwritten).
- `r0`: Inclusive start row index.
- `r1`: Exclusive end row index.
- `k`: Shared inner dimension.
- `n`: Column count of B and C.

Returns: Number of rows processed (r1 - r0).

### `ndMatmul`

```up
func ndMatmul(a: NdArray, b: NdArray) -> NdArray
```

Multiply 1D/2D arrays via zero-copy CBLAS dgemm or pure-up L1-blocked 4x8 <4 x double> SIMD FMA GEMM.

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

Multiply a pair of 2D matrices across multiple OS threads via up/down flows on shared CMem buffers.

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

Compute the Kronecker product of a pair of 2D matrices.

Parameters:
- `a`: First 2D matrix [m1, n1].
- `b`: Second 2D matrix [m2, n2].

Returns: 2D block matrix of shape [m1 * m2, n1 * n2].

### `ndInner`

```up
func ndInner(a: NdArray, b: NdArray) -> NdArray
```

Compute the inner product of 2 arrays (1D dot product, or sum-product over last axes for 2D), matching NumPy inner.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray with matching trailing dimension.

Returns: Scalar 1 element NdArray for 1D inputs, or 2D NdArray [m, n] for 2D inputs [m, k] and [n, k].

### `ndVdot`

```up
func ndVdot(a: NdArray, b: NdArray) -> float
```

Compute the flattened vector dot product of 2 arrays, matching NumPy vdot for real arrays.

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.

Returns: Scalar dot product.

### `ndCross`

```up
func ndCross(a: NdArray, b: NdArray) -> NdArray
```

Compute the 3D vector cross product a x b, matching NumPy cross.

Parameters:
- `a`: 3 element 1D NdArray.
- `b`: 3 element 1D NdArray.

Returns: 3 element 1D NdArray equal to a x b.

### `ndTensordot`

```up
func ndTensordot(a: NdArray, b: NdArray, axes: int = 1) -> NdArray
```

Compute tensor contraction along the last axes of a and first axes of b, matching NumPy tensordot(a, b, axes).

Parameters:
- `a`: First NdArray.
- `b`: Second NdArray.
- `axes`: Number of trailing axes of a to contract with leading axes of b (default 1).

Returns: Contracted NdArray.

### `ndMultiDot`

```up
func ndMultiDot(mats: List<NdArray>) -> NdArray
```

Multiply a chain of 2D matrices left-to-right, matching NumPy linalg.multi_dot.

Parameters:
- `mats`: Non-empty list of compatible 2D NdArrays.

Returns: Matrix product NdArray.

### `choleskyTileUpperSimd`

```up
func choleskyTileUpperSimd(pU: Ptr, n: int, invD: Ptr) -> nil
```

Factorize an upper-triangular diagonal tile of A in place via SIMD Cholesky.

Parameters:
- `pU`: Pointer to upper-triangular tile [n, n].
- `n`: Tile dimension.
- `invD`: Output pointer storing reciprocal diagonal entries [n].

### `choleskyTrsmLeftUpperSimd`

```up
func choleskyTrsmLeftUpperSimd(jb: int, rem: int, pU11: Ptr, invD: Ptr, pX: Ptr, ldx: int) -> nil
```

Division-free 4-row 8-wide <4 x double> SIMD left-triangular solve U11^T * X = X for upper-triangular Cholesky panels. Operates unit-stride across columns of X [jb, rem] using L1-resident U11 [jb, jb] and precomputed reciprocal diagonals invD.

Parameters:
- `jb`: Panel row count (order of upper-triangular U11).
- `rem`: Panel column count.
- `pU11`: Pointer to contiguous upper-triangular U11 [jb * jb].
- `invD`: Pointer to precomputed reciprocal diagonals [jb].
- `pX`: Pointer to upper-right panel X [jb, rem] (updated in place).
- `ldx`: Leading dimension of X.

### `choleskySyrkUpper4x8Simd`

```up
func choleskySyrkUpper4x8Simd(rem: int, jb: int, pU: Ptr, ldu: int, pC: Ptr, ldc: int) -> nil
```

Pure-up 4x8 register-blocked <4 x double> FMA upper-triangular symmetric rank-k update C -= U^T * U. Achieves 4.0 FMAs per vector load with zero horizontal reductions and zero panel transposes on unit-stride rows.

Parameters:
- `rem`: Order of upper-triangular trailing block C.
- `jb`: Inner rank dimension (row count of U [jb, rem]).
- `pU`: Pointer to upper-right panel U [jb, rem].
- `ldu`: Leading dimension of U.
- `pC`: Pointer to upper-triangular C [rem, rem] (updated in place).
- `ldc`: Leading dimension of C.

### `choleskyBlockedInto`

```up
func choleskyBlockedInto(aData: List<float>, n: int, outData: List<float>, tileWork: List<float>, useBlas: bool) -> nil
```

In-place blocked Cholesky factorization L * L^T = A using upper-triangular 4x8 SIMD SYRK/TRSM, L1-tiled 32x32 leaves, and optional CBLAS dsyrk for large n. Factors U^T * U = A in place with 100% unit-stride 4x8 register-blocked FMA kernels for L2-resident blocks (rem < 320), dispatches large trailing updates (rem >= 320) to CBLAS dsyrk when available, and finishes with an 8x8 cache-tiled in-place U -> L transpose.

Parameters:
- `aData`: Contiguous symmetric positive definite matrix data [n * n].
- `n`: Square matrix order.
- `outData`: Pre-allocated output float64 buffer [n * n] overwritten with lower factor L.
- `tileWork`: Pre-allocated float64 scratch buffer of length >= 1056 (holds 32x32 tile + 32 reciprocal diagonals).
- `useBlas`: When true, dispatches large trailing symmetric rank-k updates (rem >= 320) to CBLAS dsyrk.

### `luColApplyPivots`

```up
func luColApplyPivots(pb: Ptr, ld: int, r0: int, k: int, c0: int, c1: int, pp: Ptr) -> nil
```

Apply delayed row pivot swaps stored in pp[r0..r0+k) to column-major matrix B = A^T across columns [c0, c1) in 16-column L1-resident tiles.

Parameters:
- `pb`: Base float64 pointer to column-major matrix B (where column c is stored contiguously at row c * ld).
- `ld`: Leading dimension of each stored column of B.
- `r0`: Starting pivot row index.
- `k`: Number of sequential pivots to apply.
- `c0`: Inclusive start column index.
- `c1`: Exclusive end column index.
- `pp`: Pointer to int64 pivot row indices.

### `luColTrsmSimd`

```up
func luColTrsmSimd(w2: int, w1: int, pL11: Ptr, pB12: Ptr, ld: int) -> nil
```

Pure-up 4-column 8-wide <4 x double> SIMD unit-lower triangular solve L11 * X = B12 on column-major panels.

Parameters:
- `w2`: Number of RHS columns in B12.
- `w1`: Order of unit-lower triangular L11.
- `pL11`: Pointer to unit-lower triangular L11.
- `pB12`: Pointer to RHS panel B12 (updated in place).
- `ld`: Leading dimension between columns.

### `luColGemm4x8Simd`

```up
func luColGemm4x8Simd(w2: int, mRem: int, w1: int, pU: Ptr, pL: Ptr, pC: Ptr, ld: int) -> nil
```

Pure-up 4x8 register-blocked <4 x double> FMA Schur complement update C -= L * U on column-major panels.

Parameters:
- `w2`: Number of columns in U and C.
- `mRem`: Number of rows in L and C.
- `w1`: Inner contraction width.
- `pU`: Pointer to upper factor block U [w2, w1].
- `pL`: Pointer to lower factor block L [w1, mRem].
- `pC`: Pointer to trailing block C [w2, mRem] (updated in place).
- `ld`: Leading dimension between columns.

### `luColRecPanel`

```up
func luColRecPanel(pb: Ptr, ld: int, n: int, r0: int, c0: int, w: int, pp: Ptr) -> nil
```

Unit-stride column-major Toledo recursive LU panel factorization on B = A^T (B = P * L * U) using 100% pure-up 4x8 SIMD internally. Eliminates all small recursive BLAS dispatch overhead inside each panel while retaining cache-oblivious register reuse.

Parameters:
- `pb`: Base float64 pointer to column-major matrix B (row-major A viewed as transposed without copying).
- `ld`: Stride between columns of B.
- `n`: Total matrix order.
- `r0`: Starting row offset.
- `c0`: Starting column offset.
- `w`: Panel column width.
- `pp`: Pointer to int64 pivot row indices.

### `qrApplyBlock`

```up
func qrApplyBlock(useBlas: bool, transT: int, mRem: int, nRem: int, jb: int, pY: Ptr, ldY: int, pT: Ptr, nb: int, pM: Ptr, ldM: int, pW: Ptr) -> nil
```

Apply a Compact WY block Householder reflector (I - Y * op(T) * Y^T) to matrix M [mRem, nRem] via Level-3 CBLAS or pure-up SIMD.

Parameters:
- `useBlas`: When true, dispatches to CBLAS dgemm/dtrmm; otherwise executes pure-up <4 x double> SIMD updates.
- `transT`: CBLAS transpose code for upper-triangular T (111=NoTrans for Q, 112=Trans for R).
- `mRem`: Row count of Y and M.
- `nRem`: Column count of M.
- `jb`: Block width (columns of Y, order of T).
- `pY`: Pointer to Y [mRem, jb] with leading dimension ldY.
- `ldY`: Leading dimension of Y.
- `pT`: Pointer to upper-triangular T [jb, jb] with leading dimension nb.
- `nb`: Leading dimension of T.
- `pM`: Pointer to M [mRem, nRem] with leading dimension ldM (updated in place).
- `ldM`: Leading dimension of M.
- `pW`: Scratch buffer pointer of size >= jb * nRem.

### `qrBlockedInto`

```up
func qrBlockedInto(aData: List<float>, m: int, n: int, qOut: List<float>, rOut: List<float>, yFlat: List<float>, tFlat: List<float>, wFlat: List<float>, zBuf: List<float>, useBlas: bool) -> nil
```

Blocked Compact WY Householder QR decomposition A = Q * R using <4 x double> SIMD panels and Level-3 CBLAS dgemm/dtrmm.

Parameters:
- `aData`: Contiguous row-major input matrix data [m * n].
- `m`: Row count.
- `n`: Column count.
- `qOut`: Pre-allocated orthogonal Q buffer [m * m].
- `rOut`: Pre-allocated upper-triangular R buffer [m * n].
- `yFlat`: Pre-allocated scratch buffer [m * min(m, n)] for unit-lower reflector blocks Y.
- `tFlat`: Pre-allocated scratch buffer [32 * (min(m, n) + 32)] for triangular T blocks.
- `wFlat`: Pre-allocated scratch buffer [32 * max(m, n)] for block GEMM workspace W.
- `zBuf`: Pre-allocated scratch vector [max(m, n)] for panel updates.
- `useBlas`: When true, applies Compact WY blocks via Level-3 CBLAS dgemm/dtrmm.

### `qrSimdFactor`

```up
func qrSimdFactor(rOut: List<float>, m: int, n: int, lim: int, vsFlat: List<float>, betas: List<float>, vBuf: List<float>, wBuf: List<float>) -> nil
```

Phase 1 of SIMD Householder QR: reduce R in place and store Householder vectors and betas.

Parameters:
- `rOut`: Contiguous output buffer initialized with A [m, n], overwritten with upper-triangular R.
- `m`: Row count.
- `n`: Column count.
- `lim`: Number of Householder reflectors min(m, n).
- `vsFlat`: Scratch buffer of length m * lim storing Householder vectors.
- `betas`: Scratch buffer of length lim storing Householder beta factors.
- `vBuf`: Scratch vector of length m.
- `wBuf`: Scratch vector of length max(m, n).

### `qrSimdAccumQ`

```up
func qrSimdAccumQ(qOut: List<float>, m: int, lim: int, vsFlat: List<float>, betas: List<float>, wBuf: List<float>) -> nil
```

Phase 2 of SIMD Householder QR: accumulate the orthogonal factor Q [m, m] in reverse reflector order.

Parameters:
- `qOut`: Contiguous output buffer [m, m] overwritten with orthogonal Q.
- `m`: Matrix row dimension.
- `lim`: Number of Householder reflectors min(m, n).
- `vsFlat`: Stored Householder vectors of length m * lim.
- `betas`: Stored Householder beta scalars of length lim.
- `wBuf`: Scratch vector of length m.

### `qrSimdInto`

```up
func qrSimdInto(aData: List<float>, m: int, n: int, qOut: List<float>, rOut: List<float>, vsFlat: List<float>, betas: List<float>, vBuf: List<float>, wBuf: List<float>) -> nil
```

Compute full Householder QR decomposition A = Q * R using unrolled 4-row <4 x double> SIMD FMA.

Parameters:
- `aData`: Input contiguous matrix data [m * n].
- `m`: Matrix row count.
- `n`: Matrix column count.
- `qOut`: Pre-allocated output buffer [m * m] for orthogonal factor Q.
- `rOut`: Pre-allocated output buffer [m * n] for upper-triangular factor R.
- `vsFlat`: Reusable scratch buffer of length >= m * min(m, n).
- `betas`: Reusable scratch buffer of length >= min(m, n).
- `vBuf`: Reusable scratch buffer of length >= m.
- `wBuf`: Reusable scratch buffer of length >= max(m, n).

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

### `cholesky`

```up
func cholesky(a: NdArray) -> NdArray
```

Compute the lower-triangular Cholesky factor L satisfying A = L * L^T via blocked 4x8 SIMD or LAPACK dpotrf_.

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

Compute the full Householder QR decomposition A = Q * R using SIMD FMA reflectors or zero-copy LAPACK dgeqrf_/dorgqr_.

Parameters:
- `a`: Input 2D matrix of shape [m, n].

Returns: QrResult containing orthogonal Q [m, m] and upper-triangular R [m, n].

### `choleskyInto`

```up
func choleskyInto(a: NdArray, out: NdArray, ws: LinalgWorkspace) -> nil
```

Compute lower-triangular Cholesky factor L (A = L * L^T) into pre-allocated matrix out [n, n] reusing a LinalgWorkspace. Uses blocked right-looking row-major Cholesky with <4 x double> SIMD diagonal blocks and Level-3 CBLAS dtrsm/dsyrk.

Parameters:
- `a`: Square symmetric positive definite 2D matrix [n, n].
- `out`: Pre-allocated contiguous 2D matrix [n, n] overwritten with lower factor L.
- `ws`: Reusable LinalgWorkspace instance.

### `qrDecompInto`

```up
func qrDecompInto(a: NdArray, qOut: NdArray, rOut: NdArray, ws: LinalgWorkspace) -> nil
```

Compute Householder QR decomposition A = Q * R into pre-allocated qOut [m, m] and rOut [m, n] reusing a LinalgWorkspace. Uses Blocked Compact WY Householder QR with <4 x double> SIMD panels and Level-3 CBLAS dgemm/dtrmm for m, n >= 32, and unblocked 4-row SIMD Householder QR for smaller matrices.

Parameters:
- `a`: Input 2D matrix [m, n].
- `qOut`: Pre-allocated contiguous 2D matrix [m, m] overwritten with orthogonal Q.
- `rOut`: Pre-allocated contiguous 2D matrix [m, n] overwritten with upper-triangular R.
- `ws`: Reusable LinalgWorkspace instance.

### `eighTridiagReduceSimd`

```up
func eighTridiagReduceSimd(pz: Ptr, pq: Ptr, pd: Ptr, pe: Ptr, n: int) -> nil
```

Phase 1 of symmetric eigensolver: SIMD Householder tridiagonalization (TRED2) reducing A into tridiagonal (d, e) and orthogonal Q.

Parameters:
- `pz`: Pointer to working copy of symmetric matrix [n, n].
- `pq`: Pointer to output orthogonal matrix Q [n, n] (stored row-major by eigenvector).
- `pd`: Pointer to output diagonal vector d [n].
- `pe`: Pointer to output subdiagonal vector e [n].
- `n`: Matrix dimension.

### `eighWilkinsonQl`

```up
func eighWilkinsonQl(pd: Ptr, pe: Ptr, pq: Ptr, po: Ptr, n: int) -> nil
```

Phase 2 of symmetric eigensolver: implicit Wilkinson-shift QL iteration on tridiagonal (d, e) and ascending eigenvalue sort.

Parameters:
- `pd`: Pointer to diagonal vector d [n], overwritten with sorted eigenvalues.
- `pe`: Pointer to subdiagonal vector e [n].
- `pq`: Pointer to orthogonal matrix Q [n, n], updated with Givens rotations.
- `po`: Pointer to integer permutation indices [n] tracking eigenvector order.
- `n`: Matrix dimension.

### `eighSimdCore`

```up
func eighSimdCore(aData: List<float>, n: int, valsOut: List<float>, vecsOut: List<float>, zFlat: List<float>, qFlat: List<float>, eBuf: List<float>, orderBuf: List<int>, writeCols: bool) -> nil
```

Compute symmetric eigendecomposition via two-phase SIMD Householder TRED2 and Wilkinson QL iteration.

Parameters:
- `aData`: Contiguous symmetric matrix data [n * n].
- `n`: Matrix dimension.
- `valsOut`: Output ascending eigenvalues [n].
- `vecsOut`: Output column eigenvectors [n * n] when writeCols is true.
- `zFlat`: Scratch matrix buffer [n * n].
- `qFlat`: Scratch eigenvector row buffer [n * n].
- `eBuf`: Scratch subdiagonal buffer [n].
- `orderBuf`: Scratch integer order buffer [n].
- `writeCols`: When true, transposes sorted eigenvectors into column-major vecsOut.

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

Compute all eigenvalues and eigenvectors of a real symmetric matrix via SIMD Householder TRED2 + Wilkinson QL or zero-copy LAPACK dsyevd_.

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

Compute the thin Singular Value Decomposition A = U * diag(s) * V^T via zero-transpose Gram+SIMD eigh or LAPACK dgesdd_.

Parameters:
- `a`: Input 2D matrix of shape [m, n].

Returns: SvdResult with singular values sorted descending.

### `svdCompleteOrthoCol`

```up
func svdCompleteOrthoCol(uData: List<float>, m: int, n: int, col: int) -> nil
```

Complete missing orthonormal columns of U [m, n] via Modified Gram-Schmidt for zero singular values.

Parameters:
- `uData`: Row-major output matrix U [m, n].
- `m`: Row count.
- `n`: Column count (m >= n).
- `col`: Target column index to fill with a unit vector orthogonal to columns 0..col-1.

### `svdJacobiInto`

```up
func svdJacobiInto(aa: NdArray, uOut: NdArray, sOut: NdArray, vtOut: NdArray) -> nil
```

Compute high-precision thin SVD of an m x n (m >= n) matrix via one-sided Jacobi orthogonalization. Avoids forming A^T A, preserving full float64 precision on ill-conditioned, Hilbert, and rank-deficient matrices.

Parameters:
- `aa`: Contiguous input matrix [m, n] with m >= n.
- `uOut`: Pre-allocated output matrix U [m, n].
- `sOut`: Pre-allocated output singular value vector S [n].
- `vtOut`: Pre-allocated output matrix V^T [n, n].

### `svdInto`

```up
func svdInto(a: NdArray, uOut: NdArray, sOut: NdArray, vtOut: NdArray, ws: LinalgWorkspace) -> nil
```

Compute thin SVD A = U * diag(s) * Vt into pre-allocated output arrays reusing a LinalgWorkspace. Uses zero-transpose Gram + SIMD eigendecomposition for well-conditioned matrices up to 128x128, automatically falling back to zero-transpose LAPACK dgesdd_ for ill-conditioned or larger matrices.

Parameters:
- `a`: Input 2D matrix [m, n].
- `uOut`: Pre-allocated contiguous 2D matrix [m, min(m, n)].
- `sOut`: Pre-allocated contiguous 1D vector [min(m, n)].
- `vtOut`: Pre-allocated contiguous 2D matrix [min(m, n), n].
- `ws`: Reusable LinalgWorkspace instance.

### `eighInto`

```up
func eighInto(a: NdArray, valsOut: NdArray, vecsOut: NdArray, ws: LinalgWorkspace) -> nil
```

Compute symmetric eigendecomposition A = V * diag(w) * V^T into pre-allocated output arrays reusing a LinalgWorkspace. Uses flat-buffer <4 x double> SIMD Householder TRED2 + Wilkinson QL for n <= 128 and zero-copy LAPACK dsyevd_ for larger matrices.

Parameters:
- `a`: Square symmetric 2D matrix [n, n].
- `valsOut`: Pre-allocated contiguous 1D vector [n] overwritten with ascending eigenvalues.
- `vecsOut`: Pre-allocated contiguous 2D matrix [n, n] overwritten with column eigenvectors.
- `ws`: Reusable LinalgWorkspace instance.

### `SchurResult`

```up
class SchurResult
```

Real Schur decomposition A = Q * T * Q^T with orthogonal Q and quasi-upper-triangular T.

Fields:
- `t: NdArray`
- `q: NdArray`

### `SchurResult.init`

```up
func SchurResult.init(t: NdArray, q: NdArray) -> SchurResult
```

Initialize a SchurResult container.

Parameters:
- `t`: Quasi-upper-triangular real Schur factor [n, n].
- `q`: Orthogonal similarity factor [n, n].

### `ComplexEigResult`

```up
class ComplexEigResult
```

General complex eigendecomposition A * V = V * diag(lambda) storing real and imaginary parts separately.

Fields:
- `re: NdArray`
- `im: NdArray`
- `vecRe: NdArray`
- `vecIm: NdArray`

### `ComplexEigResult.init`

```up
func ComplexEigResult.init(re: NdArray, im: NdArray, vecRe: NdArray, vecIm: NdArray) -> ComplexEigResult
```

Initialize a ComplexEigResult container.

Parameters:
- `re`: Real parts of eigenvalues [n].
- `im`: Imaginary parts of eigenvalues [n].
- `vecRe`: Real parts of column eigenvectors [n, n].
- `vecIm`: Imaginary parts of column eigenvectors [n, n].

### `linalgHessenberg`

```up
func linalgHessenberg(a: NdArray) -> SchurResult
```

Reduce a square real matrix to upper Hessenberg form A = Q * H * Q^T using Householder reflectors.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: SchurResult where t is upper Hessenberg H and q is orthogonal Q.

### `schurApplyReflector`

```up
func schurApplyReflector(h: List<float>, q: List<float>, n: int, r: int, kLeft: int, p: int, x: float, y: float, z: float, len3: bool) -> nil
```

Apply a 2x2 or 3x3 Householder similarity reflection during Francis QR bulge chasing.

Parameters:
- `h`: Row-major Hessenberg matrix buffer [n * n].
- `q`: Row-major orthogonal matrix buffer [n * n].
- `n`: Matrix order.
- `r`: Row index of top of reflector.
- `kLeft`: Leftmost column affected in left update.
- `p`: Rightmost active index.
- `x`: First reflector vector component.
- `y`: Second reflector vector component.
- `z`: Third reflector vector component (unused when len3 is false).
- `len3`: True for 3-element reflector, false for 2-element reflector.

### `schurStandardize2x2`

```up
func schurStandardize2x2(h: List<float>, q: List<float>, n: int, k: int) -> nil
```

Standardize a 2x2 diagonal block (k, k+1) in real Schur form via a single Givens rotation. Diagonalizes the 2x2 block when its eigenvalues are real, or equalizes its diagonals when complex.

Parameters:
- `h`: Row-major quasi-triangular matrix buffer [n * n].
- `q`: Row-major orthogonal matrix buffer [n * n].
- `n`: Matrix order.
- `k`: Top-left index of the 2x2 block.

### `linalgSchur`

```up
func linalgSchur(a: NdArray) -> SchurResult
```

Compute the real Schur decomposition A = Q * T * Q^T via Hessenberg reduction and Francis double-shift QR. Orthogonal Q satisfies Q^T * Q = I and quasi-upper-triangular T has 1x1 real eigenvalue blocks and 2x2 real Schur blocks for complex conjugate eigenvalue pairs.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: SchurResult with T (.t) and orthogonal Q (.q).

### `schurBackSubEigvec`

```up
func schurBackSubEigvec(t: List<float>, n: int, k: int, wr: float, wi: float, yr: List<float>, yi: List<float>) -> nil
```

Solve upper quasi-triangular (T - (wr + i*wi) I) y = 0 by complex back-substitution from column k.

Parameters:
- `t`: Row-major real Schur matrix buffer [n * n].
- `n`: Matrix order.
- `k`: Starting block index (1x1 when wi == 0, or lower index k+1 of 2x2 block when wi != 0).
- `wr`: Real part of eigenvalue.
- `wi`: Imaginary part of eigenvalue.
- `yr`: Output real eigenvector components in Schur basis [n].
- `yi`: Output imaginary eigenvector components in Schur basis [n].

### `linalgEigComplex`

```up
func linalgEigComplex(a: NdArray) -> ComplexEigResult
```

Compute all complex eigenvalues and column eigenvectors of a general real square matrix via Real Schur form. Satisfies A * (vecRe[:, k] + i*vecIm[:, k]) = (re[k] + i*im[k]) * (vecRe[:, k] + i*vecIm[:, k]).

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: ComplexEigResult containing real/imaginary eigenvalues and column eigenvectors.

### `linalgEigvals`

```up
func linalgEigvals(a: NdArray) -> NdArray
```

Compute the eigenvalues (real parts for general matrices, exact ascending for symmetric) via Real Schur decomposition.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: 1D NdArray of eigenvalues.

### `linalgEig`

```up
func linalgEig(a: NdArray) -> EighResult
```

Compute eigenvalues and column eigenvectors of a square matrix, matching NumPy linalg.eig. Uses SIMD TRED2 + Wilkinson QL for symmetric matrices and Real Schur decomposition + back-substitution for general matrices.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: EighResult containing eigenvalues (.values) and column eigenvectors (.vectors).

### `luSolveBlockedInto`

```up
func luSolveBlockedInto(aData: List<float>, bData: List<float>, n: int, xOut: List<float>, aWork: List<float>, ipiv: List<int>, useBlas: bool) -> nil
```

Blocked+recursive column-major LU solver A * x = b using zero-transpose B = A^T = P * L * U, pure-up SIMD panels, outer Level-3 CBLAS, and 8-wide SIMD triangular solves. Uses 48-wide panels factored via pure-up Toledo 4x8 SIMD recursion and dispatches very large trailing updates (rem >= 320) to CBLAS dtrsm/dgemm.

Parameters:
- `aData`: Contiguous square matrix data [n * n].
- `bData`: Contiguous RHS vector data [n].
- `n`: Square system order.
- `xOut`: Pre-allocated solution float64 buffer [n].
- `aWork`: Pre-allocated float64 scratch buffer of length >= n * n.
- `ipiv`: Pre-allocated int64 row pivot buffer [n].
- `useBlas`: When true, dispatches large trailing updates (rem >= 320) to CBLAS Level-3 kernels.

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

Compute the exact matrix inverse A^-1 by solving A * X = I via SIMD row-major simultaneous triangular solves.

Parameters:
- `a`: Nonsingular square 2D matrix [n, n].

Returns: Inverse matrix of shape [n, n].

### `linalgLstsq`

```up
func linalgLstsq(a: NdArray, b: NdArray) -> NdArray
```

Solve a linear least-squares problem min ||A * x - b||_2 via QR factorization with SVD minimum-norm fallback. Handles overdetermined (m >= n), underdetermined (m < n), and rank-deficient matrices matching NumPy linalg.lstsq.

Parameters:
- `a`: Design matrix of shape [m, n].
- `b`: Observation vector of length m.

Returns: Minimum-norm least-squares solution vector x of shape [n].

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

Compute the L2 norm condition number sigma_max / sigma_min of a 2D matrix (clamped at 1e15 when singular).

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

### `ndMatrixPower`

```up
func ndMatrixPower(a: NdArray, n: int) -> NdArray
```

Raise a square 2D matrix to an integer power n (including n == 0 and negative n via inverse), matching NumPy linalg.matrix_power.

Parameters:
- `a`: Square 2D matrix [m, m].
- `n`: Integer exponent (negative uses matrix inverse).

Returns: Matrix raised to power n.

### `SlogdetResult`

```up
class SlogdetResult
```

Sign and natural logarithm of the absolute determinant returned by linalgSlogdet.

Fields:
- `sign: float`
- `logabsdet: float`

### `SlogdetResult.init`

```up
func SlogdetResult.init(sign: float, logabsdet: float) -> SlogdetResult
```

Initialize a SlogdetResult container.

Parameters:
- `sign`: Sign of determinant (-1.0, 0.0, or 1.0).
- `logabsdet`: Natural log of |det(A)|.

### `linalgSlogdet`

```up
func linalgSlogdet(a: NdArray) -> SlogdetResult
```

Compute sign and log(|det(A)|) via LU decomposition without overflow, matching NumPy linalg.slogdet.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: SlogdetResult containing sign and logabsdet.

### `linalgNormOrder`

```up
func linalgNormOrder(a: NdArray, ord: str = "fro") -> float
```

Compute vector or matrix norm by order string ("fro", "2", "1", "inf", "-inf", "nuc"), matching NumPy linalg.norm.

Parameters:
- `a`: Input NdArray.
- `ord`: Norm order string (default "fro").

Returns: Non-negative scalar norm.

### `solveTriangular`

```up
func solveTriangular(a: NdArray, b: NdArray, lower: bool = true) -> NdArray
```

Solve a triangular linear system A * x = b in O(n^2) time via forward or backward substitution.

Parameters:
- `a`: Square triangular 2D NdArray of shape [n, n].
- `b`: Right-hand side 1D vector NdArray of length n.
- `lower`: When true, treat a as lower triangular; when false, treat a as upper triangular (default true).

Returns: Solution vector NdArray of shape [n].

```up
l = ndMat(2, 2, [2.0, 0.0, 1.0, 3.0])
x = solveTriangular(l, ndVec([4.0, 5.0]), true)
```

### `choleskySolve`

```up
func choleskySolve(l: NdArray, b: NdArray) -> NdArray
```

Solve a symmetric positive definite linear system L * L^T * x = b using a precomputed lower Cholesky factor L. Runs forward substitution L * y = b followed by backward substitution L^T * x = y in O(n^2) time.

Parameters:
- `l`: Lower triangular Cholesky factor of shape [n, n] produced by cholesky(a).
- `b`: Right-hand side 1D vector NdArray of length n.

Returns: Solution vector NdArray of shape [n].

```up
a = ndMat(2, 2, [4.0, 2.0, 2.0, 3.0])
l = cholesky(a)
x = choleskySolve(l, ndVec([6.0, 5.0]))
```

### `linalgSolveInto`

```up
func linalgSolveInto(a: NdArray, b: NdArray, out: NdArray, ws: LinalgWorkspace) -> nil
```

Solve A * x = b into pre-allocated vector out [n] reusing a LinalgWorkspace with zero heap allocations. Uses blocked right-looking row-major LU with <4 x double> SIMD panels and Level-3 CBLAS dtrsm/dgemm (falling back automatically to pure-up SIMD trailing updates when BLAS is unavailable).

Parameters:
- `a`: Square 2D coefficient matrix [n, n].
- `b`: Right-hand side 1D vector [n].
- `out`: Pre-allocated contiguous 1D solution vector [n].
- `ws`: Reusable LinalgWorkspace instance.

### `linalgSolveMat`

```up
func linalgSolveMat(a: NdArray, b: NdArray) -> NdArray
```

Solve a matrix system A * X = B for multiple right-hand sides via a single LU factorization.

Parameters:
- `a`: Square nonsingular 2D matrix [n, n].
- `b`: Right-hand side 2D matrix [n, k].

Returns: Solution matrix X of shape [n, k].

### `linalgExpm`

```up
func linalgExpm(a: NdArray) -> NdArray
```

Compute the matrix exponential exp(A) via Higham (2005) scaling-and-squaring Pade [13/13] approximant. Matches scipy.linalg.expm to near machine precision (< 1e-13) for general real square matrices.

Parameters:
- `a`: Square 2D matrix [n, n].

Returns: Matrix exponential exp(A) of shape [n, n].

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

### `NdArray.matmulPar`

```up
func NdArray.matmulPar(other: NdArray, workers: int = 4) -> NdArray
```

Fluent parallel matrix multiplication receiver calling ndMatmulPar(this, other, workers).

Parameters:
- `other`: Right 2D NdArray operand.
- `workers`: Number of parallel upflow workers (default 4).

Returns: Matrix product NdArray.

### `NdArray.solve`

```up
func NdArray.solve(b: NdArray) -> NdArray
```

Fluent linear system solver receiver calling linalgSolve(this, b).

Parameters:
- `b`: Right-hand side vector or matrix.

Returns: Solution NdArray x solving A x = b.

### `NdArray.inv`

```up
func NdArray.inv() -> NdArray
```

Fluent matrix inverse receiver calling linalgInv(this).

Returns: Inverse 2D NdArray.

### `NdArray.pinv`

```up
func NdArray.pinv(rcond: float = 1e-12) -> NdArray
```

Fluent Moore-Penrose pseudoinverse receiver calling linalgPinv(this, rcond).

Parameters:
- `rcond`: Relative singular value cutoff (default 1e-12).

Returns: Pseudoinverse 2D NdArray.

### `NdArray.det`

```up
func NdArray.det() -> float
```

Fluent matrix determinant receiver calling linalgDet(this).

Returns: Scalar determinant.

### `NdArray.slogdet`

```up
func NdArray.slogdet() -> SlogdetResult
```

Fluent sign-and-log-determinant receiver calling linalgSlogdet(this).

Returns: SlogdetResult.

### `NdArray.rank`

```up
func NdArray.rank(tol: float = 1e-10) -> int
```

Fluent numerical rank receiver calling linalgMatrixRank(this, tol).

Parameters:
- `tol`: Singular value cutoff (default 1e-10).

Returns: Integer matrix rank.

### `NdArray.cond`

```up
func NdArray.cond() -> float
```

Fluent condition number receiver calling linalgCond(this).

Returns: Condition number scalar.

### `NdArray.svd`

```up
func NdArray.svd() -> SvdResult
```

Fluent SVD receiver calling svd(this).

Returns: SvdResult.

### `NdArray.qr`

```up
func NdArray.qr() -> QrResult
```

Fluent QR decomposition receiver calling qrDecomp(this).

Returns: QrResult.

### `NdArray.cholesky`

```up
func NdArray.cholesky() -> NdArray
```

Fluent Cholesky factorization receiver calling cholesky(this).

Returns: Lower-triangular Cholesky factor L.

### `NdArray.lu`

```up
func NdArray.lu() -> LuResult
```

Fluent LU decomposition receiver calling luDecomp(this).

Returns: LuResult.

### `NdArray.eigh`

```up
func NdArray.eigh() -> EighResult
```

Fluent symmetric eigendecomposition receiver calling eigh(this).

Returns: EighResult.

### `NdArray.eig`

```up
func NdArray.eig() -> EighResult
```

Fluent general eigendecomposition receiver calling linalgEig(this).

Returns: EighResult.

### `NdArray.eigvals`

```up
func NdArray.eigvals() -> NdArray
```

Fluent eigenvalues receiver calling linalgEigvals(this).

Returns: 1D NdArray of eigenvalues.

### `NdArray.lstsq`

```up
func NdArray.lstsq(b: NdArray) -> NdArray
```

Fluent least-squares receiver calling linalgLstsq(this, b).

Parameters:
- `b`: Right-hand side NdArray.

Returns: Least-squares solution NdArray.

### `NdArray.kron`

```up
func NdArray.kron(other: NdArray) -> NdArray
```

Fluent Kronecker product receiver calling ndKron(this, other).

Parameters:
- `other`: Right NdArray operand.

Returns: Kronecker product NdArray.

### `NdArray.outer`

```up
func NdArray.outer(other: NdArray) -> NdArray
```

Fluent outer product receiver calling ndOuter(this, other).

Parameters:
- `other`: Right vector NdArray.

Returns: Outer product 2D NdArray.

### `NdArray.inner`

```up
func NdArray.inner(other: NdArray) -> NdArray
```

Fluent inner product receiver calling ndInner(this, other).

Parameters:
- `other`: Right NdArray.

Returns: Inner product NdArray.

### `NdArray.cross`

```up
func NdArray.cross(other: NdArray) -> NdArray
```

Fluent 3D cross product receiver calling ndCross(this, other).

Parameters:
- `other`: Right 3 element vector NdArray.

Returns: Cross product 1D NdArray.

### `NdArray.matrixPower`

```up
func NdArray.matrixPower(n: int) -> NdArray
```

Fluent matrix power receiver calling ndMatrixPower(this, n).

Parameters:
- `n`: Integer exponent.

Returns: Matrix raised to power n.

### `NdArray.normOrd`

```up
func NdArray.normOrd(ord: str = "fro") -> float
```

Fluent parameterized norm receiver calling linalgNormOrder(this, ord).

Parameters:
- `ord`: Norm order string ("fro", "2", "1", "inf", "-inf", "nuc").

Returns: Non-negative scalar norm.

### `NdArray.solveTriangular`

```up
func NdArray.solveTriangular(b: NdArray, lower: bool = true) -> NdArray
```

Fluent triangular system solver receiver calling solveTriangular(this, b, lower).

Parameters:
- `b`: Right-hand side 1D NdArray.
- `lower`: True for lower triangular, false for upper triangular (default true).

Returns: Solution vector NdArray.

### `NdArray.choleskySolve`

```up
func NdArray.choleskySolve(b: NdArray) -> NdArray
```

Fluent Cholesky factor solve receiver calling choleskySolve(this, b).

Parameters:
- `b`: Right-hand side 1D NdArray.

Returns: Solution vector NdArray.

### `NdArray.matmulInto`

```up
func NdArray.matmulInto(other: NdArray, out: NdArray) -> NdArray
```

Fluent zero-allocation in-place matrix multiplication receiver calling ndMatmulInto(this, other, out).

Parameters:
- `other`: Right 2D matrix NdArray [k, n].
- `out`: Pre-allocated contiguous 2D output matrix [m, n].

Returns: The populated output NdArray for chaining.

### `NdArray.schur`

```up
func NdArray.schur() -> SchurResult
```

Fluent Real Schur decomposition wrapper calling linalgSchur(this).

Returns: SchurResult with T and orthogonal Q.

### `NdArray.eigComplex`

```up
func NdArray.eigComplex() -> ComplexEigResult
```

Fluent complex eigendecomposition wrapper calling linalgEigComplex(this).

Returns: ComplexEigResult with real and imaginary eigenvalues and eigenvectors.

### `NdArray.expm`

```up
func NdArray.expm() -> NdArray
```

Fluent matrix exponential wrapper calling linalgExpm(this).

Returns: Matrix exponential exp(A).

### `NdArray.matvec`

```up
func NdArray.matvec(x: NdArray) -> NdArray
```

Fluent matrix-vector product calling ndMatvec(this, x).

Parameters:
- `x`: Input 1D vector NdArray.

Returns: Product vector NdArray.

### `NdArray.bmm`

```up
func NdArray.bmm(other: NdArray) -> NdArray
```

Fluent batched 3D matrix multiplication calling ndBmm(this, other).

Parameters:
- `other`: Right 3D NdArray of shape [b, k, n].

Returns: Batched product NdArray of shape [b, m, n].

### `NdArray.vdot`

```up
func NdArray.vdot(other: NdArray) -> float
```

Fluent flattened vector dot product calling ndVdot(this, other).

Parameters:
- `other`: Right NdArray operand.

Returns: Scalar inner product.

### `NdArray.tensordot`

```up
func NdArray.tensordot(other: NdArray, axes: int = 1) -> NdArray
```

Fluent tensor contraction along trailing/leading axes calling ndTensordot(this, other, axes).

Parameters:
- `other`: Right tensor NdArray.
- `axes`: Number of trailing axes of this and leading axes of other to contract (default 1).

Returns: Contracted tensor NdArray.

### `NdArray.solveMat`

```up
func NdArray.solveMat(b: NdArray) -> NdArray
```

Fluent multi-RHS linear system solver calling linalgSolveMat(this, b).

Parameters:
- `b`: Right-hand side 2D matrix [n, nrhs].

Returns: Solution matrix X [n, nrhs] satisfying A X = B.

### `NdArray.solveInto`

```up
func NdArray.solveInto(b: NdArray, out: NdArray, ws: LinalgWorkspace) -> NdArray
```

Fluent zero-allocation LU solve writing into pre-allocated out using ws.

Parameters:
- `b`: Right-hand side vector NdArray.
- `out`: Pre-allocated contiguous solution NdArray.
- `ws`: Reusable LinalgWorkspace.

Returns: Populated out NdArray for chaining.

### `NdArray.choleskyInto`

```up
func NdArray.choleskyInto(out: NdArray, ws: LinalgWorkspace) -> NdArray
```

Fluent zero-allocation Cholesky factorization writing into pre-allocated out using ws.

Parameters:
- `out`: Pre-allocated contiguous lower-triangular NdArray.
- `ws`: Reusable LinalgWorkspace.

Returns: Populated out NdArray for chaining.

### `NdArray.powerIteration`

```up
func NdArray.powerIteration(tol: float = 1e-10, maxIter: int = 200) -> PowerIterResult
```

Fluent dominant eigenpair solver calling powerIteration(this, tol, maxIter).

Parameters:
- `tol`: Convergence tolerance (default 1e-10).
- `maxIter`: Maximum iterations (default 200).

Returns: PowerIterResult holding dominant eigenvalue and eigenvector.

### `NdArray.hessenberg`

```up
func NdArray.hessenberg() -> SchurResult
```

Fluent upper Hessenberg reduction calling linalgHessenberg(this).

Returns: SchurResult holding upper Hessenberg H in t and orthogonal Q in q.

### `NdArray.normFrob`

```up
func NdArray.normFrob() -> float
```

Fluent Frobenius norm calling linalgNormFrob(this).

Returns: Scalar Frobenius norm.

### `[NdArray].multiDot`

```up
func [NdArray].multiDot() -> NdArray
```

Multiply a chain of 2D matrices using optimal DP parenthesization (ndMultiDot).

Returns: Product 2D NdArray.

### `QrResult.reconstruct`

```up
func QrResult.reconstruct() -> NdArray
```

Reconstruct A = Q * R from a QrResult for residual verification and chaining.

Returns: Reconstructed 2D NdArray Q * R.

### `SvdResult.reconstruct`

```up
func SvdResult.reconstruct() -> NdArray
```

Reconstruct A = U * diag(s) * V^T from an SvdResult for low-rank approximation and chaining.

Returns: Reconstructed 2D NdArray.

### `SchurResult.reconstruct`

```up
func SchurResult.reconstruct() -> NdArray
```

Reconstruct A = Q * T * Q^T from a SchurResult for residual verification and chaining.

Returns: Reconstructed 2D NdArray.

<a id="fft"></a>
## FFT, Bluestein, DCT/DST, and Spectral Analysis

Radix-2/4 Cooley-Tukey FFT, Bluestein O(n log n) arbitrary/prime-length FFT, 2D/N-D FFT, DCT/DST Type-II/III, FFTW3 plans, Welch PSD, and 1D convolution.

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

### `fftRadix2SmallStages`

```up
func fftRadix2SmallStages(re: List<float>, im: List<float>, n: int, inverse: bool) -> nil
```

Execute in-place radix-2/4/8 butterfly stages for small transform sizes (n >= 2, 4, 8).

Parameters:
- `re`: Mutable real component buffer of length n.
- `im`: Mutable imaginary component buffer of length n.
- `n`: Power-of-2 transform length.
- `inverse`: When true, computes inverse butterfly phase signs.

### `fftRadix2LargeStages`

```up
func fftRadix2LargeStages(re: List<float>, im: List<float>, n: int, inverse: bool) -> nil
```

Execute fused radix-4 and final radix-2 butterfly stages for stage sizes >= 16.

Parameters:
- `re`: Mutable real component buffer of length n.
- `im`: Mutable imaginary component buffer of length n.
- `n`: Power-of-2 transform length.
- `inverse`: When true, computes inverse butterfly phase signs.

### `fftRadix2Stages`

```up
func fftRadix2Stages(re: List<float>, im: List<float>, n: int, inverse: bool) -> nil
```

Execute in-place radix-2/radix-4 Cooley-Tukey FFT stages on bit-reversed arrays.

Parameters:
- `re`: Mutable real component buffer (already bit-reversed).
- `im`: Mutable imaginary component buffer (already bit-reversed).
- `n`: Power-of-2 transform length.
- `inverse`: When true, computes the inverse transform and scales by 1/n.

### `fftRadix2`

```up
func fftRadix2(reIn: List<float>, imIn: List<float>, inverse: bool) -> ComplexVec
```

Compute an in-place iterative radix-2 Cooley-Tukey FFT or inverse FFT. Uses single-pass bit-reversal copy, fused multiplication-free stages 2, 4, and 8, and precomputed per-stage twiddle tables to enable vectorization of inner butterflies.

Parameters:
- `reIn`: Input real components (length must be a power of 2).
- `imIn`: Input imaginary components (same length as reIn).
- `inverse`: When true, computes the inverse transform scaled by 1/n.

Returns: Transformed ComplexVec.

### `fftRealPacked`

```up
func fftRealPacked(src: List<float>, fullOut: bool) -> ComplexVec
```

Compute a power-of-2 real-input FFT via a single-pass bit-reversed N/2 point complex transform. Cuts butterfly count and working memory in half compared to zero-padded complex FFT.

Parameters:
- `src`: Real input float64 list of power-of-2 length n >= 4.
- `fullOut`: When true, mirrors Hermitian conjugates to produce all n bins; when false, returns n/2 + 1 bins.

Returns: ComplexVec spectrum.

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

### `fftBluestein`

```up
func fftBluestein(reIn: List<float>, imIn: List<float>, inverse: bool) -> ComplexVec
```

Compute an exact O(n log n) Discrete Fourier Transform for arbitrary (including prime) lengths via Bluestein chirp-z. Reduces an arbitrary-length DFT to a power-of-2 circular convolution of size M >= 2n - 1, achieving O(n log n) time and < 1e-13 accuracy for prime sizes (17, 97, 1009, ...).

Parameters:
- `reIn`: Input real components of length n.
- `imIn`: Input imaginary components of length n.
- `inverse`: When true, computes the inverse DFT scaled by 1/n.

Returns: Transformed ComplexVec of length n.

### `dct`

```up
func dct(x: NdArray, ortho: bool = false) -> NdArray
```

Compute the 1D Type-II Discrete Cosine Transform (DCT-II) in O(n log n) time via Makhoul FFT. Matches scipy.fft.dct(x, type=2, norm="ortho" if ortho else None).

Parameters:
- `x`: Real 1D input NdArray.
- `ortho`: When true, applies orthonormal scaling so ||dct(x, true)||_2 == ||x||_2 (default false).

Returns: 1D NdArray of DCT-II coefficients.

### `idct`

```up
func idct(y: NdArray, ortho: bool = false) -> NdArray
```

Compute the 1D inverse Type-II Discrete Cosine Transform (IDCT / scaled DCT-III) in O(n log n) time. Exact inverse of dct(x, ortho) matching scipy.fft.idct(y, type=2, norm="ortho" if ortho else None).

Parameters:
- `y`: Real 1D DCT-II spectrum NdArray.
- `ortho`: Must match the ortho flag used in the forward dct call (default false).

Returns: Reconstructed 1D signal NdArray.

### `dst`

```up
func dst(x: NdArray, ortho: bool = false) -> NdArray
```

Compute the 1D Type-II Discrete Sine Transform (DST-II) in O(n log n) time. Matches scipy.fft.dst(x, type=2, norm="ortho" if ortho else None).

Parameters:
- `x`: Real 1D input NdArray.
- `ortho`: When true, applies orthonormal scaling (default false).

Returns: 1D NdArray of DST-II coefficients.

### `idst`

```up
func idst(y: NdArray, ortho: bool = false) -> NdArray
```

Compute the 1D inverse Type-II Discrete Sine Transform (IDST / scaled DST-III) in O(n log n) time. Exact inverse of dst(x, ortho) matching scipy.fft.idst(y, type=2, norm="ortho" if ortho else None).

Parameters:
- `y`: Real 1D DST-II spectrum NdArray.
- `ortho`: Must match the ortho flag used in the forward dst call (default false).

Returns: Reconstructed 1D signal NdArray.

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

Compute the one-sided real FFT returning the first n/2 + 1 non-negative frequency bins. Uses an N/2 point real-packed transform for power-of-2 inputs to halve FLOPs and memory.

Parameters:
- `x`: Real input NdArray.

Returns: Half-spectrum ComplexVec of length x.size / 2 + 1.

### `irfft`

```up
func irfft(spec: ComplexVec, n: int) -> NdArray
```

Compute the inverse one-sided real FFT by reconstructing Hermitian symmetry.

Parameters:
- `spec`: Half-spectrum ComplexVec returned by rfft.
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

Compute the full discrete linear 1D convolution of 2 arrays.

Parameters:
- `a`: First 1D input signal.
- `b`: Second 1D kernel or signal.

Returns: 1D NdArray of length a.size + b.size - 1.

### `ndCorrelate1D`

```up
func ndCorrelate1D(a: NdArray, b: NdArray) -> NdArray
```

Compute the full discrete 1D cross-correlation of 2 arrays.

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

Generate a Blackman 3 term window of length n for high side-lobe attenuation.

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

### `rfftfreq`

```up
func rfftfreq(n: int, d: float = 1.0) -> NdArray
```

Return the Discrete Fourier Transform sample frequencies for real-input rfft, matching NumPy fft.rfftfreq.

Parameters:
- `n`: Window length (> 0).
- `d`: Sample spacing (default 1.0).

Returns: 1D NdArray of length n / 2 + 1 containing non-negative frequencies.

### `ifftshift`

```up
func ifftshift(x: NdArray) -> NdArray
```

Inverse of fftshift: undo zero-frequency centering, matching NumPy fft.ifftshift.

Parameters:
- `x`: Shifted 1D NdArray.

Returns: Unshifted 1D NdArray.

### `correlate1d`

```up
func correlate1d(a: NdArray, v: NdArray, mode: str = "full") -> NdArray
```

Compute 1D cross-correlation of 2 sequences, matching NumPy correlate.

Parameters:
- `a`: First 1D NdArray.
- `v`: Second 1D NdArray.
- `mode`: Output mode: "full", "same", or "valid" (default "full").

Returns: Cross-correlated 1D NdArray.

### `ndInterp`

```up
func ndInterp(x: NdArray, xp: NdArray, fp: NdArray) -> NdArray
```

1D piecewise linear interpolation over monotonically increasing knots, matching NumPy interp.

Parameters:
- `x`: Query coordinates NdArray.
- `xp`: Monotonically increasing knot x-coordinates.
- `fp`: Knot y-values matching xp.size.

Returns: 1D NdArray of interpolated values clamped at endpoints.

### `WelchResult`

```up
class WelchResult
```

Power spectral density result returned by Welch's overlapped periodogram estimator.

Fields:
- `freqs: NdArray`
- `psd: NdArray`

### `WelchResult.init`

```up
func WelchResult.init(freqs: NdArray, psd: NdArray) -> WelchResult
```

Construct a WelchResult holding frequency bins and averaged power spectral density.

Parameters:
- `freqs`: 1D NdArray of non-negative frequencies in Hz.
- `psd`: 1D NdArray of one-sided power spectral density estimates.

### `welchPsd`

```up
func welchPsd(signal: NdArray, fs: float = 1.0, nperseg: int = 256) -> WelchResult
```

Estimate the one-sided power spectral density using Welch's overlapped Hann-windowed periodogram. Divides the signal into 50% overlapping segments of length nperseg, removes segment means, applies a Hann taper, and averages scaled |RFFT|^2 magnitudes to reduce variance.

Parameters:
- `signal`: 1D real input NdArray.
- `fs`: Sampling frequency in Hz (default 1.0).
- `nperseg`: Segment length (clamped to signal.size, default 256).

Returns: WelchResult containing freqs and one-sided psd arrays of length nperseg / 2 + 1.

```up
t = ndLinspace(0.0, 1.0, 256)
sig = ndSin(ndMulScalar(t, 2.0 * NUM_PI * 16.0))
w = welchPsd(sig, 256.0, 64)
```

### `fftBitRevTable`

```up
func fftBitRevTable(n: int) -> List<int>
```

Precompute bit-reversal permutation table for power-of-2 length n.

Parameters:
- `n`: Power-of-2 transform length.

Returns: Bit-reversed index list of length n.

### `fftForwardTwiddles`

```up
func fftForwardTwiddles(n: int) -> List<List<float>>
```

Precompute packed forward twiddle cosine and sine tables for stages >= 16 of length n.

Parameters:
- `n`: Power-of-2 transform length.

Returns: 2 element list [twRe, twIm].

### `fftStagesPrecomp`

```up
func fftStagesPrecomp(re: List<float>, im: List<float>, n: int, twRe: List<float>, twIm: List<float>) -> nil
```

Run in-place forward radix-2 stages on bit-reversed buffers using precomputed twiddle tables.

Parameters:
- `re`: Bit-reversed real buffer of length n.
- `im`: Bit-reversed imaginary buffer of length n.
- `n`: Power-of-2 transform length.
- `twRe`: Precomputed twiddle cosines from fftForwardTwiddles.
- `twIm`: Precomputed twiddle sines from fftForwardTwiddles.

### `fft2`

```up
func fft2(a: NdArray) -> ComplexMat
```

Compute the separable 2D forward Discrete Fourier Transform of a real 2D matrix. Uses precomputed twiddle/bit-reversal tables, N/2 real-packed row transforms, and Hermitian-conjugate column mirroring for power-of-2 shapes >= 4x4.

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

### `rfft2`

```up
func rfft2(a: NdArray) -> ComplexMat
```

Compute the 2D real-input FFT returning the non-redundant right half-spectrum [rows, cols/2 + 1], matching NumPy fft.rfft2.

Parameters:
- `a`: Real 2D NdArray of shape [rows, cols].

Returns: ComplexMat of shape [rows, cols / 2 + 1].

### `irfft2`

```up
func irfft2(spec: ComplexMat, origCols: int = -1) -> NdArray
```

Compute the inverse 2D real FFT from a half-spectrum ComplexMat, matching NumPy fft.irfft2.

Parameters:
- `spec`: Half-spectrum ComplexMat of shape [rows, cols/2 + 1].
- `origCols`: Original column count (defaults to 2 * (spec.cols - 1)).

Returns: Reconstructed real 2D NdArray of shape [rows, origCols].

### `fftn`

```up
func fftn(a: NdArray) -> ComplexVec
```

Compute a separable N-dimensional FFT over an arbitrary-rank real NdArray, matching NumPy fft.fftn.

Parameters:
- `a`: Input real NdArray of any rank >= 1.

Returns: ComplexVec containing flat row-major complex N-D spectrum of length a.size.

### `ifftn`

```up
func ifftn(spec: ComplexVec, shape: List<int>) -> ComplexVec
```

Compute the inverse N-dimensional FFT from a ComplexVec and target shape, matching NumPy fft.ifftn.

Parameters:
- `spec`: Flat N-D ComplexVec spectrum.
- `shape`: Target N-D shape whose product equals spec.len().

Returns: Reconstructed ComplexVec in row-major order.

### `fftRowStripPtr`

```up
func fftRowStripPtr(inPtr: Ptr, outRePtr: Ptr, outImPtr: Ptr, r0: int, r1: int, cols: int) -> int
```

Worker routine computing row-wise 1D FFTs for rows [r0, r1) directly in-place on shared CMem pointers with zero heap allocations.

Parameters:
- `inPtr`: Raw pointer to contiguous [rows, cols] float64 input.
- `outRePtr`: Raw pointer to [rows, cols] float64 output real buffer.
- `outImPtr`: Raw pointer to [rows, cols] float64 output imag buffer.
- `r0`: Inclusive start row.
- `r1`: Exclusive end row.
- `cols`: Number of columns per row (power of 2 uses in-place radix-2 butterfly; non-power-of-2 uses direct DFT).

Returns: Number of rows transformed.

### `fftBatchParallel`

```up
func fftBatchParallel(mat: NdArray, workers: int = 4) -> ComplexMat
```

Compute batched row-wise 1D FFTs across a 2D signal matrix in parallel via upflow workers.

Parameters:
- `mat`: 2D NdArray of shape [batch, n].
- `workers`: Number of parallel upflow workers (default 4).

Returns: ComplexMat of shape [batch, n] holding per-row spectra.

### `extFftwMalloc`

```up
func extFftwMalloc(n: int64) -> Ptr
```

External FFTW3 16/32-byte SIMD-aligned heap allocator (fftw_malloc).

### `extFftwFree`

```up
func extFftwFree(p: Ptr) -> nil
```

External FFTW3 aligned heap deallocator (fftw_free).

### `extFftwPlanR2C1D`

```up
func extFftwPlanR2C1D(n: int32, inPtr: Ptr, outPtr: Ptr, flags: int32) -> Ptr
```

External FFTW3 1D real-to-complex plan builder (fftw_plan_dft_r2c_1d).

### `extFftwPlanR2C2D`

```up
func extFftwPlanR2C2D(n0: int32, n1: int32, inPtr: Ptr, outPtr: Ptr, flags: int32) -> Ptr
```

External FFTW3 2D real-to-complex plan builder (fftw_plan_dft_r2c_2d).

### `extFftwExecR2C`

```up
func extFftwExecR2C(plan: Ptr, inPtr: Ptr, outPtr: Ptr) -> nil
```

External FFTW3 new-array real-to-complex executor (fftw_execute_dft_r2c).

### `extFftwDestroyPlan`

```up
func extFftwDestroyPlan(plan: Ptr) -> nil
```

External FFTW3 plan destructor (fftw_destroy_plan).

### `fftwProbeMode`

```up
func fftwProbeMode() -> int
```

Probe and cache optional system FFTW3 shared library at runtime without compile-time dependencies. Honors UP_NUM_NO_FFTW=1 to force pure-up FFT execution and UP_NUM_FFTW_LIB=/path/to/libfftw3.so.3.

Returns: Mode code: 2 when native FFTW3 is available, or 1 for pure-up fallback.

### `fftwResetProbe`

```up
func fftwResetProbe() -> nil
```

Reset the cached FFTW3 runtime probe state (useful after changing UP_NUM_NO_FFTW or UP_NUM_FFTW_LIB).

### `fftwIsAvailable`

```up
func fftwIsAvailable() -> bool
```

Return true when a native system FFTW3 library is available at runtime.

Returns: True when FFTW3 acceleration is active.

### `fftwBackend`

```up
func fftwBackend() -> str
```

Return the active FFT execution backend identifier ("fftw3" or "pure-up").

Returns: Backend name string.

### `fftUnpackR2C1D`

```up
func fftUnpackR2C1D(ob: Ptr, n: int, pRe: Ptr, pIm: Ptr) -> nil
```

Unpack an interleaved 1D FFTW3 R2C half-spectrum into full Hermitian-symmetric real and imaginary buffers.

Parameters:
- `ob`: Pointer to interleaved float64 complex half-spectrum of length (n/2 + 1) * 2.
- `n`: Full transform length (> 0).
- `pRe`: Destination real buffer pointer of length >= n.
- `pIm`: Destination imaginary buffer pointer of length >= n.

### `fftUnpackR2C2D`

```up
func fftUnpackR2C2D(ob: Ptr, r: int, col: int, pRe: Ptr, pIm: Ptr) -> nil
```

Unpack a 2D interleaved complex half-spectrum [rows, cols/2 + 1] into full split real/imag matrices with 2D Hermitian mirroring.

Parameters:
- `ob`: Pointer to interleaved float64 complex half-spectrum of shape [rows, cols/2 + 1].
- `r`: Row count (> 0).
- `col`: Column count (> 0).
- `pRe`: Destination row-major real buffer pointer of length >= r * col.
- `pIm`: Destination row-major imaginary buffer pointer of length >= r * col.

### `FftPlan`

```up
class FftPlan
```

Reusable 1D real-input FFT plan precomputing twiddle/bit-reversal tables and optional aligned FFTW3 plans. Eliminates repeated table construction and heap allocation across repeated transforms of fixed length n. Call destroy() when finished to release native FFTW3 resources if active.

Fields:
- `n: int`
- `half: int`
- `isPow2: bool`
- `useFftw: bool`
- `planPtr: Ptr`
- `inBuf: Ptr`
- `outBuf: Ptr`
- `brHalf: List<int>`
- `twRe: List<float>`
- `twIm: List<float>`
- `uTwRe: List<float>`
- `uTwIm: List<float>`
- `scratchRe: List<float>`
- `scratchIm: List<float>`

### `FftPlan.init`

```up
func FftPlan.init(n: int, measure: bool = false) -> FftPlan
```

Build a reusable 1D FFT plan for real signals of length n.

Parameters:
- `n`: Transform length (> 0).
- `measure`: When true, lets FFTW3 benchmark codelets once (FFTW_MEASURE) for maximum steady-state throughput.

### `FftPlan.forwardInto`

```up
func FftPlan.forwardInto(x: NdArray, outRe: List<float>, outIm: List<float>) -> nil
```

Execute the planned 1D forward FFT of real input x into pre-allocated outRe and outIm lists (length >= n).

Parameters:
- `x`: Contiguous real input NdArray of length n.
- `outRe`: Pre-allocated real output buffer of length >= n.
- `outIm`: Pre-allocated imaginary output buffer of length >= n.

### `FftPlan.forward`

```up
func FftPlan.forward(x: NdArray) -> ComplexVec
```

Execute the planned 1D forward FFT of real input x and return a new ComplexVec of length n.

Parameters:
- `x`: Real input NdArray of length n.

Returns: ComplexVec spectrum of length n.

### `FftPlan.rfftInto`

```up
func FftPlan.rfftInto(x: NdArray, outRe: List<float>, outIm: List<float>) -> nil
```

Execute the planned 1D real FFT into pre-allocated half-spectrum buffers of length n/2 + 1.

Parameters:
- `x`: Real input NdArray of length n.
- `outRe`: Pre-allocated real output buffer of length >= n/2 + 1.
- `outIm`: Pre-allocated imaginary output buffer of length >= n/2 + 1.

### `FftPlan.rfft`

```up
func FftPlan.rfft(x: NdArray) -> ComplexVec
```

Execute the planned 1D one-sided real FFT returning a ComplexVec of length n/2 + 1.

Parameters:
- `x`: Real input NdArray of length n.

Returns: Half-spectrum ComplexVec of length n/2 + 1.

### `FftPlan.destroy`

```up
func FftPlan.destroy() -> nil
```

Release any native FFTW3 plan and aligned buffers held by this FftPlan (safe to call multiple times).

### `Fft2Plan`

```up
class Fft2Plan
```

Reusable 2D real-input FFT plan precomputing row/column tables and optional aligned FFTW3 2D plans. Call destroy() when finished to release native FFTW3 resources if active.

Fields:
- `rows: int`
- `cols: int`
- `halfCols: int`
- `isPow2: bool`
- `useFftw: bool`
- `planPtr: Ptr`
- `inBuf: Ptr`
- `outBuf: Ptr`
- `brC: List<int>`
- `twCRe: List<float>`
- `twCIm: List<float>`
- `uTwRe: List<float>`
- `uTwIm: List<float>`
- `brR: List<int>`
- `twRRe: List<float>`
- `twRIm: List<float>`
- `bRe: List<float>`
- `bIm: List<float>`
- `cRe: List<float>`
- `cIm: List<float>`

### `Fft2Plan.init`

```up
func Fft2Plan.init(rows: int, cols: int, measure: bool = false) -> Fft2Plan
```

Build a reusable 2D FFT plan for real matrices of shape [rows, cols].

Parameters:
- `rows`: Row count (> 0).
- `cols`: Column count (> 0).
- `measure`: When true, lets FFTW3 benchmark codelets once (FFTW_MEASURE).

### `Fft2Plan.forwardInto`

```up
func Fft2Plan.forwardInto(a: NdArray, outRe: List<float>, outIm: List<float>) -> nil
```

Execute the planned 2D forward FFT of real matrix a [rows, cols] into pre-allocated outRe and outIm lists.

Parameters:
- `a`: Real 2D NdArray of shape [rows, cols].
- `outRe`: Pre-allocated row-major real output buffer of length >= rows * cols.
- `outIm`: Pre-allocated row-major imaginary output buffer of length >= rows * cols.

### `Fft2Plan.forward`

```up
func Fft2Plan.forward(a: NdArray) -> ComplexMat
```

Execute the planned 2D forward FFT and return a new ComplexMat of shape [rows, cols].

Parameters:
- `a`: Real 2D NdArray of shape [rows, cols].

Returns: ComplexMat frequency spectrum of shape [rows, cols].

### `Fft2Plan.destroy`

```up
func Fft2Plan.destroy() -> nil
```

Release any native FFTW3 plan and aligned buffers held by this Fft2Plan (safe to call multiple times).

### `NdArray.fft`

```up
func NdArray.fft() -> ComplexVec
```

Fluent 1D FFT receiver calling fft(this).

Returns: ComplexVec spectrum.

### `NdArray.rfft`

```up
func NdArray.rfft() -> ComplexVec
```

Fluent 1D real FFT receiver calling rfft(this).

Returns: Half-spectrum ComplexVec.

### `NdArray.fft2`

```up
func NdArray.fft2() -> ComplexMat
```

Fluent 2D FFT receiver calling fft2(this).

Returns: 2D ComplexMat spectrum.

### `NdArray.convolve`

```up
func NdArray.convolve(kernel: NdArray) -> NdArray
```

Fluent 1D convolution receiver calling ndConvolve1D(this, kernel).

Parameters:
- `kernel`: Convolution kernel NdArray.

Returns: Convolved 1D NdArray.

### `NdArray.correlate`

```up
func NdArray.correlate(kernel: NdArray, mode: str = "full") -> NdArray
```

Fluent 1D correlation receiver calling correlate1d(this, kernel, mode).

Parameters:
- `kernel`: Correlation kernel NdArray.
- `mode`: Mode string ("full", "same", "valid").

Returns: Correlated 1D NdArray.

### `ComplexVec.ifft`

```up
func ComplexVec.ifft() -> ComplexVec
```

Fluent inverse FFT receiver on ComplexVec calling ifft(this).

Returns: Reconstructed ComplexVec.

### `ComplexVec.irfft`

```up
func ComplexVec.irfft(n: int) -> NdArray
```

Fluent inverse real FFT receiver on ComplexVec calling irfft(this, n).

Parameters:
- `n`: Output real signal length.

Returns: Reconstructed real 1D NdArray.

### `ComplexVec.conj`

```up
func ComplexVec.conj() -> ComplexVec
```

Return the complex conjugate of this ComplexVec.

Returns: Conjugated ComplexVec (re, -im).

### `ComplexVec.add`

```up
func ComplexVec.add(other: ComplexVec) -> ComplexVec
```

Add 2 equal-length ComplexVec instances elementwise.

Parameters:
- `other`: Right ComplexVec operand.

Returns: Sum ComplexVec.

### `ComplexVec.mul`

```up
func ComplexVec.mul(other: ComplexVec) -> ComplexVec
```

Multiply 2 equal-length ComplexVec instances elementwise.

Parameters:
- `other`: Right ComplexVec operand.

Returns: Product ComplexVec.

### `NdArray.dct`

```up
func NdArray.dct(ortho: bool = false) -> NdArray
```

Fluent 1D Type-II DCT wrapper calling dct(this, ortho).

Parameters:
- `ortho`: Apply orthonormal scaling when true (default false).

Returns: 1D DCT-II NdArray.

### `NdArray.idct`

```up
func NdArray.idct(ortho: bool = false) -> NdArray
```

Fluent 1D Type-III inverse DCT wrapper calling idct(this, ortho).

Parameters:
- `ortho`: Apply orthonormal scaling when true (default false).

Returns: Reconstructed 1D NdArray.

### `NdArray.dst`

```up
func NdArray.dst(ortho: bool = false) -> NdArray
```

Fluent 1D Type-II DST wrapper calling dst(this, ortho).

Parameters:
- `ortho`: Apply orthonormal scaling when true (default false).

Returns: 1D DST-II NdArray.

### `NdArray.idst`

```up
func NdArray.idst(ortho: bool = false) -> NdArray
```

Fluent 1D Type-III inverse DST wrapper calling idst(this, ortho).

Parameters:
- `ortho`: Apply orthonormal scaling when true (default false).

Returns: Reconstructed 1D NdArray.

### `NdArray.rfftPower`

```up
func NdArray.rfftPower() -> NdArray
```

Fluent real FFT power spectrum calling rfftPower(this).

Returns: 1D NdArray of squared spectral magnitudes.

### `NdArray.rfft2`

```up
func NdArray.rfft2() -> ComplexMat
```

Fluent 2D real FFT calling rfft2(this).

Returns: Half-width 2D ComplexMat spectrum.

### `NdArray.fftn`

```up
func NdArray.fftn() -> ComplexVec
```

Fluent N-dimensional FFT calling fftn(this).

Returns: Flattened ComplexVec N-D spectrum.

### `NdArray.fftShift`

```up
func NdArray.fftShift() -> NdArray
```

Fluent zero-frequency centering shift calling fftShift(this).

Returns: Shifted 1D NdArray.

### `NdArray.ifftShift`

```up
func NdArray.ifftShift() -> NdArray
```

Fluent inverse zero-frequency shift calling ifftshift(this).

Returns: Unshifted 1D NdArray.

### `NdArray.welchPsd`

```up
func NdArray.welchPsd(fs: float = 1.0, nperseg: int = 256) -> WelchResult
```

Fluent Welch power spectral density estimation calling welchPsd(this, fs, nperseg).

Parameters:
- `fs`: Sampling frequency in Hz (default 1.0).
- `nperseg`: Segment length (default 256).

Returns: WelchResult holding frequencies and PSD estimates.

### `NdArray.interp`

```up
func NdArray.interp(xp: NdArray, fp: NdArray) -> NdArray
```

Fluent 1D piecewise-linear interpolation at query points this over sorted knots (xp, fp).

Parameters:
- `xp`: Monotonically increasing knot x-coordinates.
- `fp`: Knot y-values matching xp.

Returns: Interpolated 1D NdArray.

### `NdArray.fftBatchParallel`

```up
func NdArray.fftBatchParallel(workers: int = 4) -> ComplexMat
```

Fluent parallel row-wise 1D FFT across a 2D signal batch calling fftBatchParallel(this, workers).

Parameters:
- `workers`: Number of upflow parallel workers (default 4).

Returns: 2D ComplexMat of row spectra.

### `ComplexVec.ifftn`

```up
func ComplexVec.ifftn(shape: List<int>) -> ComplexVec
```

Fluent inverse N-dimensional FFT calling ifftn(this, shape).

Parameters:
- `shape`: Target N-D array shape.

Returns: Reconstructed ComplexVec.

### `ComplexVec.sub`

```up
func ComplexVec.sub(other: ComplexVec) -> ComplexVec
```

Subtract another equal-length ComplexVec elementwise.

Parameters:
- `other`: Right ComplexVec operand.

Returns: Difference ComplexVec.

### `ComplexVec.scale`

```up
func ComplexVec.scale(s: float) -> ComplexVec
```

Scale both real and imaginary parts of this ComplexVec by scalar s.

Parameters:
- `s`: Real scalar multiplier.

Returns: Scaled ComplexVec.

### `ComplexVec.realNd`

```up
func ComplexVec.realNd() -> NdArray
```

Extract the real component of this ComplexVec as a 1D NdArray.

Returns: 1D NdArray of real components.

### `ComplexVec.imagNd`

```up
func ComplexVec.imagNd() -> NdArray
```

Extract the imaginary component of this ComplexVec as a 1D NdArray.

Returns: 1D NdArray of imaginary components.

### `ComplexVec.power`

```up
func ComplexVec.power() -> NdArray
```

Compute the squared power spectrum re^2 + im^2 of this ComplexVec as a 1D NdArray.

Returns: 1D NdArray of spectral powers.

### `ComplexMat.ifft2`

```up
func ComplexMat.ifft2() -> ComplexMat
```

Fluent 2D inverse FFT calling ifft2(this).

Returns: Reconstructed 2D ComplexMat.

### `ComplexMat.irfft2`

```up
func ComplexMat.irfft2(origCols: int = -1) -> NdArray
```

Fluent 2D inverse real FFT calling irfft2(this, origCols).

Parameters:
- `origCols`: Original column count (default -1 infers 2 * (cols - 1)).

Returns: Reconstructed real 2D NdArray.

### `ComplexMat.realNd`

```up
func ComplexMat.realNd() -> NdArray
```

Extract the real component of this ComplexMat as a 2D NdArray.

Returns: 2D NdArray of real entries.

### `ComplexMat.imagNd`

```up
func ComplexMat.imagNd() -> NdArray
```

Extract the imaginary component of this ComplexMat as a 2D NdArray.

Returns: 2D NdArray of imaginary entries.

<a id="random"></a>
## Random Number Generation

Deterministic Xoshiro256** and multi-stream PCG64 generators with uniform, normal, exponential, Bernoulli, Poisson, Gamma, and Beta samplers.

### `rotl64`

```up
func rotl64(x: int, k: int) -> int
```

Perform a portable 64 bit bitwise left rotation without external runtime dependencies.

Parameters:
- `x`: 64 bit integer value to rotate.
- `k`: Bit rotation count in [1, 63].

Returns: Left-rotated 64 bit integer.

### `splitMix64Next`

```up
func splitMix64Next(state: List<int>) -> int
```

Advance a single-element SplitMix64 state and return the next 64 bit pseudo-random integer.

Parameters:
- `state`: Single-element mutable List<int> holding the SplitMix64 counter.

Returns: Mixed 64 bit integer used for seeding Xoshiro256** lanes.

### `splitMix64Mix`

```up
func splitMix64Mix(z: int) -> int
```

Advance a 64 bit SplitMix64 scalar state value without heap allocation.

Parameters:
- `z`: Current 64 bit state value.

Returns: Mixed 64 bit pseudo-random integer.

### `rngUniformChunkPtr`

```up
func rngUniformChunkPtr(outPtr: Ptr, start: int, stop: int, lo: float, hi: float, chunkSeed: int) -> int
```

Fill a contiguous float64 buffer slice [start, stop) with uniform samples using zero-allocation stack Xoshiro256**.

Parameters:
- `outPtr`: Raw pointer to the destination float64 buffer.
- `start`: Inclusive starting element index.
- `stop`: Exclusive ending element index.
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).
- `chunkSeed`: Deterministic 64 bit seed derived for this worker chunk.

Returns: Number of samples generated.

### `rngNormalChunkPtr`

```up
func rngNormalChunkPtr(outPtr: Ptr, start: int, stop: int, mean: float, std: float, chunkSeed: int) -> int
```

Fill a contiguous float64 buffer slice [start, stop) with normal samples using zero-allocation stack Xoshiro256** + Box-Muller.

Parameters:
- `outPtr`: Raw pointer to the destination float64 buffer.
- `start`: Inclusive starting element index.
- `stop`: Exclusive ending element index.
- `mean`: Normal distribution mean.
- `std`: Normal distribution standard deviation.
- `chunkSeed`: Deterministic 64 bit seed derived for this worker chunk.

Returns: Number of samples generated.

### `rngZigReject`

```up
func rngZigReject(iz: int, hz: int, kn: List<int>, wn: List<float>, fn: List<float>, st: List<int>) -> float
```

Handle the ~1.48% Ziggurat wedge/tail rejection exact fallback for Marsaglia-Tsang normal sampling.

Parameters:
- `iz`: Initial Ziggurat layer index in [0, 255].
- `hz`: Signed 32 bit integer draw.
- `kn`: 256 entry Ziggurat integer threshold table.
- `wn`: 256 entry Ziggurat width scale table.
- `fn`: 256 entry Ziggurat density table.
- `st`: 4 element mutable Xoshiro256** state list [s0, s1, s2, s3].

Returns: Exact standard normal sample N(0, 1).

### `NumRng`

```up
class NumRng
```

Deterministic Xoshiro256** pseudo-random number generator with full NumPy Generator distribution parity.

Fields:
- `s0: int`
- `s1: int`
- `s2: int`
- `s3: int`
- `hasSpare: bool`
- `spare: float`
- `zigReady: bool`
- `zigKn: List<int>`
- `zigWn: List<float>`
- `zigFn: List<float>`

### `NumRng.init`

```up
func NumRng.init(seed: int) -> NumRng
```

Initialize a new NumRng seeded through SplitMix64 expansion.

Parameters:
- `seed`: 64 bit integer seed for reproducible sampling.

### `NumRng.ensureZiggurat`

```up
func NumRng.ensureZiggurat() -> nil
```

Lazily build and cache the 256 entry Marsaglia-Tsang Ziggurat tables on this generator.

### `NumRng.nextInt64`

```up
func NumRng.nextInt64() -> int
```

Generate the next 64 bit signed integer from the Xoshiro256** engine.

Returns: Raw 64 bit integer sample.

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

### `NumRng.integers`

```up
func NumRng.integers(lo: int, hi: int, n: int) -> List<int>
```

Draw n uniform integers in [lo, hi), matching NumPy Generator.integers.

Parameters:
- `lo`: Lower integer bound (inclusive).
- `hi`: Upper integer bound (exclusive).
- `n`: Number of integer samples to draw.

Returns: List of n random integers in [lo, hi).

### `NumRng.normal`

```up
func NumRng.normal(mean: float, std: float) -> float
```

Draw a Gaussian sample using the Box-Muller transform.

Parameters:
- `mean`: Distribution mean.
- `std`: Standard deviation.

Returns: Normal sample N(mean, std^2).

### `NumRng.standardNormal`

```up
func NumRng.standardNormal(shape: List<int>) -> NdArray
```

Fill a new NdArray with standard normal N(0, 1) draws, matching NumPy Generator.standard_normal.

Parameters:
- `shape`: Output array dimensions.

Returns: NdArray populated with N(0, 1) draws.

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

### `NumRng.binomial`

```up
func NumRng.binomial(n: int, p: float) -> int
```

Draw a Binomial(n, p) count of successes across n independent Bernoulli(p) trials.

Parameters:
- `n`: Number of trials (>= 0).
- `p`: Per-trial success probability in [0.0, 1.0].

Returns: Integer success count in [0, n].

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

Draw a Beta(a, b) sample in [0.0, 1.0] from 2 independent Gamma draws.

Parameters:
- `a`: First positive shape parameter.
- `b`: Second positive shape parameter.

Returns: Beta sample in [0.0, 1.0].

### `NumRng.laplace`

```up
func NumRng.laplace(loc: float = 0.0, scale: float = 1.0) -> float
```

Draw a Laplace(loc, scale) double-exponential sample.

Parameters:
- `loc`: Distribution mean / location parameter (default 0.0).
- `scale`: Positive scale parameter (default 1.0).

Returns: Laplace sample.

### `NumRng.lognormal`

```up
func NumRng.lognormal(mean: float = 0.0, sigma: float = 1.0) -> float
```

Draw a LogNormal(mean, sigma) sample equal to exp(N(mean, sigma^2)).

Parameters:
- `mean`: Mean of the underlying normal distribution (default 0.0).
- `sigma`: Standard deviation of the underlying normal distribution (default 1.0).

Returns: Strictly positive log-normal sample.

### `NumRng.dirichlet`

```up
func NumRng.dirichlet(alpha: List<float>) -> NdArray
```

Draw a simplex vector from Dirichlet(alpha) whose entries sum to 1.0.

Parameters:
- `alpha`: Positive concentration parameters of length k.

Returns: 1D NdArray of length k summing to 1.0.

### `NumRng.multivariateNormal`

```up
func NumRng.multivariateNormal(mean: NdArray, cov: NdArray, n: int = 1) -> NdArray
```

Draw n samples from a multivariate normal distribution N(mean, cov) via Cholesky factorization.

Parameters:
- `mean`: 1D mean NdArray of length d.
- `cov`: Symmetric positive-definite 2D covariance NdArray of shape [d, d].
- `n`: Number of samples to draw (default 1).

Returns: 2D NdArray of shape [n, d].

### `NumRng.ndUniform`

```up
func NumRng.ndUniform(shape: List<int>, lo: float, hi: float) -> NdArray
```

Fill a new NdArray with uniform random floats in [lo, hi) using a zero-call hoisted Xoshiro256** loop.

Parameters:
- `shape`: Output array dimensions.
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).

Returns: NdArray populated with uniform draws.

### `NumRng.ndRandn`

```up
func NumRng.ndRandn(shape: List<int>) -> NdArray
```

Fill a new NdArray with standard normal N(0, 1) draws via exact 256 layer Marsaglia-Tsang Ziggurat.

Parameters:
- `shape`: Output array dimensions.

Returns: NdArray populated with standard normal draws.

### `NumRng.uniformParallel`

```up
func NumRng.uniformParallel(shape: List<int>, lo: float = 0.0, hi: float = 1.0, workers: int = 4) -> NdArray
```

Fill a new NdArray with uniform random floats in parallel across upflow workers using deterministic chunk seeds.

Parameters:
- `shape`: Output array dimensions.
- `lo`: Lower bound (inclusive, default 0.0).
- `hi`: Upper bound (exclusive, default 1.0).
- `workers`: Number of parallel upflow workers (default 4).

Returns: NdArray populated deterministically in parallel.

### `NumRng.normalParallel`

```up
func NumRng.normalParallel(shape: List<int>, mean: float = 0.0, std: float = 1.0, workers: int = 4) -> NdArray
```

Fill a new NdArray with normal random floats in parallel across upflow workers using deterministic chunk seeds.

Parameters:
- `shape`: Output array dimensions.
- `mean`: Distribution mean (default 0.0).
- `std`: Distribution standard deviation (default 1.0).
- `workers`: Number of parallel upflow workers (default 4).

Returns: NdArray populated deterministically in parallel.

### `NumRng.choice`

```up
func NumRng.choice(a: NdArray, size: int, replace: bool = true, weights: List<float> = []) -> NdArray
```

Draw random samples from a 1D array with or without replacement and optional probability weights.

Parameters:
- `a`: Source NdArray (flattened).
- `size`: Number of samples to draw.
- `replace`: When true, sample with replacement (default true).
- `weights`: Optional non-negative probability weights matching a.size (empty for uniform).

Returns: 1D NdArray of sampled elements.

### `NumRng.shuffle`

```up
func NumRng.shuffle(a: NdArray) -> NdArray
```

Return a randomly shuffled copy of an NdArray along its flat or leading axis.

Parameters:
- `a`: Input NdArray.

Returns: New NdArray with shuffled elements along axis 0.

### `NumRng.permutation`

```up
func NumRng.permutation(n: int) -> List<int>
```

Generate a random Fisher-Yates permutation of integers 0 through n - 1.

Parameters:
- `n`: Length of the permutation.

Returns: Shuffled List<int> containing each index in [0, n) once.

### `defaultRng`

```up
func defaultRng(seed: int = 0) -> NumRng
```

Construct a new deterministic random Generator seeded with the given 64 bit integer, matching NumPy default_rng.

Parameters:
- `seed`: 64 bit integer seed (default 0).

Returns: Initialized NumRng generator instance.

```up
rng = defaultRng(42)
samples = rng.standardNormal([4])
```

### `Pcg64Rng`

```up
class Pcg64Rng
```

Deterministic PCG-style 64 bit LCG + RXS-M-XS permuted generator supporting independent stream IDs.

Fields:
- `state: int`
- `inc: int`
- `hasSpare: bool`
- `spare: float`

### `Pcg64Rng.init`

```up
func Pcg64Rng.init(seed: int, stream: int = 1) -> Pcg64Rng
```

Initialize a Pcg64Rng with an explicit seed and independent stream selector.

Parameters:
- `seed`: 64 bit integer seed.
- `stream`: Independent stream identifier (produces statistically independent sequences for distinct values).

### `Pcg64Rng.nextInt64`

```up
func Pcg64Rng.nextInt64() -> int
```

Advance the 64 bit LCG state and apply the PCG RXS-M-XS output permutation.

Returns: Permuted 64 bit signed integer sample.

### `Pcg64Rng.nextFloat`

```up
func Pcg64Rng.nextFloat() -> float
```

Draw a uniform float64 in [0.0, 1.0) with 53 bits of significand precision.

Returns: Uniform sample in [0.0, 1.0).

### `Pcg64Rng.uniform`

```up
func Pcg64Rng.uniform(lo: float, hi: float) -> float
```

Draw a uniform float64 in [lo, hi).

Parameters:
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).

Returns: Uniform sample in [lo, hi).

### `Pcg64Rng.normal`

```up
func Pcg64Rng.normal(mean: float, std: float) -> float
```

Draw a Gaussian sample N(mean, std^2) using the Box-Muller transform.

Parameters:
- `mean`: Distribution mean.
- `std`: Standard deviation.

Returns: Normal sample.

### `Pcg64Rng.ndUniform`

```up
func Pcg64Rng.ndUniform(shape: List<int>, lo: float, hi: float) -> NdArray
```

Fill a new NdArray with uniform samples in [lo, hi).

Parameters:
- `shape`: Output array dimensions.
- `lo`: Lower bound (inclusive).
- `hi`: Upper bound (exclusive).

Returns: NdArray of uniform draws.

### `Pcg64Rng.ndRandn`

```up
func Pcg64Rng.ndRandn(shape: List<int>) -> NdArray
```

Fill a new NdArray with standard normal N(0, 1) draws.

Parameters:
- `shape`: Output array dimensions.

Returns: NdArray of standard normal draws.

### `pcgRng`

```up
func pcgRng(seed: int = 0, stream: int = 1) -> Pcg64Rng
```

Construct a deterministic PCG-style generator with independent stream selection.

Parameters:
- `seed`: 64 bit integer seed (default 0).
- `stream`: Independent stream ID for multi-stream parallel reproducibility (default 1).

Returns: Initialized Pcg64Rng instance.

```up
rng = pcgRng(42, 1)
u = rng.ndUniform([4], 0.0, 1.0)
```

<a id="stats"></a>
## Probability Distributions and Statistical Tests

Special functions, Normal/Exponential/Student-t/Chi-squared/F/Multivariate Normal distributions, t-tests, ANOVA, Mann-Whitney U, Kolmogorov-Smirnov, Pearson/Spearman/Kendall correlations, and fluent statistical chaining.

### `lgamma`

```up
func lgamma(x: float) -> float
```

Compute the natural logarithm of the Gamma function ln(Gamma(x)) for x > 0 via the Lanczos approximation.

Parameters:
- `x`: Positive real input.

Returns: Approximate value of ln(Gamma(x)) accurate to ~14 digits.

```up
lg = lgamma(5.0)
```

### `gammainc`

```up
func gammainc(a: float, x: float) -> float
```

Compute the regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a). Uses the power series expansion for x < a + 1 and Lentz's continued fraction for x >= a + 1.

Parameters:
- `a`: Positive shape parameter.
- `x`: Non-negative upper integration limit.

Returns: Probability value in [0.0, 1.0].

```up
p = gammainc(2.0, 2.0)
```

### `betaincCf`

```up
func betaincCf(a: float, b: float, x: float) -> float
```

Evaluate the continued fraction helper for the regularized incomplete beta function I_x(a, b).

Parameters:
- `a`: First positive shape parameter.
- `b`: Second positive shape parameter.
- `x`: Point in (0, 1).

Returns: Continued fraction factor.

### `betainc`

```up
func betainc(a: float, b: float, x: float) -> float
```

Compute the regularized incomplete beta function I_x(a, b) for x in [0, 1].

Parameters:
- `a`: First positive shape parameter.
- `b`: Second positive shape parameter.
- `x`: Evaluation point in [0.0, 1.0].

Returns: Regularized incomplete beta value in [0.0, 1.0].

```up
ib = betainc(2.0, 2.0, 0.5)
```

### `normPdf`

```up
func normPdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float
```

Evaluate the Normal (Gaussian) probability density function N(mu, sigma^2) at x.

Parameters:
- `x`: Evaluation point.
- `mu`: Mean (default 0.0).
- `sigma`: Positive standard deviation (default 1.0).

Returns: Density value >= 0.

```up
d = normPdf(0.0, 0.0, 1.0)
```

### `normCdf`

```up
func normCdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float
```

Evaluate the Normal (Gaussian) cumulative distribution function P(X <= x).

Parameters:
- `x`: Evaluation point.
- `mu`: Mean (default 0.0).
- `sigma`: Positive standard deviation (default 1.0).

Returns: Cumulative probability in [0.0, 1.0].

```up
p = normCdf(1.96, 0.0, 1.0)
```

### `normPpf`

```up
func normPpf(p: float, mu: float = 0.0, sigma: float = 1.0) -> float
```

Evaluate the Normal quantile function (inverse CDF / PPF) via Acklam's rational approximation.

Parameters:
- `p`: Probability strictly in (0.0, 1.0).
- `mu`: Mean (default 0.0).
- `sigma`: Positive standard deviation (default 1.0).

Returns: Quantile x such that normCdf(x, mu, sigma) == p.

```up
z975 = normPpf(0.975, 0.0, 1.0)
```

### `exponPdf`

```up
func exponPdf(x: float, rate: float = 1.0) -> float
```

Evaluate the Exponential probability density function f(x) = rate * exp(-rate * x).

Parameters:
- `x`: Evaluation point.
- `rate`: Positive rate parameter lambda (default 1.0).

Returns: Density value >= 0.

### `exponCdf`

```up
func exponCdf(x: float, rate: float = 1.0) -> float
```

Evaluate the Exponential cumulative distribution function F(x) = 1 - exp(-rate * x).

Parameters:
- `x`: Evaluation point.
- `rate`: Positive rate parameter lambda (default 1.0).

Returns: Cumulative probability in [0.0, 1.0].

### `exponPpf`

```up
func exponPpf(p: float, rate: float = 1.0) -> float
```

Evaluate the Exponential quantile function (inverse CDF / PPF).

Parameters:
- `p`: Probability in [0.0, 1.0).
- `rate`: Positive rate parameter lambda (default 1.0).

Returns: Quantile x >= 0.

### `tPdf`

```up
func tPdf(x: float, df: float) -> float
```

Evaluate the Student's t probability density function with df degrees of freedom.

Parameters:
- `x`: Evaluation point.
- `df`: Positive degrees of freedom.

Returns: Density value >= 0.

### `tCdf`

```up
func tCdf(x: float, df: float) -> float
```

Evaluate the Student's t cumulative distribution function P(T <= x) via the regularized incomplete beta function.

Parameters:
- `x`: Evaluation point.
- `df`: Positive degrees of freedom.

Returns: Cumulative probability in [0.0, 1.0].

```up
p = tCdf(2.228, 10.0)
```

### `chi2Pdf`

```up
func chi2Pdf(x: float, df: float) -> float
```

Evaluate the Chi-squared probability density function with df degrees of freedom.

Parameters:
- `x`: Evaluation point.
- `df`: Positive degrees of freedom.

Returns: Density value >= 0.

### `chi2Cdf`

```up
func chi2Cdf(x: float, df: float) -> float
```

Evaluate the Chi-squared cumulative distribution function P(X <= x) = gammainc(df / 2, x / 2).

Parameters:
- `x`: Evaluation point.
- `df`: Positive degrees of freedom.

Returns: Cumulative probability in [0.0, 1.0].

```up
p = chi2Cdf(3.8415, 1.0)
```

### `StatTestResult`

```up
class StatTestResult
```

Hypothesis test summary holding the test statistic, two-sided p-value, and degrees of freedom.

Fields:
- `statistic: float`
- `pvalue: float`
- `df: float`

### `StatTestResult.init`

```up
func StatTestResult.init(statistic: float, pvalue: float, df: float) -> StatTestResult
```

Construct a StatTestResult.

Parameters:
- `statistic`: Computed test statistic (t, chi2, or rho).
- `pvalue`: Associated p-value in [0.0, 1.0].
- `df`: Degrees of freedom used to compute pvalue.

### `ttest1Samp`

```up
func ttest1Samp(a: NdArray, popmean: float = 0.0) -> StatTestResult
```

Run a 1 sample two-sided Student's t-test for the null hypothesis that mean(a) == popmean.

Parameters:
- `a`: 1D sample NdArray with at least 2 observations.
- `popmean`: Hypothesized population mean (default 0.0).

Returns: StatTestResult with t-statistic, two-sided p-value, and df = n - 1.

```up
res = ttest1Samp(ndVec([2.1, 2.3, 1.9, 2.5, 2.2]), 2.0)
```

### `ttestInd`

```up
func ttestInd(a: NdArray, b: NdArray, equalVar: bool = false) -> StatTestResult
```

Run a 2 sample independent t-test (Welch's t-test by default, or pooled Student's t-test when equalVar is true).

Parameters:
- `a`: First sample NdArray (length >= 2).
- `b`: Second sample NdArray (length >= 2).
- `equalVar`: When true, assume equal population variances; default false (Welch).

Returns: StatTestResult with t-statistic, two-sided p-value, and degrees of freedom.

```up
res = ttestInd(ndVec([10.1, 9.8, 10.4, 10.0]), ndVec([8.2, 8.5, 7.9, 8.1]))
```

### `chi2GoodnessOfFit`

```up
func chi2GoodnessOfFit(observed: NdArray, expected: NdArray) -> StatTestResult
```

Run Pearson's Chi-squared goodness-of-fit test comparing observed category counts to expected counts.

Parameters:
- `observed`: 1D NdArray of observed counts (length >= 2).
- `expected`: 1D NdArray of strictly positive expected counts matching observed.size.

Returns: StatTestResult with chi2 statistic, right-tail p-value, and df = k - 1.

```up
res = chi2GoodnessOfFit(ndVec([18.0, 22.0, 20.0, 20.0]), ndVec([20.0, 20.0, 20.0, 20.0]))
```

### `ndRankData`

```up
func ndRankData(a: NdArray) -> NdArray
```

Assign 1 based average fractional ranks to a 1D array for rank-based statistics.

Parameters:
- `a`: 1D NdArray.

Returns: 1D NdArray of average ranks matching a.size.

### `spearmanr`

```up
func spearmanr(x: NdArray, y: NdArray) -> StatTestResult
```

Compute the Spearman rank-order correlation coefficient rho and two-sided t-approximation p-value.

Parameters:
- `x`: First 1D NdArray (length >= 3).
- `y`: Second 1D NdArray matching x.size.

Returns: StatTestResult with rho in statistic, two-sided p-value, and df = n - 2.

```up
res = spearmanr(ndVec([1.0, 2.0, 3.0, 4.0, 5.0]), ndVec([1.0, 4.0, 9.0, 16.0, 25.0]))
```

### `ndSkew`

```up
func ndSkew(a: NdArray) -> float
```

Compute the sample skewness (third standardized central moment) of an NdArray.

Parameters:
- `a`: Input NdArray with at least 2 elements.

Returns: Skewness scalar (0.0 for symmetric distributions).

### `ndKurtosis`

```up
func ndKurtosis(a: NdArray) -> float
```

Compute the excess Fisher kurtosis (fourth standardized central moment minus 3.0) of an NdArray.

Parameters:
- `a`: Input NdArray with at least 2 elements.

Returns: Excess kurtosis scalar (0.0 for a Gaussian distribution).

### `ndZscore`

```up
func ndZscore(a: NdArray, ddof: int = 0) -> NdArray
```

Standardize an NdArray elementwise to zero mean and unit standard deviation: (x - mean) / std.

Parameters:
- `a`: Input NdArray.
- `ddof`: Delta degrees of freedom for standard deviation (default 0).

Returns: Standardized NdArray matching a.shape.

### `CiResult`

```up
class CiResult
```

Confidence interval result returned by meanConfidenceInterval.

Fields:
- `estimate: float`
- `low: float`
- `high: float`

### `CiResult.init`

```up
func CiResult.init(estimate: float, low: float, high: float) -> CiResult
```

Initialize a CiResult container.

Parameters:
- `estimate`: Point estimate.
- `low`: Lower confidence bound.
- `high`: Upper confidence bound.

### `CorrCiResult`

```up
class CorrCiResult
```

Correlation coefficient with hypothesis test p-value and Fisher-z confidence interval.

Fields:
- `r: float`
- `pValue: float`
- `ciLow: float`
- `ciHigh: float`

### `CorrCiResult.init`

```up
func CorrCiResult.init(r: float, pValue: float, ciLow: float, ciHigh: float) -> CorrCiResult
```

Initialize a CorrCiResult container.

Parameters:
- `r`: Correlation coefficient in [-1, 1].
- `pValue`: Two-sided p-value against H0: correlation == 0.
- `ciLow`: Lower bound of the (1 - alpha) confidence interval.
- `ciHigh`: Upper bound of the (1 - alpha) confidence interval.

### `fCdf`

```up
func fCdf(x: float, df1: float, df2: float) -> float
```

Evaluate the Snedecor F-distribution CDF P(F <= x) with numerator df1 and denominator df2. Matches scipy.stats.f.cdf(x, df1, df2) via regularized incomplete beta function.

Parameters:
- `x`: Evaluation point (returns 0.0 for x <= 0).
- `df1`: Numerator degrees of freedom (> 0).
- `df2`: Denominator degrees of freedom (> 0).

Returns: Cumulative probability in [0, 1].

### `tPpf`

```up
func tPpf(p: float, df: float) -> float
```

Evaluate the Student-t quantile (PPF) by inverting tCdf via bracketed bisection to 1e-12 accuracy.

Parameters:
- `p`: Target cumulative probability in (0, 1).
- `df`: Degrees of freedom (> 0).

Returns: Quantile t such that tCdf(t, df) == p.

### `multivariateNormalLogpdf`

```up
func multivariateNormalLogpdf(x: NdArray, mean: NdArray, cov: NdArray) -> float
```

Evaluate the log-probability density of a d-dimensional Multivariate Normal distribution N(mean, cov). Uses Cholesky factorization cov = L * L^T matching scipy.stats.multivariate_normal.logpdf to < 1e-12.

Parameters:
- `x`: Observation vector NdArray of length d.
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive definite covariance matrix [d, d].

Returns: Scalar log density log p(x).

### `multivariateNormalPdf`

```up
func multivariateNormalPdf(x: NdArray, mean: NdArray, cov: NdArray) -> float
```

Evaluate the probability density of a Multivariate Normal distribution N(mean, cov).

Parameters:
- `x`: Observation vector NdArray of length d.
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive definite covariance matrix [d, d].

Returns: Scalar probability density p(x).

### `multivariateNormalSample`

```up
func multivariateNormalSample(rng: NumRng, mean: NdArray, cov: NdArray, nSamples: int) -> NdArray
```

Draw nSamples i.i.d. vectors from Multivariate Normal N(mean, cov) via Cholesky factor L.

Parameters:
- `rng`: Mutable NumRng random generator.
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive definite covariance matrix [d, d].
- `nSamples`: Number of multivariate samples to draw.

Returns: 2D NdArray of shape [nSamples, d].

### `fOneWay`

```up
func fOneWay(groups: List<NdArray>) -> StatTestResult
```

Perform a one-way Analysis of Variance (ANOVA) F-test across k >= 2 independent sample groups. Matches scipy.stats.f_oneway(g1, g2, ...) returning the F-statistic and exact upper-tail p-value.

Parameters:
- `groups`: List of >= 2 non-empty 1D sample NdArrays.

Returns: StatTestResult with F-statistic (.statistic) and p-value (.pValue).

### `mannwhitneyu`

```up
func mannwhitneyu(x: NdArray, y: NdArray) -> StatTestResult
```

Perform the two-sample Mann-Whitney U rank-sum test with tie correction and continuity-corrected normal p-value. Matches scipy.stats.mannwhitneyu(x, y, method="asymptotic", use_continuity=True).

Parameters:
- `x`: First sample NdArray.
- `y`: Second sample NdArray.

Returns: StatTestResult with U1 statistic (.statistic) and two-sided p-value (.pValue).

### `ksSurvival`

```up
func ksSurvival(z: float) -> float
```

Evaluate the asymptotic Kolmogorov-Smirnov survival function P(K >= z) = 2 * sum_{k>=1} (-1)^{k-1} exp(-2 k^2 z^2).

Parameters:
- `z`: Non-negative scaled KS statistic sqrt(n) * D.

Returns: Upper-tail probability in [0, 1].

### `ks1Samp`

```up
func ks1Samp(x: NdArray, cdfFn: (float) -> float) -> StatTestResult
```

Perform a one-sample Kolmogorov-Smirnov goodness-of-fit test against a reference continuous CDF.

Parameters:
- `x`: Sample NdArray.
- `cdfFn`: Reference cumulative distribution function F(t).

Returns: StatTestResult with supremum distance D (.statistic) and asymptotic p-value (.pValue).

### `ks2Samp`

```up
func ks2Samp(x: NdArray, y: NdArray) -> StatTestResult
```

Perform a two-sample Kolmogorov-Smirnov test comparing two empirical distributions.

Parameters:
- `x`: First sample NdArray.
- `y`: Second sample NdArray.

Returns: StatTestResult with two-sample distance D (.statistic) and asymptotic p-value (.pvalue).

### `pearsonr`

```up
func pearsonr(x: NdArray, y: NdArray, alpha: float = 0.05) -> CorrCiResult
```

Compute Pearson product-moment correlation coefficient, exact Student-t p-value, and Fisher-z confidence interval. Matches scipy.stats.pearsonr(x, y) to < 1e-12.

Parameters:
- `x`: First 1D sample NdArray.
- `y`: Second 1D sample NdArray of matching length (>= 3).
- `alpha`: Significance level for the (1 - alpha) confidence interval (default 0.05).

Returns: CorrCiResult with r, two-sided pValue, ciLow, and ciHigh.

### `spearmanrCi`

```up
func spearmanrCi(x: NdArray, y: NdArray, alpha: float = 0.05) -> CorrCiResult
```

Compute Spearman rank correlation coefficient with exact Student-t p-value and Fisher-z confidence interval.

Parameters:
- `x`: First 1D sample NdArray.
- `y`: Second 1D sample NdArray of matching length (>= 3).
- `alpha`: Significance level for the (1 - alpha) confidence interval (default 0.05).

Returns: CorrCiResult with Spearman rho, pValue, ciLow, and ciHigh.

### `kendalltau`

```up
func kendalltau(x: NdArray, y: NdArray) -> StatTestResult
```

Compute Kendall tau-b rank correlation coefficient and asymptotic two-sided p-value with full tie adjustment. Matches scipy.stats.kendalltau(x, y, variant="b", method="asymptotic").

Parameters:
- `x`: First sample NdArray.
- `y`: Second sample NdArray of matching length (>= 2).

Returns: StatTestResult with Kendall tau-b (.statistic) and two-sided p-value (.pValue).

### `meanConfidenceInterval`

```up
func meanConfidenceInterval(x: NdArray, alpha: float = 0.05) -> CiResult
```

Compute the exact two-sided Student-t (1 - alpha) confidence interval for a sample mean.

Parameters:
- `x`: Sample NdArray of length >= 2.
- `alpha`: Significance level (default 0.05 for a 95% confidence interval).

Returns: CiResult containing sample mean estimate, lower bound, and upper bound.

### `NumRng.multivariateNormal`

```up
func NumRng.multivariateNormal(mean: NdArray, cov: NdArray, nSamples: int) -> NdArray
```

Draw nSamples i.i.d. samples from a multivariate normal distribution N(mean, cov) using this RNG.

Parameters:
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive-definite d x d covariance NdArray.
- `nSamples`: Number of multivariate samples to draw.

Returns: 2D NdArray of shape [nSamples, d].

### `NdArray.rankData`

```up
func NdArray.rankData() -> NdArray
```

Assign average fractional ranks (1..n) to elements of this NdArray.

Returns: 1D NdArray of ranks.

### `NdArray.skew`

```up
func NdArray.skew() -> float
```

Compute the adjusted Fisher-Pearson skewness of this sample.

Returns: Scalar skewness.

### `NdArray.kurtosis`

```up
func NdArray.kurtosis() -> float
```

Compute the excess kurtosis (Fisher definition, 0 for normal) of this sample.

Returns: Scalar excess kurtosis.

### `NdArray.zscore`

```up
func NdArray.zscore(ddof: int = 0) -> NdArray
```

Standardize elements to zero mean and unit variance: (x - mean) / std.

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Z-score standardized NdArray.

### `NdArray.ttest1Samp`

```up
func NdArray.ttest1Samp(popmean: float = 0.0) -> StatTestResult
```

Run a one-sample Student t-test comparing this sample's mean against popmean.

Parameters:
- `popmean`: Null hypothesis population mean (default 0.0).

Returns: StatTestResult holding t-statistic and two-sided p-value.

### `NdArray.ttestInd`

```up
func NdArray.ttestInd(other: NdArray, equalVar: bool = false) -> StatTestResult
```

Run an independent two-sample t-test (Welch by default, or pooled Student when equalVar is true).

Parameters:
- `other`: Second sample NdArray.
- `equalVar`: Assume equal variances when true (default false for Welch's t-test).

Returns: StatTestResult holding t-statistic and two-sided p-value.

### `NdArray.chi2GoodnessOfFit`

```up
func NdArray.chi2GoodnessOfFit(expected: NdArray) -> StatTestResult
```

Run Pearson's chi-squared goodness-of-fit test comparing observed counts (this) to expected counts.

Parameters:
- `expected`: Expected counts NdArray.

Returns: StatTestResult holding chi2 statistic and p-value.

### `NdArray.pearsonr`

```up
func NdArray.pearsonr(other: NdArray, alpha: float = 0.05) -> CorrCiResult
```

Compute Pearson correlation coefficient with two-sided p-value and Fisher-z confidence interval.

Parameters:
- `other`: Paired observation NdArray.
- `alpha`: Significance level (default 0.05 for 95% CI).

Returns: CorrCiResult holding r, p-value, and [ciLow, ciHigh].

### `NdArray.spearmanr`

```up
func NdArray.spearmanr(other: NdArray) -> StatTestResult
```

Compute Spearman rank correlation coefficient and two-sided p-value against other.

Parameters:
- `other`: Paired observation NdArray.

Returns: StatTestResult holding rho and p-value.

### `NdArray.spearmanrCi`

```up
func NdArray.spearmanrCi(other: NdArray, alpha: float = 0.05) -> CorrCiResult
```

Compute Spearman rank correlation with Fisher-z confidence interval against other.

Parameters:
- `other`: Paired observation NdArray.
- `alpha`: Significance level (default 0.05 for 95% CI).

Returns: CorrCiResult holding rho, p-value, and confidence bounds.

### `NdArray.kendalltau`

```up
func NdArray.kendalltau(other: NdArray) -> StatTestResult
```

Compute Kendall's tau-b rank correlation and two-sided p-value against other.

Parameters:
- `other`: Paired observation NdArray.

Returns: StatTestResult holding tau-b and p-value.

### `NdArray.mannwhitneyu`

```up
func NdArray.mannwhitneyu(other: NdArray) -> StatTestResult
```

Run the non-parametric Mann-Whitney U rank-sum test against other.

Parameters:
- `other`: Second sample NdArray.

Returns: StatTestResult holding U statistic and two-sided p-value.

### `NdArray.ks1Samp`

```up
func NdArray.ks1Samp(cdfFn: (float) -> float) -> StatTestResult
```

Run the one-sample Kolmogorov-Smirnov test comparing this sample against a continuous CDF.

Parameters:
- `cdfFn`: Reference cumulative distribution function (float) -> float.

Returns: StatTestResult holding KS D-statistic and p-value.

### `NdArray.ks2Samp`

```up
func NdArray.ks2Samp(other: NdArray) -> StatTestResult
```

Run the two-sample Kolmogorov-Smirnov test comparing empirical CDFs of this sample and other.

Parameters:
- `other`: Second sample NdArray.

Returns: StatTestResult holding KS D-statistic and p-value.

### `NdArray.meanCi`

```up
func NdArray.meanCi(alpha: float = 0.05) -> CiResult
```

Compute the exact Student-t confidence interval for the mean of this sample.

Parameters:
- `alpha`: Significance level (default 0.05 for 95% CI).

Returns: CiResult holding estimate, low, high, and alpha.

### `NdArray.mvNormLogpdf`

```up
func NdArray.mvNormLogpdf(mean: NdArray, cov: NdArray) -> float
```

Evaluate the multivariate normal log-density at point this for the given mean and covariance.

Parameters:
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive-definite d x d covariance NdArray.

Returns: Log probability density scalar.

### `NdArray.mvNormPdf`

```up
func NdArray.mvNormPdf(mean: NdArray, cov: NdArray) -> float
```

Evaluate the multivariate normal probability density at point this for the given mean and covariance.

Parameters:
- `mean`: Mean vector NdArray of length d.
- `cov`: Symmetric positive-definite d x d covariance NdArray.

Returns: Probability density scalar.

### `[NdArray].fOneWay`

```up
func [NdArray].fOneWay() -> StatTestResult
```

Run one-way ANOVA F-test across this list of sample groups.

Returns: StatTestResult holding F-statistic and p-value.

<a id="calculus"></a>
## Calculus, Optimization, and ODE Solvers

Fluent Polynomial, ScalarProblem, Optimizer, LeastSquaresProblem, and OdeProblem builders alongside gradients, Jacobian, splines, L-BFGS, Levenberg-Marquardt, RK45, and stiff Implicit Euler/BDF ODE solvers.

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
func simpson(f: (float) -> float, a: float, b: float, n: int) -> float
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
func quadAdaptiveRec(f: (float) -> float, a: float, b: float, fa: float, fm: float, fb: float, whole: float, tol: float, depth: int) -> float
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
func quadAdaptive(f: (float) -> float, a: float, b: float, tol: float) -> float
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
func odeRk4(f: (float, float) -> float, y0: float, t0: float, t1: float, steps: int) -> NdArray
```

Solve a scalar first-order ODE dy/dt = f(t, y) via classical 4th order Runge-Kutta (RK4).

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
func rootBisect(f: (float) -> float, a: float, b: float, tol: float, maxIter: int) -> float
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
func rootNewton(f: (float) -> float, df: (float) -> float, x0: float, tol: float, maxIter: int) -> float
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
func minimizeGradDescent(f: (List<float>) -> float, x0: List<float>, lr: float, maxIter: int) -> List<float>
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
func rootBrentq(f: (float) -> float, a: float, b: float, tol: float, maxIter: int) -> float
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
func minimizeNelderMead(f: (List<float>) -> float, x0: List<float>, tol: float, maxIter: int) -> List<float>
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

### `trapezoid`

```up
func trapezoid(y: NdArray, x: NdArray) -> float
```

NumPy 2.0 alias for trapezoidal numerical integration trapz(y, x).

Parameters:
- `y`: Sampled integrand values NdArray.
- `x`: Sampled grid coordinate NdArray matching y.size.

Returns: Approximate definite integral.

### `polyroots`

```up
func polyroots(coeffs: NdArray) -> NdArray
```

Compute the real roots of a polynomial in descending powers via companion matrix QR iteration, matching NumPy roots.

Parameters:
- `coeffs`: Polynomial coefficients [c_n, ..., c_1, c_0] with c_n != 0.

Returns: 1D NdArray of real roots.

### `OptResult`

```up
class OptResult
```

Optimization summary returned by BFGS and nonlinear Conjugate Gradient solvers.

Fields:
- `x: List<float>`
- `fun: float`
- `nit: int`
- `converged: bool`

### `OptResult.init`

```up
func OptResult.init(x: List<float>, fun: float, nit: int, converged: bool) -> OptResult
```

Construct an OptResult holding the optimal parameters, objective value, and convergence status.

Parameters:
- `x`: Optimal parameter vector.
- `fun`: Objective function value at x.
- `nit`: Number of iterations executed.
- `converged`: True if the gradient norm fell below tolerance.

### `ndGradVec`

```up
func ndGradVec(f: (List<float>) -> float, x: List<float>, eps: float = 1e-6) -> List<float>
```

Compute the central finite-difference gradient of a scalar multivariate objective f(x).

Parameters:
- `f`: Objective callback taking a List<float> parameter vector.
- `x`: Evaluation point.
- `eps`: Finite-difference step size (default 1e-6).

Returns: Gradient vector of length len(x).

### `ndJacobian`

```up
func ndJacobian(f: (List<float>) -> List<float>, x: List<float>, eps: float = 1e-6) -> NdArray
```

Compute the m x n central finite-difference Jacobian matrix J[i, j] = df_i / dx_j.

Parameters:
- `f`: Vector-valued function mapping List<float> of length n to List<float> of length m.
- `x`: Evaluation point of length n.
- `eps`: Finite-difference step size (default 1e-6).

Returns: 2D NdArray of shape [m, n].

```up
j = ndJacobian((p: List<float>) -> List<float> => [p[0] * p[1], p[0] + p[1]], [2.0, 3.0])
```

### `minimizeBrent`

```up
func minimizeBrent(f: (float) -> float, a: float, b: float, tol: float = 1e-8, maxIter: int = 200) -> float
```

Minimize a univariate scalar function f(x) on [a, b] via Brent's parabolic and golden-section method. Matches scipy.optimize.minimize_scalar(method="bounded") without requiring derivatives.

Parameters:
- `f`: Scalar objective function.
- `a`: Left interval bound.
- `b`: Right interval bound (b > a).
- `tol`: Convergence tolerance on minimizer location (default 1e-8).
- `maxIter`: Maximum iterations (default 200).

Returns: Approximate minimizer x in [a, b].

```up
xm = minimizeBrent((x: float) -> float => (x - 2.5) * (x - 2.5) + 1.0, 0.0, 5.0)
```

### `minimizeBfgs`

```up
func minimizeBfgs(f: (List<float>) -> float, x0: List<float>, tol: float = 1e-6, maxIter: int = 200) -> OptResult
```

Minimize a smooth multivariate objective f(x) via quasi-Newton BFGS with Armijo backtracking line search. Maintains an O(n^2) symmetric positive-definite inverse Hessian approximation H_k without computing explicit second derivatives, achieving superlinear convergence near local minima.

Parameters:
- `f`: Objective callback taking a List<float> parameter vector.
- `x0`: Initial parameter vector.
- `tol`: Gradient L2 norm convergence threshold (default 1e-6).
- `maxIter`: Maximum BFGS iterations (default 200).

Returns: OptResult with optimal parameters x, final value fun, iteration count nit, and converged flag.

```up
res = minimizeBfgs((p: List<float>) -> float => (p[0] - 1.0)*(p[0] - 1.0) + (p[1] + 2.0)*(p[1] + 2.0), [0.0, 0.0])
```

### `minimizeCg`

```up
func minimizeCg(f: (List<float>) -> float, x0: List<float>, tol: float = 1e-6, maxIter: int = 300) -> OptResult
```

Minimize a smooth multivariate objective f(x) via Polak-Ribiere+ Nonlinear Conjugate Gradient. Uses O(n) working memory and automatic steepest-descent restarts whenever conjugacy is lost.

Parameters:
- `f`: Objective callback taking a List<float> parameter vector.
- `x0`: Initial parameter vector.
- `tol`: Gradient L2 norm convergence threshold (default 1e-6).
- `maxIter`: Maximum CG iterations (default 300).

Returns: OptResult with optimal parameters x, final value fun, iteration count nit, and converged flag.

```up
res = minimizeCg((p: List<float>) -> float => (p[0] - 3.0)*(p[0] - 3.0) + 4.0*(p[1] + 1.0)*(p[1] + 1.0), [0.0, 0.0])
```

### `odeRk4System`

```up
func odeRk4System(f: (float, List<float>) -> List<float>, y0: List<float>, t0: float, t1: float, steps: int) -> NdArray
```

Solve a coupled d-dimensional ODE system dy/dt = f(t, y) via classical 4th order Runge-Kutta (RK4).

Parameters:
- `f`: Vector derivative callback f(t, y) returning a List<float> of length d.
- `y0`: Initial state vector of length d at t0.
- `t0`: Start time.
- `t1`: End time.
- `steps`: Number of uniform integration steps.

Returns: 2D NdArray of shape [steps + 1, d] where row i holds y(t_i).

```up
traj = odeRk4System((t: float, y: List<float>) -> List<float> => [y[1], -y[0]], [1.0, 0.0], 0.0, 1.0, 50)
```

### `OdeResult`

```up
class OdeResult
```

Adaptive ODE integration result returned by Dormand-Prince RK4(5).

Fields:
- `t: NdArray`
- `y: NdArray`
- `steps: int`
- `nfev: int`

### `OdeResult.init`

```up
func OdeResult.init(t: NdArray, y: NdArray, steps: int, nfev: int) -> OdeResult
```

Construct an OdeResult holding accepted time points, state matrix, and step statistics.

Parameters:
- `t`: 1D NdArray of accepted time coordinates of length steps + 1.
- `y`: 2D NdArray of state vectors of shape [steps + 1, d].
- `steps`: Number of accepted integration steps.
- `nfev`: Total derivative evaluations performed.

### `odeRk45`

```up
func odeRk45(f: (float, List<float>) -> List<float>, y0: List<float>, t0: float, t1: float, rtol: float = 1e-6, atol: float = 1e-9, maxSteps: int = 2000) -> OdeResult
```

Solve a coupled ODE system dy/dt = f(t, y) using adaptive Dormand-Prince RK4(5) step-size control. Computes embedded 5th and 4th order Runge-Kutta estimates sharing 7 stages (FSAL) and adjusts step size h automatically to satisfy |err_i| <= atol + rtol * max(|y_i|, |y_next_i|).

Parameters:
- `f`: Vector derivative callback f(t, y).
- `y0`: Initial state vector of length d at t0.
- `t0`: Start time.
- `t1`: End time (t1 > t0).
- `rtol`: Relative error tolerance (default 1e-6).
- `atol`: Absolute error tolerance (default 1e-9).
- `maxSteps`: Maximum accepted steps (default 2000).

Returns: OdeResult containing accepted time grid t, state history y, step count, and nfev.

```up
sol = odeRk45((t: float, y: List<float>) -> List<float> => [-0.5 * y[0]], [1.0], 0.0, 2.0)
```

### `LmResult`

```up
class LmResult
```

Result container for Levenberg-Marquardt nonlinear least squares optimization.

Fields:
- `x: List<float>`
- `residuals: List<float>`
- `cost: float`
- `nit: int`
- `converged: bool`

### `LmResult.init`

```up
func LmResult.init(x: List<float>, residuals: List<float>, cost: float, nit: int, converged: bool) -> LmResult
```

Construct an LmResult holding fitted parameters, residual vector, half-sum-of-squares cost, and convergence flag.

Parameters:
- `x`: Optimal parameter vector.
- `residuals`: Final residual vector r(x).
- `cost`: Final objective 0.5 * sum(r_i^2).
- `nit`: Number of iterations executed.
- `converged`: True when step or gradient norm fell below tolerance.

### `minimizeLbfgs`

```up
func minimizeLbfgs(f: (List<float>) -> float, x0: List<float>, tol: float = 1e-7, maxIter: int = 500, mHistory: int = 10) -> OptResult
```

Minimize a smooth scalar multivariate objective f(x) via Limited-Memory BFGS (L-BFGS) two-loop recursion. Uses O(m * n) memory instead of dense O(n^2) inverse Hessian matrices, matching scipy.optimize.minimize(method="L-BFGS-B").

Parameters:
- `f`: Scalar objective callback f(x).
- `x0`: Initial parameter vector.
- `tol`: Gradient L2 norm stopping tolerance (default 1e-7).
- `maxIter`: Maximum iterations (default 500).
- `mHistory`: Number of recent (s, y) curvature pairs retained (default 10).

Returns: OptResult with optimal x, objective value, iteration count, and convergence flag.

### `leastSquaresLm`

```up
func leastSquaresLm(resFn: (List<float>) -> List<float>, x0: List<float>, tol: float = 1e-10, maxIter: int = 200) -> LmResult
```

Solve a nonlinear least squares problem min 0.5 * ||r(x)||_2^2 via Levenberg-Marquardt damping. Uses central finite-difference Jacobians, Marquardt diagonal damping, and Nielsen gain-ratio updates.

Parameters:
- `resFn`: Residual vector callback r(x) returning List<float> of length m.
- `x0`: Initial parameter vector of length n.
- `tol`: Gradient/step stopping tolerance (default 1e-10).
- `maxIter`: Maximum Levenberg-Marquardt iterations (default 200).

Returns: LmResult containing optimal parameters, residuals, cost, iteration count, and convergence status.

### `odeNewtonStage`

```up
func odeNewtonStage(f: (float, List<float>) -> List<float>, tNext: float, rhs: List<float>, coeff: float, yGuess: List<float>, tol: float) -> List<float>
```

Solve a nonlinear implicit ODE stage G(y) = y - rhs - coeff * f(tNext, y) = 0 via Newton-Raphson.

Parameters:
- `f`: Vector derivative callback f(t, y).
- `tNext`: Target time point.
- `rhs`: Known explicit right-hand side vector.
- `coeff`: Implicit step coefficient (h for Backward Euler, 2h/3 for BDF-2).
- `yGuess`: Initial Newton guess.
- `tol`: Newton convergence tolerance.

Returns: Converged stage state vector y.

### `odeImplicitEuler`

```up
func odeImplicitEuler(f: (float, List<float>) -> List<float>, y0: List<float>, t0: float, t1: float, steps: int = 200, newtonTol: float = 1e-11) -> OdeResult
```

Solve a stiff ODE system dy/dt = f(t, y) via A-stable Implicit (Backward) Euler with Newton-Raphson. Solves y_{n+1} = y_n + h * f(t_{n+1}, y_{n+1}) at every step, remaining unconditionally stable on stiff systems.

Parameters:
- `f`: Vector derivative callback f(t, y).
- `y0`: Initial state vector at t0.
- `t0`: Start time.
- `t1`: End time (t1 > t0).
- `steps`: Number of uniform implicit steps (default 200).
- `newtonTol`: Newton solver tolerance (default 1e-11).

Returns: OdeResult containing time grid t, state history y [steps+1, d], step count, and nfev.

### `odeBdf`

```up
func odeBdf(f: (float, List<float>) -> List<float>, y0: List<float>, t0: float, t1: float, rtol: float = 1e-5, atol: float = 1e-8, maxSteps: int = 5000) -> OdeResult
```

Solve a stiff ODE system dy/dt = f(t, y) via adaptive variable-step A-stable BDF-2 (Backward Differentiation Formula). Uses BDF-1 (Implicit Euler) for the startup step and variable-step 2nd-order BDF-2 with Newton-Raphson Jacobian solves and local truncation error control, matching scipy.integrate.solve_ivp(method="BDF").

Parameters:
- `f`: Vector derivative callback f(t, y).
- `y0`: Initial state vector at t0.
- `t0`: Start time.
- `t1`: End time (t1 > t0).
- `rtol`: Relative error tolerance (default 1e-5).
- `atol`: Absolute error tolerance (default 1e-8).
- `maxSteps`: Maximum accepted steps (default 5000).

Returns: OdeResult containing accepted times t, state matrix y, step count, and estimated nfev.

### `Polynomial`

```up
class Polynomial
```

Chainable polynomial wrapper storing descending-degree coefficients [c_n, ..., c_0].

Fields:
- `coeffs: List<float>`

### `Polynomial.init`

```up
func Polynomial.init(coeffs: List<float>) -> Polynomial
```

Initialize a Polynomial from descending-degree coefficients.

Parameters:
- `coeffs`: Coefficient list [c_n, ..., c_0].

### `Polynomial.degree`

```up
func Polynomial.degree() -> int
```

Return the algebraic degree of this polynomial.

Returns: Degree integer (0 for constant or empty).

### `Polynomial.eval`

```up
func Polynomial.eval(x: float) -> float
```

Evaluate this polynomial at scalar x via Horner's method.

Parameters:
- `x`: Query point.

Returns: Scalar value p(x).

### `Polynomial.evalArray`

```up
func Polynomial.evalArray(xs: NdArray) -> NdArray
```

Evaluate this polynomial elementwise across every entry of xs.

Parameters:
- `xs`: Query NdArray.

Returns: NdArray of matching shape holding p(xs).

### `Polynomial.deriv`

```up
func Polynomial.deriv() -> Polynomial
```

Differentiate this polynomial analytically to produce p'(x).

Returns: Derivative Polynomial.

### `Polynomial.integ`

```up
func Polynomial.integ(c0: float = 0.0) -> Polynomial
```

Integrate this polynomial analytically with constant of integration c0.

Parameters:
- `c0`: Integration constant (default 0.0).

Returns: Antiderivative Polynomial.

### `Polynomial.roots`

```up
func Polynomial.roots() -> NdArray
```

Find the real roots of this polynomial via its companion matrix.

Returns: 1D NdArray of roots.

### `Polynomial.toNdArray`

```up
func Polynomial.toNdArray() -> NdArray
```

Convert polynomial coefficients into a 1D NdArray.

Returns: 1D NdArray of coefficients.

### `poly`

```up
func poly(coeffs: List<float>) -> Polynomial
```

Construct a fluent chainable Polynomial from descending-degree coefficients.

Parameters:
- `coeffs`: Coefficient list [c_n, ..., c_0].

Returns: Polynomial instance.

```up
val = poly([1.0, 0.0, -4.0]).deriv().eval(3.0)
```

### `CubicSpline.evalArray`

```up
func CubicSpline.evalArray(xs: NdArray) -> NdArray
```

Evaluate a fitted CubicSpline across every element of query array xs.

Parameters:
- `xs`: Query coordinate NdArray.

Returns: Evaluated NdArray matching xs.shape.

### `NdArray.gradient`

```up
func NdArray.gradient(dx: float = 1.0) -> NdArray
```

Fluent central-difference numerical gradient calling ndGradient(this, dx).

Parameters:
- `dx`: Uniform grid spacing (default 1.0).

Returns: 1D NdArray of first derivatives.

### `NdArray.trapz`

```up
func NdArray.trapz(x: NdArray) -> float
```

Fluent trapezoidal definite integral of y = this with respect to x.

Parameters:
- `x`: Monotonic 1D coordinate NdArray.

Returns: Scalar definite integral.

### `NdArray.trapezoid`

```up
func NdArray.trapezoid(x: NdArray) -> float
```

Fluent trapezoidal definite integral alias matching NumPy 2 trapezoid(y, x).

Parameters:
- `x`: Monotonic 1D coordinate NdArray.

Returns: Scalar definite integral.

### `NdArray.polyfit`

```up
func NdArray.polyfit(y: NdArray, deg: int) -> List<float>
```

Fit a least-squares polynomial of degree deg to (this, y) returning raw coefficients.

Parameters:
- `y`: Dependent variable 1D NdArray.
- `deg`: Polynomial degree.

Returns: Descending-degree coefficient list.

### `NdArray.fitPoly`

```up
func NdArray.fitPoly(y: NdArray, deg: int) -> Polynomial
```

Fit a least-squares polynomial of degree deg to (this, y) returning a fluent Polynomial.

Parameters:
- `y`: Dependent variable 1D NdArray.
- `deg`: Polynomial degree.

Returns: Chainable Polynomial instance.

### `NdArray.cubicSpline`

```up
func NdArray.cubicSpline(y: NdArray) -> CubicSpline
```

Fit a natural cubic spline through knots (this, y) for fluent evaluation.

Parameters:
- `y`: Dependent knot values NdArray.

Returns: Fitted CubicSpline instance.

### `NdArray.interp1dLinear`

```up
func NdArray.interp1dLinear(y: NdArray, xq: float) -> float
```

Perform 1D linear interpolation at xq over sorted knots (this, y).

Parameters:
- `y`: Dependent knot values NdArray.
- `xq`: Scalar query coordinate.

Returns: Interpolated float64 value.

### `NdArray.interp1dCubic`

```up
func NdArray.interp1dCubic(y: NdArray, xq: float) -> float
```

Perform 1D natural cubic spline interpolation at xq over sorted knots (this, y).

Parameters:
- `y`: Dependent knot values NdArray.
- `xq`: Scalar query coordinate.

Returns: Interpolated float64 value.

### `NdArray.polyroots`

```up
func NdArray.polyroots() -> NdArray
```

Compute polynomial roots from descending coefficients stored in this 1D NdArray.

Returns: 1D NdArray of roots.

### `ScalarProblem`

```up
class ScalarProblem
```

Fluent builder for 1D scalar root finding, quadrature, and scalar minimization.

Fields:
- `a: float`
- `b: float`
- `tolVal: float`
- `maxIterVal: int`

### `ScalarProblem.init`

```up
func ScalarProblem.init(f: (float) -> float) -> ScalarProblem
```

Initialize a ScalarProblem wrapping scalar objective or integrand f(x).

Parameters:
- `f`: Scalar function (float) -> float.

### `ScalarProblem.bracket`

```up
func ScalarProblem.bracket(a: float, b: float) -> ScalarProblem
```

Set the search bracket [a, b] for root finding or minimization.

Parameters:
- `a`: Lower endpoint.
- `b`: Upper endpoint.

Returns: This ScalarProblem for chaining.

### `ScalarProblem.interval`

```up
func ScalarProblem.interval(a: float, b: float) -> ScalarProblem
```

Set the definite integration interval [a, b].

Parameters:
- `a`: Lower integration bound.
- `b`: Upper integration bound.

Returns: This ScalarProblem for chaining.

### `ScalarProblem.tol`

```up
func ScalarProblem.tol(tol: float) -> ScalarProblem
```

Configure convergence tolerance for root finding, minimization, or quadrature.

Parameters:
- `tol`: Positive convergence tolerance.

Returns: This ScalarProblem for chaining.

### `ScalarProblem.maxIter`

```up
func ScalarProblem.maxIter(n: int) -> ScalarProblem
```

Configure maximum iteration count.

Parameters:
- `n`: Maximum iterations.

Returns: This ScalarProblem for chaining.

### `ScalarProblem.bisect`

```up
func ScalarProblem.bisect() -> float
```

Solve f(x) = 0 on [a, b] via bisection.

Returns: Root estimate.

### `ScalarProblem.brentq`

```up
func ScalarProblem.brentq() -> float
```

Solve f(x) = 0 on [a, b] via Brent's superlinear method.

Returns: Root estimate.

### `ScalarProblem.newton`

```up
func ScalarProblem.newton(df: (float) -> float, x0: float) -> float
```

Solve f(x) = 0 starting at x0 via Newton-Raphson using analytic derivative df.

Parameters:
- `df`: Derivative function (float) -> float.
- `x0`: Initial guess.

Returns: Root estimate.

### `ScalarProblem.minimizeBrent`

```up
func ScalarProblem.minimizeBrent() -> float
```

Minimize f(x) on [a, b] via Brent's parabolic-golden section search.

Returns: Minimizer x*.

### `ScalarProblem.simpson`

```up
func ScalarProblem.simpson(n: int = 100) -> float
```

Integrate f(x) over [a, b] using composite Simpson's rule with n subintervals.

Parameters:
- `n`: Even positive subinterval count (default 100).

Returns: Scalar definite integral.

### `ScalarProblem.quad`

```up
func ScalarProblem.quad() -> float
```

Integrate f(x) over [a, b] using adaptive Simpson quadrature to configured tolerance.

Returns: Scalar definite integral.

### `scalarFn`

```up
func scalarFn(f: (float) -> float) -> ScalarProblem
```

Create a fluent ScalarProblem builder for 1D root finding, integration, or minimization.

Parameters:
- `f`: Scalar function (float) -> float.

Returns: ScalarProblem builder.

```up
r = scalarFn((x: float) => x * x - 2.0).bracket(1.0, 2.0).tol(1e-12).brentq()
```

### `Optimizer`

```up
class Optimizer
```

Fluent builder for unconstrained multivariate optimization (BFGS, L-BFGS, CG, Nelder-Mead, GD).

Fields:
- `x0: List<float>`
- `tolVal: float`
- `maxIterVal: int`
- `mHistoryVal: int`
- `lrVal: float`

### `Optimizer.init`

```up
func Optimizer.init(f: (List<float>) -> float, x0: List<float>) -> Optimizer
```

Initialize an Optimizer from objective f and starting point x0.

Parameters:
- `f`: Objective function (List<float>) -> float.
- `x0`: Initial parameter vector.

### `Optimizer.tol`

```up
func Optimizer.tol(tol: float) -> Optimizer
```

Set the gradient/simplex convergence tolerance.

Parameters:
- `tol`: Positive tolerance.

Returns: This Optimizer for chaining.

### `Optimizer.maxIter`

```up
func Optimizer.maxIter(n: int) -> Optimizer
```

Set the maximum optimization iterations.

Parameters:
- `n`: Positive iteration cap.

Returns: This Optimizer for chaining.

### `Optimizer.history`

```up
func Optimizer.history(m: int) -> Optimizer
```

Set the limited-memory history size m for L-BFGS.

Parameters:
- `m`: Number of recent curvature pairs to retain.

Returns: This Optimizer for chaining.

### `Optimizer.lr`

```up
func Optimizer.lr(rate: float) -> Optimizer
```

Set the fixed step size (learning rate) for gradient descent.

Parameters:
- `rate`: Positive learning rate.

Returns: This Optimizer for chaining.

### `Optimizer.bfgs`

```up
func Optimizer.bfgs() -> OptResult
```

Run dense BFGS quasi-Newton minimization.

Returns: OptResult holding minimizer x, fval, iterations, and convergence flag.

### `Optimizer.lbfgs`

```up
func Optimizer.lbfgs() -> OptResult
```

Run limited-memory L-BFGS minimization.

Returns: OptResult holding minimizer x, fval, iterations, and convergence flag.

### `Optimizer.cg`

```up
func Optimizer.cg() -> OptResult
```

Run Polak-Ribiere nonlinear Conjugate Gradient minimization.

Returns: OptResult holding minimizer x, fval, iterations, and convergence flag.

### `Optimizer.nelderMead`

```up
func Optimizer.nelderMead() -> List<float>
```

Run derivative-free Nelder-Mead simplex minimization.

Returns: Minimizer parameter list.

### `Optimizer.gradDescent`

```up
func Optimizer.gradDescent() -> List<float>
```

Run fixed-step gradient descent minimization.

Returns: Minimizer parameter list.

### `optimize`

```up
func optimize(f: (List<float>) -> float, x0: List<float>) -> Optimizer
```

Create a fluent multivariate Optimizer builder for objective f starting at x0.

Parameters:
- `f`: Objective function (List<float>) -> float.
- `x0`: Initial parameter vector.

Returns: Optimizer builder.

```up
opt = optimize((p: List<float>) -> float => (p[0] - 2.0) * (p[0] - 2.0), [0.0]).tol(1e-7).lbfgs()
```

### `LeastSquaresProblem`

```up
class LeastSquaresProblem
```

Fluent builder for nonlinear least-squares regression via Levenberg-Marquardt.

Fields:
- `x0: List<float>`
- `tolVal: float`
- `maxIterVal: int`

### `LeastSquaresProblem.init`

```up
func LeastSquaresProblem.init(resFn: (List<float>) -> List<float>, x0: List<float>) -> LeastSquaresProblem
```

Initialize a LeastSquaresProblem from residual vector function and initial parameters.

Parameters:
- `resFn`: Residual function (List<float>) -> List<float>.
- `x0`: Initial parameter vector.

### `LeastSquaresProblem.tol`

```up
func LeastSquaresProblem.tol(tol: float) -> LeastSquaresProblem
```

Set convergence tolerance for step and residual norm.

Parameters:
- `tol`: Positive tolerance.

Returns: This LeastSquaresProblem for chaining.

### `LeastSquaresProblem.maxIter`

```up
func LeastSquaresProblem.maxIter(n: int) -> LeastSquaresProblem
```

Set maximum Levenberg-Marquardt iterations.

Parameters:
- `n`: Iteration limit.

Returns: This LeastSquaresProblem for chaining.

### `LeastSquaresProblem.solveLm`

```up
func LeastSquaresProblem.solveLm() -> LmResult
```

Solve the nonlinear least-squares problem with damped Levenberg-Marquardt.

Returns: LmResult holding fitted parameters, cost, and convergence metadata.

### `leastSquares`

```up
func leastSquares(resFn: (List<float>) -> List<float>, x0: List<float>) -> LeastSquaresProblem
```

Create a fluent nonlinear least-squares builder for residual function resFn and initial parameters x0.

Parameters:
- `resFn`: Residual function (List<float>) -> List<float>.
- `x0`: Initial parameter guess.

Returns: LeastSquaresProblem builder.

### `OdeProblem`

```up
class OdeProblem
```

Fluent builder for vector initial-value ODE systems y'(t) = f(t, y) supporting RK4, RK45, Implicit Euler, and BDF.

Fields:
- `y0: List<float>`
- `t0: float`
- `t1: float`
- `rtolVal: float`
- `atolVal: float`
- `maxStepsVal: int`
- `stepsVal: int`
- `newtonTolVal: float`

### `OdeProblem.init`

```up
func OdeProblem.init(rhs: (float, List<float>) -> List<float>, y0: List<float>) -> OdeProblem
```

Initialize an OdeProblem with vector RHS f(t, y) and initial state y0.

Parameters:
- `rhs`: Derivative function (float, List<float>) -> List<float>.
- `y0`: Initial state vector at t0.

### `OdeProblem.span`

```up
func OdeProblem.span(t0: float, t1: float) -> OdeProblem
```

Set the integration time interval [t0, t1].

Parameters:
- `t0`: Initial time.
- `t1`: Final time.

Returns: This OdeProblem for chaining.

### `OdeProblem.tol`

```up
func OdeProblem.tol(rtol: float = 1e-6, atol: float = 1e-9) -> OdeProblem
```

Configure relative and absolute error tolerances for adaptive RK45 / BDF solvers.

Parameters:
- `rtol`: Relative tolerance (default 1e-6).
- `atol`: Absolute tolerance (default 1e-9).

Returns: This OdeProblem for chaining.

### `OdeProblem.maxSteps`

```up
func OdeProblem.maxSteps(n: int) -> OdeProblem
```

Configure maximum adaptive steps for RK45 or BDF.

Parameters:
- `n`: Maximum step count.

Returns: This OdeProblem for chaining.

### `OdeProblem.steps`

```up
func OdeProblem.steps(n: int) -> OdeProblem
```

Configure fixed step count for RK4 or Implicit Euler.

Parameters:
- `n`: Number of uniform steps.

Returns: This OdeProblem for chaining.

### `OdeProblem.newtonTol`

```up
func OdeProblem.newtonTol(tol: float) -> OdeProblem
```

Configure inner Newton-Raphson tolerance for Implicit Euler stages.

Parameters:
- `tol`: Newton convergence tolerance.

Returns: This OdeProblem for chaining.

### `OdeProblem.solveRk4`

```up
func OdeProblem.solveRk4() -> NdArray
```

Integrate the ODE system using fixed-step classic 4th-order Runge-Kutta.

Returns: 2D NdArray of shape [steps + 1, dim].

### `OdeProblem.solveRk45`

```up
func OdeProblem.solveRk45() -> OdeResult
```

Integrate the ODE system using adaptive Dormand-Prince RK4(5).

Returns: OdeResult holding adaptive time grid t and state matrix y.

### `OdeProblem.solveImplicitEuler`

```up
func OdeProblem.solveImplicitEuler() -> OdeResult
```

Integrate a stiff ODE system using fixed-step A-stable Implicit Euler.

Returns: OdeResult holding time grid t and state matrix y.

### `OdeProblem.solveBdf`

```up
func OdeProblem.solveBdf() -> OdeResult
```

Integrate a stiff ODE system using adaptive variable-step BDF(1-2).

Returns: OdeResult holding adaptive time grid t and state matrix y.

### `ode`

```up
func ode(rhs: (float, List<float>) -> List<float>, y0: List<float>) -> OdeProblem
```

Create a fluent vector ODE solver builder for y'(t) = rhs(t, y) with initial state y0.

Parameters:
- `rhs`: Derivative function (float, List<float>) -> List<float>.
- `y0`: Initial state vector.

Returns: OdeProblem builder.

```up
sol = ode((t: float, y: List<float>) -> List<float> => [-y[0]], [1.0]).span(0.0, 1.0).solveRk45()
```

### `ScalarOdeProblem`

```up
class ScalarOdeProblem
```

Fluent builder for scalar initial-value ODEs y'(t) = f(t, y).

Fields:
- `y0: float`
- `t0: float`
- `t1: float`
- `stepsVal: int`

### `ScalarOdeProblem.init`

```up
func ScalarOdeProblem.init(rhs: (float, float) -> float, y0: float) -> ScalarOdeProblem
```

Initialize a ScalarOdeProblem with scalar RHS f(t, y) and initial value y0.

Parameters:
- `rhs`: Scalar derivative function (float, float) -> float.
- `y0`: Initial scalar state.

### `ScalarOdeProblem.span`

```up
func ScalarOdeProblem.span(t0: float, t1: float) -> ScalarOdeProblem
```

Set the integration time interval [t0, t1].

Parameters:
- `t0`: Initial time.
- `t1`: Final time.

Returns: This ScalarOdeProblem for chaining.

### `ScalarOdeProblem.steps`

```up
func ScalarOdeProblem.steps(n: int) -> ScalarOdeProblem
```

Set the uniform step count.

Parameters:
- `n`: Positive number of RK4 steps.

Returns: This ScalarOdeProblem for chaining.

### `ScalarOdeProblem.solveRk4`

```up
func ScalarOdeProblem.solveRk4() -> NdArray
```

Integrate the scalar ODE using 4th-order Runge-Kutta.

Returns: 1D NdArray of length steps + 1.

### `odeScalar`

```up
func odeScalar(rhs: (float, float) -> float, y0: float) -> ScalarOdeProblem
```

Create a fluent scalar ODE builder for y'(t) = rhs(t, y) with initial condition y0.

Parameters:
- `rhs`: Scalar derivative function (float, float) -> float.
- `y0`: Initial scalar state.

Returns: ScalarOdeProblem builder.

```up
traj = odeScalar((t: float, y: float) => -0.5 * y, 1.0).span(0.0, 2.0).steps(100).solveRk4()
```

<a id="sparse"></a>
## Sparse Matrices and Krylov Solvers

CSR, CSC, and COO formats with lossless conversions, Gustavson SpGEMM, CG/Jacobi-PCG/IC(0)-PCG, and non-symmetric BiCGSTAB/GMRES with ILU(0) preconditioning.

### `CgWorkspace`

```up
class CgWorkspace
```

Reusable Conjugate Gradient scratch workspace holding residual, search direction, and SpMV vectors.

Fields:
- `r: List<float>`
- `p: List<float>`
- `ap: List<float>`

### `CgWorkspace.init`

```up
func CgWorkspace.init(maxN: int = 4096) -> CgWorkspace
```

Allocate a reusable CgWorkspace sized for sparse linear systems up to maxN unknowns.

Parameters:
- `maxN`: Initial vector capacity (default 4096).

### `CgWorkspace.ensure`

```up
func CgWorkspace.ensure(n: int) -> nil
```

Ensure internal scratch vectors have at least n elements.

Parameters:
- `n`: Required system dimension.

### `sparseZeroF64`

```up
func sparseZeroF64(p: Ptr, n: int) -> nil
```

Zero n float64 elements starting at raw pointer p using 16-wide SIMD stores.

Parameters:
- `p`: Destination float64 pointer.
- `n`: Number of elements to zero.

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
- `validated: bool`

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

### `CsrMatrix.validateIndices`

```up
func CsrMatrix.validateIndices() -> nil
```

Validate CSR row pointers and column indices once so subsequent SpMV/CG loops execute safely without per-entry bounds checks.

### `CsrMatrix.spmvInto`

```up
func CsrMatrix.spmvInto(x: NdArray, out: NdArray) -> nil
```

Multiply this sparse matrix by a dense vector directly into pre-allocated out [rows] with zero heap allocations.

Parameters:
- `x`: Contiguous input vector NdArray of length cols.
- `out`: Pre-allocated contiguous output vector NdArray of length rows.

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

### `NdArray.toCsr`

```up
func NdArray.toCsr(tol: float = 1e-12) -> CsrMatrix
```

Convert this dense 2D NdArray into a Compressed Sparse Row matrix, dropping entries with |v| <= tol.

Parameters:
- `tol`: Zero-drop threshold (default 1e-12).

Returns: CsrMatrix representation.

### `CsrMatrix.matvec`

```up
func CsrMatrix.matvec(x: NdArray) -> NdArray
```

Fluent sparse matrix-vector product alias calling this.spmv(x).

Parameters:
- `x`: Input 1D vector NdArray.

Returns: Product vector NdArray.

### `CooMatrix`

```up
class CooMatrix
```

Coordinate list (COO) sparse matrix storing (row, col, value) triplets for fast incremental assembly.

Fields:
- `rows: int`
- `cols: int`
- `rowIdx: List<int>`
- `colIdx: List<int>`
- `values: List<float>`

### `CooMatrix.init`

```up
func CooMatrix.init(rows: int, cols: int, rowIdx: List<int>, colIdx: List<int>, values: List<float>) -> CooMatrix
```

Construct a COO sparse matrix from explicit dimensions and triplet arrays.

Parameters:
- `rows`: Number of matrix rows.
- `cols`: Number of matrix columns.
- `rowIdx`: Row index per stored entry.
- `colIdx`: Column index per stored entry.
- `values`: Nonzero values matching rowIdx and colIdx.

### `CooMatrix.nnz`

```up
func CooMatrix.nnz() -> int
```

Return the number of stored triplet entries.

Returns: Entry count.

### `CooMatrix.density`

```up
func CooMatrix.density() -> float
```

Return the ratio of stored triplets to total matrix elements.

Returns: Density ratio in [0.0, 1.0].

### `CooMatrix.addEntry`

```up
func CooMatrix.addEntry(r: int, c: int, v: float) -> nil
```

Append a single (r, c, v) triplet to this COO matrix in O(1) amortized time.

Parameters:
- `r`: Row index in [0, rows).
- `c`: Column index in [0, cols).
- `v`: Entry value.

### `CooMatrix.withEntry`

```up
func CooMatrix.withEntry(r: int, c: int, v: float) -> CooMatrix
```

Fluent chainable triplet appender calling addEntry(r, c, v) and returning this CooMatrix.

Parameters:
- `r`: Row index in [0, rows).
- `c`: Column index in [0, cols).
- `v`: Entry value.

Returns: This CooMatrix for chaining.

### `CooMatrix.matvec`

```up
func CooMatrix.matvec(x: NdArray) -> NdArray
```

Fluent matrix-vector product alias calling this.spmv(x).

Parameters:
- `x`: Input 1D vector NdArray.

Returns: Product vector NdArray.

### `CooMatrix.transpose`

```up
func CooMatrix.transpose() -> CooMatrix
```

Return the exact transpose of this COO matrix by swapping row and column index lists.

Returns: Transposed CooMatrix of shape [cols, rows].

### `CooMatrix.spmv`

```up
func CooMatrix.spmv(x: NdArray) -> NdArray
```

Multiply this COO matrix by a dense vector (y = A * x) in O(nnz) time.

Parameters:
- `x`: Input vector NdArray of length cols.

Returns: Result vector NdArray of shape [rows].

### `CooMatrix.toCsr`

```up
func CooMatrix.toCsr() -> CsrMatrix
```

Convert this COO matrix into a canonical CsrMatrix, sorting columns and summing duplicate (r, c) triplets.

Returns: Canonical CsrMatrix of shape [rows, cols].

### `CooMatrix.toDense`

```up
func CooMatrix.toDense() -> NdArray
```

Materialize this COO matrix into a dense 2D NdArray, summing any duplicate triplets.

Returns: Dense NdArray of shape [rows, cols].

### `cooFromTriplets`

```up
func cooFromTriplets(rows: int, cols: int, rowIdx: List<int>, colIdx: List<int>, values: List<float>) -> CooMatrix
```

Construct a CooMatrix from explicit dimensions and (rowIdx, colIdx, values) triplet lists.

Parameters:
- `rows`: Number of rows.
- `cols`: Number of columns.
- `rowIdx`: Row indices.
- `colIdx`: Column indices.
- `values`: Nonzero values.

Returns: Initialized CooMatrix.

```up
coo = cooFromTriplets(2, 2, [0, 1], [0, 1], [4.0, 5.0])
```

### `cooFromDense`

```up
func cooFromDense(a: NdArray, tol: float = 1e-12) -> CooMatrix
```

Convert a dense 2D NdArray into a CooMatrix, dropping entries with |v| <= tol.

Parameters:
- `a`: Input 2D NdArray.
- `tol`: Zero threshold (default 1e-12).

Returns: CooMatrix representation of a.

### `CsrMatrix.toCoo`

```up
func CsrMatrix.toCoo() -> CooMatrix
```

Convert this CsrMatrix back into a coordinate list CooMatrix.

Returns: CooMatrix containing the same nonzero entries.

### `NdArray.toCoo`

```up
func NdArray.toCoo(tol: float = 1e-12) -> CooMatrix
```

Convert this dense 2D NdArray into a Coordinate list (COO) sparse matrix, dropping entries with |v| <= tol.

Parameters:
- `tol`: Zero-drop threshold (default 1e-12).

Returns: CooMatrix representation.

### `CscMatrix`

```up
class CscMatrix
```

Compressed Sparse Column (CSC) matrix storing column pointers, row indices, and nonzero values.

Fields:
- `rows: int`
- `cols: int`
- `values: List<float>`
- `rowIdx: List<int>`
- `colPtr: List<int>`

### `CscMatrix.init`

```up
func CscMatrix.init(rows: int, cols: int, values: List<float>, rowIdx: List<int>, colPtr: List<int>) -> CscMatrix
```

Construct a CSC sparse matrix from explicit dimensions and raw index arrays.

Parameters:
- `rows`: Number of matrix rows.
- `cols`: Number of matrix columns.
- `values`: Nonzero entry values in column-major order.
- `rowIdx`: Row index for each stored entry.
- `colPtr`: Column offset pointers of length cols + 1.

### `CscMatrix.nnz`

```up
func CscMatrix.nnz() -> int
```

Return the number of stored nonzero entries.

Returns: Stored nonzero count.

### `CscMatrix.spmv`

```up
func CscMatrix.spmv(x: NdArray) -> NdArray
```

Compute the sparse matrix-vector product y = A * x in O(nnz) time.

Parameters:
- `x`: Input 1D vector NdArray of length cols.

Returns: Product 1D NdArray of length rows.

### `CscMatrix.toDense`

```up
func CscMatrix.toDense() -> NdArray
```

Materialize this CSC matrix as a dense 2D NdArray.

Returns: Dense NdArray of shape [rows, cols].

### `CscMatrix.toCsr`

```up
func CscMatrix.toCsr() -> CsrMatrix
```

Convert this CSC matrix into CSR format in O(nnz + rows + cols) time.

Returns: Equivalent CsrMatrix with sorted column indices per row.

### `CscMatrix.toCoo`

```up
func CscMatrix.toCoo() -> CooMatrix
```

Convert this CSC matrix into coordinate list (COO) format.

Returns: Equivalent CooMatrix.

### `CscMatrix.matvec`

```up
func CscMatrix.matvec(x: NdArray) -> NdArray
```

Fluent matrix-vector product alias calling this.spmv(x).

Parameters:
- `x`: Input 1D vector NdArray.

Returns: Product vector NdArray.

### `CscMatrix.transpose`

```up
func CscMatrix.transpose() -> CscMatrix
```

Return the exact transpose of this CSC matrix in O(nnz + rows + cols) time.

Returns: Transposed CscMatrix of shape [cols, rows].

### `CsrMatrix.toCsc`

```up
func CsrMatrix.toCsc() -> CscMatrix
```

Convert this CsrMatrix into Compressed Sparse Column (CSC) format in O(nnz + rows + cols) time.

Returns: Equivalent CscMatrix with sorted row indices per column.

### `CooMatrix.toCsc`

```up
func CooMatrix.toCsc() -> CscMatrix
```

Convert this CooMatrix into Compressed Sparse Column (CSC) format (summing duplicate entries).

Returns: Equivalent CscMatrix.

### `cscFromDense`

```up
func cscFromDense(a: NdArray, tol: float = 1e-12) -> CscMatrix
```

Convert a dense 2D NdArray into a Compressed Sparse Column (CSC) matrix, dropping entries with |v| <= tol.

Parameters:
- `a`: Dense 2D NdArray.
- `tol`: Zero-drop threshold (default 1e-12).

Returns: CscMatrix representation.

### `NdArray.toCsc`

```up
func NdArray.toCsc(tol: float = 1e-12) -> CscMatrix
```

Convert this dense 2D NdArray into a Compressed Sparse Column (CSC) matrix.

Parameters:
- `tol`: Zero-drop threshold (default 1e-12).

Returns: CscMatrix representation.

### `csrMatmul`

```up
func csrMatmul(a: CsrMatrix, b: CsrMatrix, tol: float = 1e-15) -> CsrMatrix
```

Multiply two CSR sparse matrices C = A * B via Gustavson sparse-sparse accumulator (SpGEMM). Runs in O(flops + nnz(C) log deg) time without materializing dense intermediate arrays and drops entries with |v| <= tol.

Parameters:
- `a`: Left CsrMatrix of shape [m, k].
- `b`: Right CsrMatrix of shape [k, n].
- `tol`: Optional drop tolerance for near-zero cancellation results (default 1e-15).

Returns: Product CsrMatrix of shape [m, n] with sorted column indices per row.

### `CsrMatrix.matmul`

```up
func CsrMatrix.matmul(other: CsrMatrix) -> CsrMatrix
```

Fluent sparse-sparse matrix multiplication calling csrMatmul(this, other).

Parameters:
- `other`: Right CsrMatrix operand.

Returns: Product CsrMatrix.

### `csrCgSolveInto`

```up
func csrCgSolveInto(a: CsrMatrix, b: NdArray, out: NdArray, tol: float, maxIter: int, ws: CgWorkspace) -> nil
```

Solve a symmetric positive definite sparse linear system A * x = b into pre-allocated out [n] reusing a CgWorkspace. Validates CSR indices once upfront, runs 2-row unrolled SpMV with fused p^T A p accumulation, and executes 8-wide <4 x double> SIMD FMA AXPY/dot updates with zero allocations per iteration.

Parameters:
- `a`: Symmetric positive definite CsrMatrix of shape [n, n].
- `b`: Right-hand side vector NdArray of length n.
- `out`: Pre-allocated contiguous 1D solution vector NdArray of length n.
- `tol`: Residual L2 norm stopping tolerance.
- `maxIter`: Maximum number of Conjugate Gradient iterations.
- `ws`: Reusable CgWorkspace instance.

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

### `CsrMatrix.solveCg`

```up
func CsrMatrix.solveCg(b: NdArray, tol: float = 1e-10, maxIter: int = 500) -> NdArray
```

Fluent Conjugate Gradient solver calling csrCgSolve(this, b, tol, maxIter).

Parameters:
- `b`: Right-hand side vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `maxIter`: Maximum CG iterations (default 500).

Returns: Solution vector NdArray.

### `csrPcgSolve`

```up
func csrPcgSolve(a: CsrMatrix, b: NdArray, tol: float, maxIter: int) -> NdArray
```

Solve a symmetric positive definite sparse system A * x = b via Jacobi-Preconditioned Conjugate Gradient. Uses the diagonal preconditioner M = diag(A) to reduce the effective condition number on heterogeneous or anisotropic SPD systems while keeping O(nnz) cost per iteration.

Parameters:
- `a`: Symmetric positive definite CsrMatrix of shape [n, n].
- `b`: Right-hand side vector NdArray of length n.
- `tol`: Residual L2 norm stopping tolerance.
- `maxIter`: Maximum number of PCG iterations.

Returns: Approximate solution vector x of shape [n].

```up
sp = csrFromDense(ndDiag([10.0, 20.0, 30.0, 40.0]), 1e-12)
x = csrPcgSolve(sp, ndOnes([4]), 1e-10, 200)
```

### `CsrMatrix.solvePcg`

```up
func CsrMatrix.solvePcg(b: NdArray, tol: float = 1e-10, maxIter: int = 500) -> NdArray
```

Fluent Jacobi-Preconditioned Conjugate Gradient solver calling csrPcgSolve(this, b, tol, maxIter).

Parameters:
- `b`: Right-hand side vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `maxIter`: Maximum PCG iterations (default 500).

Returns: Solution vector NdArray.

### `Ic0Factor`

```up
class Ic0Factor
```

Zero-fill Incomplete Cholesky IC(0) factor L stored in lower-triangular CSR form.

Fields:
- `n: int`
- `rowPtr: List<int>`
- `colIdx: List<int>`
- `values: List<float>`
- `diagVal: List<float>`

### `Ic0Factor.init`

```up
func Ic0Factor.init(n: int, rowPtr: List<int>, colIdx: List<int>, values: List<float>, diagVal: List<float>) -> Ic0Factor
```

Initialize an Ic0Factor container.

Parameters:
- `n`: Matrix dimension.
- `rowPtr`: Lower-triangular CSR row pointers of length n + 1.
- `colIdx`: Column indices of lower-triangular entries (including diagonal).
- `values`: Factor entries L_ij.
- `diagVal`: Diagonal entries L_ii for fast triangular solves.

### `csrIc0Factor`

```up
func csrIc0Factor(a: CsrMatrix) -> Ic0Factor
```

Compute the zero-fill Incomplete Cholesky IC(0) factorization L * L^T ~= A for an SPD CSR matrix. Preserves the exact lower-triangular sparsity pattern of A and falls back to diagonal shift on breakdown.

Parameters:
- `a`: Symmetric positive definite CsrMatrix [n, n].

Returns: Ic0Factor container usable with csrIc0Apply and csrPcgIc0Solve.

### `csrIc0Apply`

```up
func csrIc0Apply(fac: Ic0Factor, r: List<float>) -> List<float>
```

Apply the IC(0) preconditioner solving (L * L^T) * z = r via forward and backward triangular substitution.

Parameters:
- `fac`: Precomputed Ic0Factor.
- `r`: Input residual vector of length n.

Returns: Preconditioned vector z of length n.

### `csrPcgIc0Solve`

```up
func csrPcgIc0Solve(a: CsrMatrix, b: NdArray, tol: float = 1e-10, maxIter: int = 500) -> NdArray
```

Solve an SPD sparse system A * x = b via IC(0)-Preconditioned Conjugate Gradient.

Parameters:
- `a`: Symmetric positive definite CsrMatrix [n, n].
- `b`: Right-hand side vector NdArray [n].
- `tol`: Residual L2 norm stopping tolerance (default 1e-10).
- `maxIter`: Maximum PCG iterations (default 500).

Returns: Solution vector NdArray [n].

### `Ilu0Factor`

```up
class Ilu0Factor
```

Zero-fill Incomplete LU ILU(0) factor storing combined unit-lower L and upper U in CSR form.

Fields:
- `n: int`
- `rowPtr: List<int>`
- `colIdx: List<int>`
- `values: List<float>`
- `diagIdx: List<int>`

### `Ilu0Factor.init`

```up
func Ilu0Factor.init(n: int, rowPtr: List<int>, colIdx: List<int>, values: List<float>, diagIdx: List<int>) -> Ilu0Factor
```

Initialize an Ilu0Factor container.

Parameters:
- `n`: Matrix dimension.
- `rowPtr`: CSR row pointers of length n + 1.
- `colIdx`: CSR column indices (sorted per row).
- `values`: Combined L (strict lower) and U (diagonal + upper) entries.
- `diagIdx`: Index into values/colIdx of the diagonal entry for each row.

### `csrIlu0Factor`

```up
func csrIlu0Factor(a: CsrMatrix) -> Ilu0Factor
```

Compute the zero-fill Incomplete LU ILU(0) factorization L * U ~= A on a general square CSR sparsity pattern.

Parameters:
- `a`: Square CsrMatrix [n, n] (non-symmetric allowed).

Returns: Ilu0Factor container usable with csrIlu0Apply, csrBicgstabSolve, and csrGmresSolve.

### `csrIlu0Apply`

```up
func csrIlu0Apply(fac: Ilu0Factor, r: List<float>) -> List<float>
```

Apply the ILU(0) preconditioner solving (L * U) * z = r via unit-lower forward and upper backward substitution.

Parameters:
- `fac`: Precomputed Ilu0Factor.
- `r`: Input vector of length n.

Returns: Preconditioned vector z of length n.

### `csrBicgstabSolve`

```up
func csrBicgstabSolve(a: CsrMatrix, b: NdArray, tol: float = 1e-10, maxIter: int = 500, useIlu0: bool = false) -> NdArray
```

Solve a general non-symmetric sparse linear system A * x = b via BiCGSTAB with optional ILU(0) right-preconditioning.

Parameters:
- `a`: Square CsrMatrix [n, n] (may be non-symmetric).
- `b`: Right-hand side vector NdArray [n].
- `tol`: Relative/absolute residual L2 stopping tolerance (default 1e-10).
- `maxIter`: Maximum BiCGSTAB iterations (default 500).
- `useIlu0`: When true, applies ILU(0) right preconditioning (default false).

Returns: Approximate solution vector NdArray [n].

### `csrGmresSolve`

```up
func csrGmresSolve(a: CsrMatrix, b: NdArray, tol: float = 1e-10, restart: int = 30, maxRestarts: int = 50, useIlu0: bool = false) -> NdArray
```

Solve a general non-symmetric sparse linear system A * x = b via restarted GMRES(m) with optional ILU(0) preconditioning.

Parameters:
- `a`: Square CsrMatrix [n, n] (may be non-symmetric).
- `b`: Right-hand side vector NdArray [n].
- `tol`: Residual L2 stopping tolerance (default 1e-10).
- `restart`: Krylov subspace dimension m before restart (default 30).
- `maxRestarts`: Maximum restart cycles (default 50).
- `useIlu0`: When true, applies ILU(0) right preconditioning (default false).

Returns: Approximate solution vector NdArray [n].

### `CsrMatrix.solvePcgIc0`

```up
func CsrMatrix.solvePcgIc0(b: NdArray, tol: float = 1e-10, maxIter: int = 500) -> NdArray
```

Fluent IC(0)-Preconditioned CG solver calling csrPcgIc0Solve(this, b, tol, maxIter).

Parameters:
- `b`: Right-hand side vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `maxIter`: Maximum iterations (default 500).

Returns: Solution vector NdArray.

### `CsrMatrix.solveBicgstab`

```up
func CsrMatrix.solveBicgstab(b: NdArray, tol: float = 1e-10, maxIter: int = 500, useIlu0: bool = false) -> NdArray
```

Fluent BiCGSTAB solver for general non-symmetric sparse systems.

Parameters:
- `b`: Right-hand side vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `maxIter`: Maximum iterations (default 500).
- `useIlu0`: Enable ILU(0) right preconditioning (default false).

Returns: Solution vector NdArray.

### `CsrMatrix.solveGmres`

```up
func CsrMatrix.solveGmres(b: NdArray, tol: float = 1e-10, restart: int = 30, maxRestarts: int = 50, useIlu0: bool = false) -> NdArray
```

Fluent restarted GMRES(m) solver for general non-symmetric sparse systems.

Parameters:
- `b`: Right-hand side vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `restart`: Krylov restart dimension (default 30).
- `maxRestarts`: Maximum restart cycles (default 50).
- `useIlu0`: Enable ILU(0) right preconditioning (default false).

Returns: Solution vector NdArray.

### `CsrMatrix.solveCgInto`

```up
func CsrMatrix.solveCgInto(b: NdArray, out: NdArray, tol: float = 1e-10, maxIter: int = 500, ws: CgWorkspace = CgWorkspace(4096)) -> NdArray
```

Fluent zero-allocation CG solver writing into pre-allocated out and returning out for chaining.

Parameters:
- `b`: Right-hand side vector NdArray.
- `out`: Pre-allocated contiguous solution vector NdArray.
- `tol`: Residual tolerance (default 1e-10).
- `maxIter`: Maximum iterations (default 500).
- `ws`: Reusable CgWorkspace.

Returns: Populated out NdArray.

### `CsrMatrix.ic0Factor`

```up
func CsrMatrix.ic0Factor() -> Ic0Factor
```

Fluent incomplete Cholesky IC(0) factorization wrapper calling csrIc0Factor(this).

Returns: Ic0Factor preconditioner.

### `CsrMatrix.ilu0Factor`

```up
func CsrMatrix.ilu0Factor() -> Ilu0Factor
```

Fluent incomplete LU ILU(0) factorization wrapper calling csrIlu0Factor(this).

Returns: Ilu0Factor preconditioner.

### `Ic0Factor.apply`

```up
func Ic0Factor.apply(r: List<float>) -> List<float>
```

Apply this IC(0) preconditioner to residual vector r, solving (L L^T) z = r.

Parameters:
- `r`: Residual float list.

Returns: Preconditioned vector z.

### `Ilu0Factor.apply`

```up
func Ilu0Factor.apply(r: List<float>) -> List<float>
```

Apply this ILU(0) preconditioner to residual vector r, solving (L U) z = r.

Parameters:
- `r`: Residual float list.

Returns: Preconditioned vector z.

<a id="io"></a>
## NumPy and CSV I/O

Binary NumPy .npy (v1.0/v2.0, <f8 and <f4), multi-array .npz ZIP archives, and CSV/TSV loadtxt/savetxt helpers.

### `npyEncode`

```up
func npyEncode(a: NdArray) -> Bytes
```

Encode an NdArray into a little-endian float64 NumPy .npy v1.0 byte buffer.

Parameters:
- `a`: Input NdArray of any rank (copied to contiguous row-major order if needed).

Returns: Bytes buffer containing the 64 byte aligned NPY header and raw IEEE 754 float64 payload.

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

### `npzCrc32`

```up
func npzCrc32(data: Bytes) -> int
```

Compute IEEE 802.3 CRC-32 checksum over a Bytes buffer for standard ZIP / .npz archives.

Parameters:
- `data`: Bytes buffer to checksum.

Returns: Unsigned 32 bit CRC-32 value stored in int.

### `npzPushU16`

```up
func npzPushU16(buf: List<int>, v: int) -> nil
```

Append a 16 bit little-endian unsigned integer to a List<int> byte buffer.

Parameters:
- `buf`: Target byte list.
- `v`: Unsigned 16 bit integer.

### `npzPushU32`

```up
func npzPushU32(buf: List<int>, v: int) -> nil
```

Append a 32 bit little-endian unsigned integer to a List<int> byte buffer.

Parameters:
- `buf`: Target byte list.
- `v`: Unsigned 32 bit integer.

### `npzReadU16`

```up
func npzReadU16(data: Bytes, off: int) -> int
```

Read a 16 bit little-endian unsigned integer from a Bytes buffer.

Parameters:
- `data`: Source Bytes buffer.
- `off`: Byte offset.

Returns: Decoded integer.

### `npzReadU32`

```up
func npzReadU32(data: Bytes, off: int) -> int
```

Read a 32 bit little-endian unsigned integer from a Bytes buffer.

Parameters:
- `data`: Source Bytes buffer.
- `off`: Byte offset.

Returns: Decoded integer.

### `NpzArchive`

```up
class NpzArchive
```

In-memory container holding named NdArrays decoded from a NumPy .npz archive.

Fields:
- `names: List<str>`
- `arrays: List<NdArray>`

### `NpzArchive.init`

```up
func NpzArchive.init(names: List<str>, arrays: List<NdArray>) -> NpzArchive
```

Initialize an NpzArchive from parallel name and NdArray lists.

Parameters:
- `names`: Entry names (without .npy suffix).
- `arrays`: Matching NdArray instances.

### `NpzArchive.get`

```up
func NpzArchive.get(name: str) -> NdArray
```

Look up an NdArray by entry name, throwing if not found.

Parameters:
- `name`: Array key name.

Returns: Matching NdArray.

### `NpzArchive.has`

```up
func NpzArchive.has(name: str) -> bool
```

Return true if this archive contains an array with the given name.

Parameters:
- `name`: Array key name.

Returns: True if present.

### `NpzArchive.add`

```up
func NpzArchive.add(name: str, arr: NdArray) -> NpzArchive
```

Append or replace a named NdArray in this archive and return this archive for fluent chaining.

Parameters:
- `name`: Array key name (without .npy suffix).
- `arr`: NdArray to store under name.

Returns: This NpzArchive for chaining.

### `NpzArchive.encode`

```up
func NpzArchive.encode() -> Bytes
```

Encode all named arrays in this archive into a NumPy-compatible .npz ZIP Bytes buffer.

Returns: Raw .npz ZIP Bytes.

### `NpzArchive.save`

```up
func NpzArchive.save(path: str) -> int
```

Save all named arrays in this archive to a NumPy-compatible .npz file on disk.

Parameters:
- `path`: Destination .npz file path.

Returns: Number of bytes written.

### `npzArchive`

```up
func npzArchive() -> NpzArchive
```

Create an empty mutable NpzArchive builder for fluent chaining via .add(name, arr).save(path).

Returns: Empty NpzArchive.

```up
raw = npzArchive().add("x", [1.0, 2.0].toNdArray()).encode()
```

### `npzEncode`

```up
func npzEncode(names: List<str>, arrays: List<NdArray>) -> Bytes
```

Encode multiple named NdArrays into a standard uncompressed NumPy .npz ZIP archive Bytes buffer.

Parameters:
- `names`: List of array names (".npy" is appended automatically in ZIP entries).
- `arrays`: Matching list of NdArrays.

Returns: Raw ZIP archive Bytes readable by NumPy numpy.load and npzDecode.

### `ioBytesSlice`

```up
func ioBytesSlice(raw: Bytes, start: int, end: int) -> Bytes
```

Slice a sub-range of a Bytes buffer cleanly outside loop lint rules.

Parameters:
- `raw`: Source Bytes buffer.
- `start`: Inclusive start byte offset.
- `end`: Exclusive end byte offset.

Returns: Copied sub-range Bytes buffer.

### `npzDecode`

```up
func npzDecode(raw: Bytes) -> NpzArchive
```

Decode an uncompressed NumPy .npz ZIP archive Bytes buffer into an NpzArchive.

Parameters:
- `raw`: Raw Bytes of an uncompressed .npz archive.

Returns: NpzArchive containing all decoded NdArrays.

### `npzSave`

```up
func npzSave(path: str, names: List<str>, arrays: List<NdArray>) -> int
```

Save multiple named NdArrays to a standard .npz archive file on disk, matching NumPy savez.

Parameters:
- `path`: Destination .npz file path.
- `names`: List of array names.
- `arrays`: Matching list of NdArrays.

Returns: Number of bytes written to disk.

### `npzLoad`

```up
func npzLoad(path: str) -> NpzArchive
```

Load a standard .npz archive file from disk into an NpzArchive, matching NumPy load for .npz files.

Parameters:
- `path`: Source .npz file path.

Returns: Decoded NpzArchive.

### `savetxt`

```up
func savetxt(path: str, a: NdArray, delimiter: str = ",", precision: int = 6) -> int
```

Save a 1D or 2D NdArray to a delimited text file (CSV/TSV), matching NumPy savetxt.

Parameters:
- `path`: Destination file path.
- `a`: Input 1D or 2D NdArray.
- `delimiter`: Column separator (default ",").
- `precision`: Decimal digits per entry (default 6).

Returns: Number of bytes written.

### `loadtxt`

```up
func loadtxt(path: str, delimiter: str = ",") -> NdArray
```

Load a delimited numeric text file (CSV/TSV) into a 2D NdArray, matching NumPy loadtxt.

Parameters:
- `path`: Source text file path.
- `delimiter`: Column separator (default ",").

Returns: Loaded 2D float64 NdArray.

### `NdArray.saveNpy`

```up
func NdArray.saveNpy(path: str) -> int
```

Fluent .npy save receiver calling npySave(path, this).

Parameters:
- `path`: Destination .npy file path.

Returns: Number of bytes written.

### `NdArray.saveCsv`

```up
func NdArray.saveCsv(path: str) -> int
```

Fluent .csv save receiver calling csvSave(path, this).

Parameters:
- `path`: Destination .csv file path.

Returns: Number of bytes written.

### `NdArray.encodeNpy`

```up
func NdArray.encodeNpy() -> Bytes
```

Fluent binary .npy encoder calling npyEncode(this).

Returns: Encoded NumPy .npy Bytes buffer.

### `NdArray.saveTxt`

```up
func NdArray.saveTxt(path: str, delimiter: str = ",", precision: int = 6) -> int
```

Fluent delimited text writer calling savetxt(path, this, delimiter, precision).

Parameters:
- `path`: Destination text file path.
- `delimiter`: Column separator (default ",").
- `precision`: Decimal digits per entry (default 6).

Returns: Number of bytes written.

<a id="lazy"></a>
## Lazy Kernel Fusion and upflow Parallelism

Zero-allocation deferred LazyArray pipelines with algebraic affine fusion and upflow multi-threaded ParallelArray execution controls.

### `LazyStage`

```up
class LazyStage
```

Single fused operation stage stored inside a LazyArray pipeline.

Fields:
- `op: int`
- `s1: float`
- `s2: float`
- `otherData: List<float>`
- `otherLen: int`
- `hasOther: bool`
- `hasFn: bool`

### `LazyStage.init`

```up
func LazyStage.init(op: int, s1: float, s2: float, otherData: List<float>, hasOther: bool, hasFn: bool, fnVal: (float) -> float) -> LazyStage
```

Initialize a LazyStage with operation code, scalar parameters, optional array operand, and optional lambda.

Parameters:
- `op`: Numeric operation code.
- `s1`: Primary scalar parameter.
- `s2`: Secondary scalar parameter (upper bound for clip).
- `otherData`: Flattened backing buffer of secondary array operand.
- `hasOther`: True when this stage reads from otherData.
- `hasFn`: True when this stage invokes fnVal.
- `fnVal`: Elementwise transform lambda used when hasFn is true.

### `lazyTanh`

```up
func lazyTanh(x: float) -> float
```

Numerically stable scalar hyperbolic tangent for fused lazy evaluation.

Parameters:
- `x`: Input float64.

Returns: tanh(x) in [-1.0, 1.0].

### `lazyIdentity`

```up
func lazyIdentity(x: float) -> float
```

Identity lambda used as placeholder for non-closure LazyStage instances.

Parameters:
- `x`: Input float.

Returns: Unchanged x.

### `lazySumAffineClamp`

```up
func lazySumAffineClamp(src: List<float>, n: int, preA: float, preB: float, lo: float, hi: float) -> float
```

Fused 16-wide SIMD sum of clamp(x * preA + preB, lo, hi) with zero heap allocations.

Parameters:
- `src`: Backing float64 data list.
- `n`: Element count.
- `preA`: Affine scale factor.
- `preB`: Affine bias offset.
- `lo`: Lower clamp bound.
- `hi`: Upper clamp bound.

Returns: Scalar sum.

### `lazySumAffineRelu`

```up
func lazySumAffineRelu(src: List<float>, n: int, preA: float, preB: float) -> float
```

Fused 16-wide SIMD sum of relu(x * preA + preB) with zero heap allocations.

Parameters:
- `src`: Backing float64 data list.
- `n`: Element count.
- `preA`: Affine scale factor.
- `preB`: Affine bias offset.

Returns: Scalar sum.

### `lazySumAffineAddClamp`

```up
func lazySumAffineAddClamp(src: List<float>, od: List<float>, n: int, preA: float, preB: float, lo: float, hi: float) -> float
```

Fused 16-wide SIMD sum of clamp(x * preA + preB + y, lo, hi) with zero heap allocations. Uses 4 independent <4 x double> vector accumulators with hardware FMA and branchless SIMD clamp.

Parameters:
- `src`: Primary float64 data list.
- `od`: Secondary float64 data list of matching length n.
- `n`: Element count.
- `preA`: Affine scale factor.
- `preB`: Affine bias offset.
- `lo`: Lower clamp bound.
- `hi`: Upper clamp bound.

Returns: Scalar sum.

### `parElemChunkPtr`

```up
func parElemChunkPtr(inPtr: Ptr, outPtr: Ptr, start: int, stop: int, opCode: int, scalar: float, bPtr: Ptr) -> int
```

Worker routine evaluating a parallel fused affine+activation chunk directly on shared CMem pointers.

Parameters:
- `inPtr`: Raw pointer to source float64 array.
- `outPtr`: Raw pointer to destination float64 array.
- `start`: Inclusive start index.
- `stop`: Exclusive end index.
- `opCode`: Operation code: 0 scale, 1 relu, 2 add-array, 3 mul-array.
- `scalar`: Scalar parameter for scale op.
- `bPtr`: Secondary array pointer for binary ops.

Returns: Number of elements processed.

### `parSumChunkPtr`

```up
func parSumChunkPtr(inPtr: Ptr, start: int, stop: int) -> float
```

Worker routine computing a partial sum over [start, stop) on a shared CMem float64 buffer.

Parameters:
- `inPtr`: Raw pointer to source float64 array.
- `start`: Inclusive start index.
- `stop`: Exclusive end index.

Returns: Partial sum of elements in [start, stop).

### `lazyFusedSumChunkPtr`

```up
func lazyFusedSumChunkPtr(inPtr: Ptr, opsPtr: Ptr, s1Ptr: Ptr, s2Ptr: Ptr, numStages: int, start: int, stop: int) -> float
```

Worker routine executing a fused scalar/unary LazyArray pipeline chunk [start, stop) and returning its partial sum.

Parameters:
- `inPtr`: Raw pointer to source float64 array.
- `opsPtr`: Raw pointer to op codes array (stored as float64).
- `s1Ptr`: Raw pointer to s1 float64 parameters.
- `s2Ptr`: Raw pointer to s2 float64 parameters.
- `numStages`: Number of fused stages.
- `start`: Inclusive start index.
- `stop`: Exclusive end index.

Returns: Partial sum of fused values in [start, stop).

### `lazyFusedChunkPtr`

```up
func lazyFusedChunkPtr(inPtr: Ptr, outPtr: Ptr, opsPtr: Ptr, s1Ptr: Ptr, s2Ptr: Ptr, numStages: int, start: int, stop: int) -> int
```

Worker routine executing a fused scalar/unary LazyArray pipeline chunk [start, stop) on shared CMem pointers.

Parameters:
- `inPtr`: Raw pointer to source float64 array.
- `outPtr`: Raw pointer to output float64 array.
- `opsPtr`: Raw pointer to int64 op codes array (stored as float64).
- `s1Ptr`: Raw pointer to s1 float64 parameters.
- `s2Ptr`: Raw pointer to s2 float64 parameters.
- `numStages`: Number of fused stages.
- `start`: Inclusive start index.
- `stop`: Exclusive end index.

Returns: Number of elements evaluated.

### `LazyArray`

```up
class LazyArray
```

Zero-allocation deferred expression pipeline fusing elementwise, broadcast, and reduction stages into one loop.

Fields:
- `base: NdArray`
- `stages: List<LazyStage>`
- `workers: int`

### `LazyArray.init`

```up
func LazyArray.init(base: NdArray, stages: List<LazyStage>, workers: int) -> LazyArray
```

Initialize a LazyArray wrapping a contiguous source NdArray, stage list, and worker count.

Parameters:
- `base`: Source NdArray.
- `stages`: Sequence of fused LazyStage descriptors.
- `workers`: Number of upflow workers (1 for single-threaded).

### `LazyArray.pushStage`

```up
func LazyArray.pushStage(st: LazyStage) -> LazyArray
```

Internal helper appending a new stage and returning a new LazyArray.

Parameters:
- `st`: LazyStage to append.

Returns: Extended LazyArray.

### `LazyArray.parallel`

```up
func LazyArray.parallel(workers: int = 4) -> LazyArray
```

Configure the upflow parallel worker count for fused evaluation.

Parameters:
- `workers`: Number of parallel upflow workers (default 4).

Returns: LazyArray configured for parallel execution.

### `LazyArray.add`

```up
func LazyArray.add(other: NdArray) -> LazyArray
```

Fuse elementwise addition with another NdArray (supports same-size, scalar, or trailing-row broadcast).

Parameters:
- `other`: Right NdArray operand.

Returns: Extended LazyArray.

### `LazyArray.sub`

```up
func LazyArray.sub(other: NdArray) -> LazyArray
```

Fuse elementwise subtraction with another NdArray.

Parameters:
- `other`: Right NdArray operand.

Returns: Extended LazyArray.

### `LazyArray.mul`

```up
func LazyArray.mul(other: NdArray) -> LazyArray
```

Fuse elementwise multiplication with another NdArray.

Parameters:
- `other`: Right NdArray operand.

Returns: Extended LazyArray.

### `LazyArray.div`

```up
func LazyArray.div(other: NdArray) -> LazyArray
```

Fuse elementwise division by another NdArray.

Parameters:
- `other`: Divisor NdArray operand.

Returns: Extended LazyArray.

### `LazyArray.addScalar`

```up
func LazyArray.addScalar(s: float) -> LazyArray
```

Fuse scalar addition x + s.

Parameters:
- `s`: Scalar addend.

Returns: Extended LazyArray.

### `LazyArray.subScalar`

```up
func LazyArray.subScalar(s: float) -> LazyArray
```

Fuse scalar subtraction x - s.

Parameters:
- `s`: Scalar subtrahend.

Returns: Extended LazyArray.

### `LazyArray.mulScalar`

```up
func LazyArray.mulScalar(s: float) -> LazyArray
```

Fuse scalar multiplication x * s.

Parameters:
- `s`: Scalar multiplier.

Returns: Extended LazyArray.

### `LazyArray.scale`

```up
func LazyArray.scale(s: float) -> LazyArray
```

Fluent scalar scaling alias matching NdArray.scale(s).

Parameters:
- `s`: Scalar multiplier.

Returns: Extended LazyArray.

### `LazyArray.divScalar`

```up
func LazyArray.divScalar(s: float) -> LazyArray
```

Fuse scalar division x / s.

Parameters:
- `s`: Scalar divisor.

Returns: Extended LazyArray.

### `LazyArray.powScalar`

```up
func LazyArray.powScalar(p: float) -> LazyArray
```

Fuse scalar power pow(x, p).

Parameters:
- `p`: Scalar exponent.

Returns: Extended LazyArray.

### `LazyArray.clip`

```up
func LazyArray.clip(lo: float, hi: float) -> LazyArray
```

Fuse clamping to [lo, hi].

Parameters:
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.

Returns: Extended LazyArray.

### `LazyArray.relu`

```up
func LazyArray.relu() -> LazyArray
```

Fuse ReLU activation max(0.0, x).

Returns: Extended LazyArray.

### `LazyArray.abs`

```up
func LazyArray.abs() -> LazyArray
```

Fuse elementwise absolute value |x|.

Returns: Extended LazyArray.

### `LazyArray.neg`

```up
func LazyArray.neg() -> LazyArray
```

Fuse unary negation -x.

Returns: Extended LazyArray.

### `LazyArray.exp`

```up
func LazyArray.exp() -> LazyArray
```

Fuse exponential exp(x).

Returns: Extended LazyArray.

### `LazyArray.log`

```up
func LazyArray.log() -> LazyArray
```

Fuse natural logarithm log(x).

Returns: Extended LazyArray.

### `LazyArray.sqrt`

```up
func LazyArray.sqrt() -> LazyArray
```

Fuse square root sqrt(x).

Returns: Extended LazyArray.

### `LazyArray.sin`

```up
func LazyArray.sin() -> LazyArray
```

Fuse sine sin(x).

Returns: Extended LazyArray.

### `LazyArray.cos`

```up
func LazyArray.cos() -> LazyArray
```

Fuse cosine cos(x).

Returns: Extended LazyArray.

### `LazyArray.tanh`

```up
func LazyArray.tanh() -> LazyArray
```

Fuse hyperbolic tangent tanh(x).

Returns: Extended LazyArray.

### `LazyArray.sigmoid`

```up
func LazyArray.sigmoid() -> LazyArray
```

Fuse logistic sigmoid 1 / (1 + exp(-x)).

Returns: Extended LazyArray.

### `LazyArray.map`

```up
func LazyArray.map(f: (float) -> float) -> LazyArray
```

Fuse an arbitrary trailing block lambda (float) -> float into the single evaluation loop.

Parameters:
- `f`: Element transform lambda.

Returns: Extended LazyArray.

### `LazyArray.evalAt`

```up
func LazyArray.evalAt(i: int) -> float
```

Evaluate a single element at flat index i through every fused stage without allocations.

Parameters:
- `i`: Flat element index.

Returns: Final fused float64 value at index i.

### `LazyArray.eval`

```up
func LazyArray.eval() -> NdArray
```

Materialize the fused pipeline into a single NdArray with zero intermediate allocations. Uses upflow parallel chunk evaluation when workers > 1 and all stages are pure scalar/unary ops.

Returns: Materialized NdArray.

### `LazyArray.evalInto`

```up
func LazyArray.evalInto(out: NdArray) -> nil
```

Materialize the fused pipeline directly into a pre-allocated contiguous NdArray with zero heap allocations. Uses 16-wide <4 x double> SIMD kernels when the pipeline fuses into affine + optional binary add + optional clip/relu.

Parameters:
- `out`: Pre-allocated contiguous NdArray whose size equals this.base.size.

### `LazyArray.toNdArray`

```up
func LazyArray.toNdArray() -> NdArray
```

Alias for eval(), materializing the fused pipeline into an NdArray.

Returns: Materialized NdArray.

### `LazyArray.sum`

```up
func LazyArray.sum() -> float
```

Compute the sum of the fused pipeline in a single loop with zero NdArray allocations. Algebraically fuses consecutive affine scalar stages, merges clip+relu into a single branchless clamp, and uses 4 way unrolled loops for both pure and binary-operand pipelines. Automatically parallelizes across upflow workers when .parallel(workers) is configured.

Returns: Scalar sum.

### `LazyArray.mean`

```up
func LazyArray.mean() -> float
```

Compute the arithmetic mean of the fused pipeline with zero NdArray allocations.

Returns: Scalar mean.

### `LazyArray.var`

```up
func LazyArray.var(ddof: int = 0) -> float
```

Compute the variance of the fused pipeline with zero intermediate NdArray allocations.

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Scalar variance.

### `LazyArray.std`

```up
func LazyArray.std(ddof: int = 0) -> float
```

Compute the standard deviation of the fused pipeline with zero intermediate NdArray allocations.

Parameters:
- `ddof`: Delta degrees of freedom (default 0).

Returns: Scalar standard deviation.

### `LazyArray.min`

```up
func LazyArray.min() -> float
```

Compute the minimum value of the fused pipeline with zero NdArray allocations.

Returns: Minimum scalar value.

### `LazyArray.max`

```up
func LazyArray.max() -> float
```

Compute the maximum value of the fused pipeline with zero NdArray allocations.

Returns: Maximum scalar value.

### `LazyArray.norm`

```up
func LazyArray.norm() -> float
```

Compute the Euclidean L2 norm of the fused pipeline with zero NdArray allocations.

Returns: Scalar L2 norm.

### `LazyArray.dot`

```up
func LazyArray.dot(other: NdArray) -> float
```

Compute the dot product of the fused pipeline with another NdArray with zero intermediate allocations.

Parameters:
- `other`: Right NdArray matching base.size.

Returns: Scalar dot product.

### `NdArray.lazy`

```up
func NdArray.lazy() -> LazyArray
```

Enter a zero-allocation fused lazy expression pipeline on this NdArray.

Returns: LazyArray wrapping this NdArray.

```up
res = [1.0, -2.0, 3.0].toNdArray().lazy().mulScalar(2.0).clip(-1.0, 5.0).relu().eval()
```

### `ParallelArray`

```up
class ParallelArray
```

Parallel execution handle on an NdArray powered by upflow OS-threaded workers.

Fields:
- `arr: NdArray`
- `workers: int`

### `ParallelArray.init`

```up
func ParallelArray.init(arr: NdArray, workers: int) -> ParallelArray
```

Initialize a ParallelArray handle with target array and worker count.

Parameters:
- `arr`: Source NdArray.
- `workers`: Number of upflow workers.

### `ParallelArray.lazy`

```up
func ParallelArray.lazy() -> LazyArray
```

Start a parallel zero-allocation LazyArray pipeline using this worker count.

Returns: LazyArray configured with this.workers.

### `ParallelArray.matmul`

```up
func ParallelArray.matmul(other: NdArray) -> NdArray
```

Perform multi-threaded 2D matrix multiplication across upflow workers.

Parameters:
- `other`: Right 2D matrix NdArray.

Returns: Product 2D NdArray.

### `ParallelArray.fftRows`

```up
func ParallelArray.fftRows() -> ComplexMat
```

Perform parallel row-wise 1D FFTs across a 2D signal batch via upflow workers.

Returns: ComplexMat of per-row spectra.

### `ParallelArray.sum`

```up
func ParallelArray.sum() -> float
```

Compute the total sum across parallel upflow worker chunks.

Returns: Scalar sum.

### `ParallelArray.mean`

```up
func ParallelArray.mean() -> float
```

Compute the arithmetic mean across parallel upflow worker chunks.

Returns: Scalar mean.

### `ParallelArray.scale`

```up
func ParallelArray.scale(s: float) -> NdArray
```

Scale all elements by scalar s in parallel across upflow workers.

Parameters:
- `s`: Scalar multiplier.

Returns: Scaled NdArray.

### `ParallelArray.relu`

```up
func ParallelArray.relu() -> NdArray
```

Apply ReLU activation in parallel across upflow workers.

Returns: Activated NdArray.

### `ParallelArray.add`

```up
func ParallelArray.add(other: NdArray) -> NdArray
```

Add 2 equal-size NdArrays elementwise in parallel across upflow workers.

Parameters:
- `other`: Right NdArray operand matching this.arr.size.

Returns: Sum NdArray.

### `ParallelArray.mul`

```up
func ParallelArray.mul(other: NdArray) -> NdArray
```

Multiply 2 equal-size NdArrays elementwise in parallel across upflow workers.

Parameters:
- `other`: Right NdArray operand matching this.arr.size.

Returns: Product NdArray.

### `ParallelArray.sub`

```up
func ParallelArray.sub(other: NdArray) -> NdArray
```

Subtract 2 equal-size NdArrays elementwise across parallel workers.

Parameters:
- `other`: Right NdArray operand matching this.arr.size.

Returns: Difference NdArray.

### `ParallelArray.norm`

```up
func ParallelArray.norm() -> float
```

Compute the Euclidean L2 norm across this parallel array.

Returns: Scalar L2 norm.

### `NdArray.parallel`

```up
func NdArray.parallel(workers: int = 4) -> ParallelArray
```

Enter an upflow multi-threaded parallel execution scope on this NdArray.

Parameters:
- `workers`: Number of parallel OS worker threads (default 4).

Returns: ParallelArray handle.

```up
c = ndEye(32).parallel(4).matmul(ndOnes([32, 32]))
```

<a id="stream"></a>
## Reactive Numeric Streams

Watch-style reactive numeric signals (WatchValue, WatchArray) and composable NumStream pipelines with rolling mean/std, EMA, z-score, and threshold alerts.

### `StreamCollector`

```up
class StreamCollector
```

Sink that collects emitted float64 values from a NumStream into a list or NdArray.

Fields:
- `values: List<float>`

### `StreamCollector.init`

```up
func StreamCollector.init() -> StreamCollector
```

Initialize an empty StreamCollector.

### `StreamCollector.count`

```up
func StreamCollector.count() -> int
```

Return the number of collected stream events.

Returns: Count of emitted values.

### `StreamCollector.toNdArray`

```up
func StreamCollector.toNdArray() -> NdArray
```

Convert collected stream values into a 1D NdArray.

Returns: 1D NdArray containing all collected samples.

### `NumStream`

```up
class NumStream
```

Composable reactive numeric stream supporting filter, map, rolling mean/std, EMA, z-score, and threshold detection.

### `NumStream.init`

```up
func NumStream.init() -> NumStream
```

Initialize a new NumStream with no attached listeners.

### `NumStream.emit`

```up
func NumStream.emit(v: float) -> nil
```

Push a new numeric sample into this stream, notifying all downstream subscribers synchronously.

Parameters:
- `v`: Incoming float64 sample.

### `NumStream.subscribe`

```up
func NumStream.subscribe(cb: (float) -> nil) -> NumStream
```

Subscribe a trailing block callback invoked on every emitted sample.

Parameters:
- `cb`: Subscriber callback (float) -> nil.

Returns: This NumStream for chaining.

### `NumStream.collect`

```up
func NumStream.collect() -> StreamCollector
```

Attach a StreamCollector sink to capture every emitted value.

Returns: StreamCollector receiving all future values from this stream.

### `NumStream.filter`

```up
func NumStream.filter(pred: (float) -> bool) -> NumStream
```

Derive a downstream NumStream that emits only values satisfying the predicate block.

Parameters:
- `pred`: Filter predicate (float) -> bool.

Returns: Filtered NumStream.

### `NumStream.map`

```up
func NumStream.map(f: (float) -> float) -> NumStream
```

Derive a downstream NumStream transforming each emitted value via a mapping block.

Parameters:
- `f`: Mapping transform (float) -> float.

Returns: Mapped NumStream.

### `NumStream.rollingMean`

```up
func NumStream.rollingMean(window: int) -> NumStream
```

Derive a downstream NumStream emitting the sliding-window arithmetic mean over the last window samples.

Parameters:
- `window`: Positive sliding window length.

Returns: Rolling-mean NumStream.

### `NumStream.rollingStd`

```up
func NumStream.rollingStd(window: int) -> NumStream
```

Derive a downstream NumStream emitting the sliding-window population standard deviation.

Parameters:
- `window`: Positive sliding window length.

Returns: Rolling-std NumStream.

### `NumStream.ema`

```up
func NumStream.ema(alpha: float) -> NumStream
```

Derive a downstream NumStream computing the Exponential Moving Average with smoothing factor alpha in (0, 1].

Parameters:
- `alpha`: Smoothing weight for the newest observation.

Returns: EMA NumStream.

### `NumStream.zscore`

```up
func NumStream.zscore(window: int) -> NumStream
```

Derive a downstream NumStream emitting the live rolling z-score (x - mean) / std over the trailing window.

Parameters:
- `window`: Positive sliding window length.

Returns: Rolling z-score NumStream (emits 0.0 when window std is 0).

### `NumStream.threshold`

```up
func NumStream.threshold(limit: float) -> NumStream
```

Derive a downstream NumStream emitting only samples whose magnitude exceeds limit (|x| > limit).

Parameters:
- `limit`: Non-negative threshold magnitude.

Returns: Threshold-alert NumStream.

### `WatchValue`

```up
class WatchValue
```

Reactive watched float64 signal mirroring up's watch / .stream() / .subscribe() pattern.

Fields:
- `val: float`
- `outStream: NumStream`

### `WatchValue.init`

```up
func WatchValue.init(initVal: float) -> WatchValue
```

Initialize a WatchValue with an initial numeric value.

Parameters:
- `initVal`: Initial float64 value.

### `WatchValue.get`

```up
func WatchValue.get() -> float
```

Read the current value of this watched signal.

Returns: Current float64 value.

### `WatchValue.set`

```up
func WatchValue.set(nextVal: float) -> WatchValue
```

Update the watched value, notify all subscribers and downstream .stream() pipelines, and return this WatchValue.

Parameters:
- `nextVal`: New float64 value.

Returns: This WatchValue for chaining.

### `WatchValue.feed`

```up
func WatchValue.feed(samples: NdArray) -> WatchValue
```

Push a sequence of values from an NdArray into this reactive signal in order and return this WatchValue.

Parameters:
- `samples`: NdArray of observations to feed through the reactive pipeline.

Returns: This WatchValue for chaining.

### `WatchValue.subscribe`

```up
func WatchValue.subscribe(cb: (float, float) -> nil) -> WatchValue
```

Subscribe to (oldVal, newVal) transitions on this watched signal and return this WatchValue.

Parameters:
- `cb`: Callback receiving (oldValue, newValue).

Returns: This WatchValue for chaining.

### `WatchValue.subscriberCount`

```up
func WatchValue.subscriberCount() -> int
```

Return the number of direct change subscribers attached to this watched signal.

Returns: Subscriber count.

### `WatchValue.unsubscribeAll`

```up
func WatchValue.unsubscribeAll() -> WatchValue
```

Remove all direct change subscribers from this watched signal and return this WatchValue.

Returns: This WatchValue for chaining.

### `WatchValue.stream`

```up
func WatchValue.stream() -> NumStream
```

Access the composable NumStream fed by every update to this watched signal.

Returns: Downstream NumStream.

### `watchValue`

```up
func watchValue(initVal: float = 0.0) -> WatchValue
```

Construct a new reactive watched float64 signal with the given initial value.

Parameters:
- `initVal`: Starting scalar value (default 0.0).

Returns: Initialized WatchValue signal.

```up
sensor = watchValue(0.0)
alerts = sensor.stream().ema(0.5).threshold(2.0).collect()
sensor.feed([1.0, 2.0, 5.0].toNdArray())
```

### `ArrayStream`

```up
class ArrayStream
```

Reactive stream emitting transformed NdArray frames.

### `ArrayStream.init`

```up
func ArrayStream.init() -> ArrayStream
```

Initialize an empty ArrayStream.

### `ArrayStream.emit`

```up
func ArrayStream.emit(frame: NdArray) -> nil
```

Emit an NdArray frame to all attached subscribers.

Parameters:
- `frame`: Incoming NdArray snapshot.

### `ArrayStream.map`

```up
func ArrayStream.map(f: (NdArray) -> NdArray) -> ArrayStream
```

Derive a downstream ArrayStream transforming each incoming NdArray frame.

Parameters:
- `f`: Frame transform (NdArray) -> NdArray.

Returns: Transformed ArrayStream.

### `ArrayStream.subscribe`

```up
func ArrayStream.subscribe(cb: (NdArray) -> nil) -> ArrayStream
```

Subscribe a callback invoked on every emitted NdArray frame.

Parameters:
- `cb`: Subscriber callback (NdArray) -> nil.

Returns: This ArrayStream.

### `WatchArray`

```up
class WatchArray
```

Reactive watched NdArray container emitting snapshots into an ArrayStream on every update.

Fields:
- `current: NdArray`
- `outStream: ArrayStream`

### `WatchArray.init`

```up
func WatchArray.init(initArr: NdArray) -> WatchArray
```

Initialize a WatchArray with an initial NdArray snapshot.

Parameters:
- `initArr`: Initial NdArray.

### `WatchArray.get`

```up
func WatchArray.get() -> NdArray
```

Return the latest NdArray snapshot.

Returns: Current NdArray.

### `WatchArray.set`

```up
func WatchArray.set(nextArr: NdArray) -> WatchArray
```

Replace the current NdArray snapshot, emit it downstream, and return this WatchArray for chaining.

Parameters:
- `nextArr`: Updated NdArray.

Returns: This WatchArray for chaining.

### `WatchArray.stream`

```up
func WatchArray.stream() -> ArrayStream
```

Access the composable ArrayStream fed by updates to this WatchArray.

Returns: Downstream ArrayStream.

### `watchArray`

```up
func watchArray(initArr: NdArray) -> WatchArray
```

Construct a new reactive WatchArray initialized with the given NdArray.

Parameters:
- `initArr`: Starting NdArray snapshot.

Returns: Initialized WatchArray.

<a id="device"></a>
## Hardware Device Acceleration and @device Annotations

Zero-error @device("...") annotation dispatch (MPS, GPU/CUDA, ROCm, TPU, NPU, Accelerate AMX/vDSP, BLAS, SIMD, CPU) with runtime capability probing and fluent DeviceArray execution.

### `extMtlCreateSystemDefaultDevice`

```up
func extMtlCreateSystemDefaultDevice() -> Ptr
```

External macOS Metal default GPU device constructor (MTLCreateSystemDefaultDevice).

### `extMpsSupportsDevice`

```up
func extMpsSupportsDevice(dev: Ptr) -> int8
```

External macOS Metal Performance Shaders capability check (MPSSupportsMTLDevice).

### `extCfRelease`

```up
func extCfRelease(obj: Ptr) -> nil
```

External macOS CoreFoundation object release (CFRelease) to guarantee zero leaks after Metal probing.

### `extCudaGetDeviceCount`

```up
func extCudaGetDeviceCount(countPtr: Ptr) -> int32
```

External NVIDIA CUDA runtime device count query (cudaGetDeviceCount).

### `extCudaMalloc`

```up
func extCudaMalloc(devPtrPtr: Ptr, bytes: int64) -> int32
```

External NVIDIA CUDA runtime device allocation (cudaMalloc).

### `extCudaMemcpy`

```up
func extCudaMemcpy(dst: Ptr, src: Ptr, bytes: int64, kind: int32) -> int32
```

External NVIDIA CUDA runtime host/device memory transfer (cudaMemcpy).

### `extCudaFree`

```up
func extCudaFree(devPtr: Ptr) -> int32
```

External NVIDIA CUDA runtime device deallocation (cudaFree).

### `extCuInit`

```up
func extCuInit(flags: int32) -> int32
```

External NVIDIA CUDA driver API initialization (cuInit).

### `extCuDeviceGetCount`

```up
func extCuDeviceGetCount(countPtr: Ptr) -> int32
```

External NVIDIA CUDA driver API device count query (cuDeviceGetCount).

### `extCublasCreate`

```up
func extCublasCreate(handlePtr: Ptr) -> int32
```

External NVIDIA cuBLAS handle creation (cublasCreate_v2).

### `extCublasDestroy`

```up
func extCublasDestroy(handle: Ptr) -> int32
```

External NVIDIA cuBLAS handle destruction (cublasDestroy_v2).

### `extCublasDgemm`

```up
func extCublasDgemm(handle: Ptr, ta: int32, tb: int32, m: int32, n: int32, k: int32, alpha: Ptr, a: Ptr, lda: int32, b: Ptr, ldb: int32, beta: Ptr, cBuf: Ptr, ldc: int32) -> int32
```

External NVIDIA cuBLAS double-precision GEMM (cublasDgemm_v2).

### `extAccelSgemm`

```up
func extAccelSgemm(order: int32, ta: int32, tb: int32, m: int32, n: int32, k: int32, alpha: float32, a: Ptr, lda: int32, b: Ptr, ldb: int32, beta: float32, cBuf: Ptr, ldc: int32) -> nil
```

External Apple Accelerate single-precision GEMM (cblas_sgemm) for AMX FP32 acceleration.

### `extVdspSumD`

```up
func extVdspSumD(a: Ptr, stride: int64, out: Ptr, n: int64) -> nil
```

External Apple Accelerate double-precision vector sum (vDSP_sveD).

### `extVdspDotD`

```up
func extVdspDotD(a: Ptr, sa: int64, b: Ptr, sb: int64, out: Ptr, n: int64) -> nil
```

External Apple Accelerate double-precision dot product (vDSP_dotprD).

### `extVdspAbsD`

```up
func extVdspAbsD(a: Ptr, sa: int64, out: Ptr, so: int64, n: int64) -> nil
```

External Apple Accelerate double-precision elementwise absolute value (vDSP_vabsD).

### `extVdspClipD`

```up
func extVdspClipD(a: Ptr, sa: int64, loPtr: Ptr, hiPtr: Ptr, out: Ptr, so: int64, n: int64) -> nil
```

External Apple Accelerate double-precision elementwise clamp (vDSP_vclipD).

### `DeviceSpec`

```up
class DeviceSpec
```

Parsed metadata from a @device("...") compile-time annotation discovered via reflect.

Fields:
- `target: str`
- `kind: str`
- `device: str`
- `fallback: str`
- `precision: str`

### `DeviceSpec.init`

```up
func DeviceSpec.init(target: str, kind: str, device: str, fallback: str = "", precision: str = "fp64") -> DeviceSpec
```

Construct a DeviceSpec describing an annotated function, method, or class.

Parameters:
- `target`: Annotated symbol name (e.g. "myKernel" or "Runner.step").
- `kind`: Declaration kind ("func", "method", or "class").
- `device`: Requested hardware device string (e.g. "mps", "gpu", "cuda", "tpu", "npu", "simd", "cpu", "auto").
- `fallback`: Optional fallback device override.
- `precision`: Numeric precision hint ("fp64" or "fp32").

### `DeviceInfo`

```up
class DeviceInfo
```

Snapshot of detected hardware acceleration backends and resolved execution target.

Fields:
- `requested: str`
- `resolved: str`
- `blasBackend: str`
- `simdLanes: int`
- `hasMps: bool`
- `hasAccelerate: bool`
- `hasCuda: bool`
- `hasRocm: bool`
- `hasTpu: bool`
- `hasNpu: bool`

### `DeviceInfo.init`

```up
func DeviceInfo.init(requested: str, resolved: str, blasName: str, simdLanes: int, hasMps: bool, hasAccelerate: bool, hasCuda: bool, hasRocm: bool, hasTpu: bool, hasNpu: bool) -> DeviceInfo
```

Construct a DeviceInfo capability report.

Parameters:
- `requested`: Normalized requested device name.
- `resolved`: Concrete available backend selected for execution.
- `blasName`: Active BLAS backend string ("cblas", "cblas64", or "pure-up").
- `simdLanes`: Number of FP64 SIMD lanes per vector register.
- `hasMps`: True when Apple Metal Performance Shaders GPU support is detected.
- `hasAccelerate`: True when Apple Accelerate AMX/vDSP is detected.
- `hasCuda`: True when an NVIDIA CUDA GPU runtime is detected.
- `hasRocm`: True when an AMD ROCm/rocBLAS runtime is detected.
- `hasTpu`: True when a Cloud TPU/PJRT runtime is detected.
- `hasNpu`: True when an NPU runtime (CoreML ANE, OpenVINO, QNN, DirectML, ONNX Runtime) is detected.

### `DeviceInfo.toStr`

```up
func DeviceInfo.toStr() -> str
```

Format a concise single-line summary of the active device resolution.

Returns: Human-readable summary string.

### `DeviceContext`

```up
class DeviceContext
```

Mutable execution payload passed to @device("...") annotated functions via deviceRun.

Fields:
- `a: NdArray`
- `b: NdArray`
- `out: NdArray`
- `scalar: float`
- `requested: str`
- `resolved: str`
- `precision: str`
- `tag: str`

### `DeviceContext.init`

```up
func DeviceContext.init(a: NdArray = ndZeros([0]), b: NdArray = ndZeros([0])) -> DeviceContext
```

Create a DeviceContext carrying optional input operands a and b.

Parameters:
- `a`: Primary input NdArray (defaults to empty [0] array).
- `b`: Secondary input NdArray (defaults to empty [0] array).

### `DeviceContext.matmul`

```up
func DeviceContext.matmul() -> NdArray
```

Multiply ctx.a * ctx.b on the context's active device and store into ctx.out.

Returns: Product NdArray.

### `DeviceContext.add`

```up
func DeviceContext.add() -> NdArray
```

Add ctx.a + ctx.b and store into ctx.out.

Returns: Sum NdArray.

### `DeviceContext.dot`

```up
func DeviceContext.dot() -> float
```

Compute dot product of ctx.a and ctx.b using the context's resolved backend and store in ctx.scalar.

Returns: Scalar dot product.

### `DeviceContext.sum`

```up
func DeviceContext.sum() -> float
```

Sum all elements of ctx.a using the context's resolved backend and store in ctx.scalar.

Returns: Scalar sum.

### `DeviceContext.abs`

```up
func DeviceContext.abs() -> NdArray
```

Compute elementwise absolute value of ctx.a on the context's resolved backend and store in ctx.out.

Returns: Non-negative NdArray.

### `DeviceContext.clip`

```up
func DeviceContext.clip(lo: float, hi: float) -> NdArray
```

Clamp elements of ctx.a to [lo, hi] on the context's resolved backend and store in ctx.out.

Parameters:
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.

Returns: Clamped NdArray.

### `deviceNormalize`

```up
func deviceNormalize(name: str) -> str
```

Normalize a user-provided device name or alias into a canonical lowercase identifier. Recognizes auto, cpu, simd, blas, accelerate/amx, mps/metal, cuda, rocm/hip, gpu, tpu, and npu/ane. Unknown strings normalize safely to "auto" so execution never fails.

Parameters:
- `name`: Device identifier string (case-insensitive, supports "cuda:0" / "mps:0" suffixes).

Returns: Canonical device identifier string.

### `deviceToCode`

```up
func deviceToCode(canonical: str) -> int
```

Map a canonical device string to an internal integer slot code.

Parameters:
- `canonical`: Normalized device string.

Returns: Integer code in 0..10.

### `deviceFromCode`

```up
func deviceFromCode(code: int) -> str
```

Map an internal integer slot code back to a canonical device string.

Parameters:
- `code`: Integer code in 0..10.

Returns: Canonical device string.

### `deviceHasAccelerate`

```up
func deviceHasAccelerate() -> bool
```

Probe and cache availability of Apple Accelerate (AMX cblas_sgemm and vDSP) at runtime.

Returns: True when Apple Accelerate framework is available on this host.

### `deviceHasMps`

```up
func deviceHasMps() -> bool
```

Probe and cache availability of Apple Metal Performance Shaders (MPS) GPU hardware at runtime.

Returns: True when a Metal GPU supporting MPS is active on this host.

### `deviceHasCuda`

```up
func deviceHasCuda() -> bool
```

Probe and cache availability of an NVIDIA CUDA GPU via CUDA Runtime or Driver API (nvcuda / libcuda).

Returns: True when CUDA runtime or NVIDIA driver reports at least one active CUDA device.

### `deviceHasCublas`

```up
func deviceHasCublas() -> bool
```

Probe and cache availability of NVIDIA cuBLAS GPU GEMM (cublasDgemm_v2 + CUDA runtime memory APIs).

Returns: True when cuBLAS GPU matrix multiplication can be invoked on this host.

### `deviceHasRocm`

```up
func deviceHasRocm() -> bool
```

Probe and cache availability of an AMD ROCm/rocBLAS runtime.

Returns: True when librocblas or libhipblas is present on this host.

### `deviceHasTpu`

```up
func deviceHasTpu() -> bool
```

Probe and cache availability of a Cloud TPU / PJRT runtime.

Returns: True when libtpu or PJRT TPU environment is detected.

### `deviceHasNpu`

```up
func deviceHasNpu() -> bool
```

Probe and cache availability of an NPU runtime (Apple CoreML ANE, OpenVINO, Qualcomm QNN, DirectML, or ONNX Runtime).

Returns: True when a supported NPU runtime library is present on this host.

### `deviceReset`

```up
func deviceReset() -> nil
```

Reset cached hardware device probe results, active device selection, and any cached GPU cuBLAS handle.

### `deviceAvailable`

```up
func deviceAvailable(name: str) -> bool
```

Return true if the requested hardware device backend is natively available on this host.

Parameters:
- `name`: Device name or alias ("cpu", "simd", "blas", "accelerate", "mps", "cuda", "rocm", "gpu", "tpu", "npu", "auto").

Returns: True when the named backend is available without fallback.

### `deviceResolve`

```up
func deviceResolve(name: str, fallback: str = "") -> str
```

Resolve a requested device name (and optional fallback) to the fastest concrete backend available on this machine. Never throws on missing hardware: e.g. requesting "mps", "cuda", "tpu", or "npu" on a CPU-only machine gracefully resolves to "accelerate", "blas", or "simd".

Parameters:
- `name`: Requested device name or alias.
- `fallback`: Optional preferred fallback device if name is unavailable.

Returns: Concrete available backend identifier ("mps", "cuda", "rocm", "accelerate", "blas", "simd", or "cpu").

### `deviceList`

```up
func deviceList() -> List<str>
```

Return the list of hardware acceleration backends natively available on this host.

Returns: List of available device identifiers in priority order.

### `deviceSet`

```up
func deviceSet(name: str) -> str
```

Set the active process-wide target device and return the resolved backend identifier.

Parameters:
- `name`: Requested device name (e.g. "mps", "gpu", "simd", "cpu", "auto").

Returns: Concrete resolved backend identifier.

### `deviceCurrent`

```up
func deviceCurrent() -> str
```

Return the currently active requested device name (defaults to "auto").

Returns: Canonical active device identifier.

### `deviceInfo`

```up
func deviceInfo(name: str = "") -> DeviceInfo
```

Inspect full hardware acceleration capabilities and resolved backend for an optional target device.

Parameters:
- `name`: Optional target device name (defaults to the current active device).

Returns: DeviceInfo snapshot.

### `deviceAnnotations`

```up
func deviceAnnotations() -> List<DeviceSpec>
```

Parse all @device("...") annotations in the compiled program using up runtime reflection. Supports positional device argument plus optional named arguments fallback="..." and precision="fp32"|"fp64".

Returns: List of DeviceSpec entries discovered in the current binary.

### `deviceForTarget`

```up
func deviceForTarget(target: str) -> DeviceSpec
```

Look up the @device("...") specification attached to a named function, method, or class. Returns a default "auto" DeviceSpec if the target has no @device annotation.

Parameters:
- `target`: Symbol name (e.g. "myKernel" or "MyClass.run").

Returns: Matching DeviceSpec or default auto spec.

### `deviceRun`

```up
func deviceRun(target: str, ctx: DeviceContext) -> bool
```

Invoke a @device("...") annotated function or method with automatic device scoping and zero-error fallback. Reads @device(dev, fallback = ..., precision = ...) via reflect, resolves the fastest available backend, sets the active device scope, invokes target(ctx) via reflect.invoke, and restores the prior device.

Parameters:
- `target`: Annotated function name or "ClassName.methodName" taking one DeviceContext parameter.
- `ctx`: DeviceContext carrying inputs and receiving outputs.

Returns: True when target was found and invoked, false if no callable target matched.

### `deviceMatmul`

```up
func deviceMatmul(a: NdArray, b: NdArray, device: str = "", precision: str = "fp64") -> NdArray
```

Execute matrix multiplication A * B on a specific target device with optional FP32 AMX acceleration and zero-error fallback. Honors explicit "simd"/"cpu" requests (running pure-up BLIS 4x8 SIMD microkernels without external BLAS) and dispatches "mps"/"accelerate"/"gpu"/"cuda"/"tpu"/"npu"/"blas"/"auto" to the fastest native backend.

Parameters:
- `a`: Left 2D matrix [m, k].
- `b`: Right 2D matrix [k, n].
- `device`: Optional requested device (defaults to deviceCurrent()).
- `precision`: Precision hint ("fp64" exact default, or "fp32" for Apple AMX cblas_sgemm fast path).

Returns: Product 2D NdArray [m, n].

### `deviceAbs`

```up
func deviceAbs(a: NdArray, device: str = "") -> NdArray
```

Compute elementwise absolute value |x| using the requested hardware backend (Apple vDSP_vabsD or accel_simd).

Parameters:
- `a`: Input NdArray.
- `device`: Optional target device (defaults to deviceCurrent()).

Returns: Non-negative NdArray.

### `deviceClip`

```up
func deviceClip(a: NdArray, lo: float, hi: float, device: str = "") -> NdArray
```

Clamp every element into [lo, hi] using the requested hardware backend (Apple vDSP_vclipD or accel_simd).

Parameters:
- `a`: Input NdArray.
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.
- `device`: Optional target device (defaults to deviceCurrent()).

Returns: Clamped NdArray.

### `deviceDot`

```up
func deviceDot(a: NdArray, b: NdArray, device: str = "") -> float
```

Compute inner product sum(a_i * b_i) using the requested hardware backend (Apple vDSP, CBLAS, or accel_simd).

Parameters:
- `a`: First input NdArray.
- `b`: Second input NdArray.
- `device`: Optional target device (defaults to deviceCurrent()).

Returns: Scalar inner product.

### `deviceSum`

```up
func deviceSum(a: NdArray, device: str = "") -> float
```

Compute sum of all elements using the requested hardware backend (Apple vDSP or accel_simd).

Parameters:
- `a`: Input NdArray.
- `device`: Optional target device (defaults to deviceCurrent()).

Returns: Scalar sum.

### `DeviceArray`

```up
class DeviceArray
```

Fluent device-bound NdArray wrapper dispatching matrix and vector operations onto a requested hardware target.

Fields:
- `arr: NdArray`
- `requestedDevice: str`
- `resolvedBackend: str`
- `precision: str`

### `DeviceArray.init`

```up
func DeviceArray.init(arr: NdArray, device: str = "", precision: str = "fp64") -> DeviceArray
```

Bind an NdArray to a target hardware device with automatic fallback.

Parameters:
- `arr`: Underlying NdArray.
- `device`: Target device name (e.g. "mps", "gpu", "cuda", "tpu", "npu", "simd", "cpu", "auto").
- `precision`: Precision hint ("fp64" default or "fp32").

### `DeviceArray.requested`

```up
func DeviceArray.requested() -> str
```

Return the normalized requested device name.

Returns: Requested device string.

### `DeviceArray.backend`

```up
func DeviceArray.backend() -> str
```

Return the concrete available backend selected for execution.

Returns: Resolved backend string.

### `DeviceArray.toCpu`

```up
func DeviceArray.toCpu() -> NdArray
```

Return the underlying host NdArray.

Returns: Underlying NdArray.

### `DeviceArray.matmul`

```up
func DeviceArray.matmul(other: NdArray) -> DeviceArray
```

Multiply this array by other on the bound device.

Parameters:
- `other`: Right-hand NdArray operand.

Returns: New DeviceArray holding the product.

### `DeviceArray.add`

```up
func DeviceArray.add(other: NdArray) -> DeviceArray
```

Add other elementwise and keep the result bound to the same device.

Parameters:
- `other`: Right-hand NdArray operand.

Returns: New DeviceArray holding the sum.

### `DeviceArray.sub`

```up
func DeviceArray.sub(other: NdArray) -> DeviceArray
```

Subtract other elementwise and keep the result bound to the same device.

Parameters:
- `other`: Right-hand NdArray operand.

Returns: New DeviceArray holding the difference.

### `DeviceArray.mul`

```up
func DeviceArray.mul(other: NdArray) -> DeviceArray
```

Multiply by other elementwise and keep the result bound to the same device.

Parameters:
- `other`: Right-hand NdArray operand.

Returns: New DeviceArray holding the elementwise product.

### `DeviceArray.relu`

```up
func DeviceArray.relu() -> DeviceArray
```

Apply elementwise ReLU max(0, x) and keep the result bound to the same device.

Returns: New DeviceArray after ReLU.

### `DeviceArray.abs`

```up
func DeviceArray.abs() -> DeviceArray
```

Compute elementwise absolute value |x| on the bound device (uses Apple vDSP_vabsD on macOS).

Returns: New DeviceArray holding absolute values.

### `DeviceArray.clip`

```up
func DeviceArray.clip(lo: float, hi: float) -> DeviceArray
```

Clamp elements into [lo, hi] on the bound device (uses Apple vDSP_vclipD on macOS).

Parameters:
- `lo`: Minimum allowed value.
- `hi`: Maximum allowed value.

Returns: New DeviceArray holding clamped values.

### `DeviceArray.dot`

```up
func DeviceArray.dot(other: NdArray) -> float
```

Compute dot product with other on the bound device.

Parameters:
- `other`: Right-hand NdArray operand.

Returns: Scalar inner product.

### `DeviceArray.sum`

```up
func DeviceArray.sum() -> float
```

Compute sum reduction of all elements on the bound device.

Returns: Scalar sum.

### `DeviceArray.scale`

```up
func DeviceArray.scale(s: float) -> DeviceArray
```

Scale all elements by scalar s while keeping the result bound to this device.

Parameters:
- `s`: Scalar multiplier.

Returns: Scaled DeviceArray.

### `DeviceArray.addScalar`

```up
func DeviceArray.addScalar(s: float) -> DeviceArray
```

Add scalar s to all elements while keeping the result bound to this device.

Parameters:
- `s`: Scalar addend.

Returns: Shifted DeviceArray.

### `DeviceArray.neg`

```up
func DeviceArray.neg() -> DeviceArray
```

Negate all elements while keeping the result bound to this device.

Returns: Negated DeviceArray.

### `DeviceArray.transpose`

```up
func DeviceArray.transpose() -> DeviceArray
```

Transpose the underlying array while keeping it bound to this device.

Returns: Transposed DeviceArray.

### `DeviceArray.reshape`

```up
func DeviceArray.reshape(newShape: List<int>) -> DeviceArray
```

Reshape the underlying array while keeping it bound to this device.

Parameters:
- `newShape`: Target shape list.

Returns: Reshaped DeviceArray.

### `DeviceArray.mean`

```up
func DeviceArray.mean() -> float
```

Compute arithmetic mean of all elements on the bound device.

Returns: Scalar mean.

### `DeviceArray.norm`

```up
func DeviceArray.norm() -> float
```

Compute Euclidean L2 norm on the bound device.

Returns: Scalar L2 norm.

### `NdArray.onDevice`

```up
func NdArray.onDevice(device: str = "", precision: str = "fp64") -> DeviceArray
```

Bind an NdArray to a target hardware device ("mps", "gpu", "cuda", "tpu", "npu", "simd", "cpu", "auto") with zero-error fallback.

Parameters:
- `device`: Target device string (defaults to active deviceCurrent()).
- `precision`: Precision hint ("fp64" default or "fp32").

Returns: DeviceArray executing operations on the resolved hardware backend.

```up
res = ndEye(4).onDevice("mps").matmul(ndOnes([4, 4])).toCpu()
```

### `NdArray.toDevice`

```up
func NdArray.toDevice(device: str = "", precision: str = "fp64") -> DeviceArray
```

Alias for NdArray.onDevice matching PyTorch-style .toDevice("mps") ergonomics.

Parameters:
- `device`: Target device string (defaults to active deviceCurrent()).
- `precision`: Precision hint ("fp64" default or "fp32").

Returns: DeviceArray bound to the resolved hardware backend.

```up
res = ndEye(4).toDevice("gpu").matmul(ndOnes([4, 4])).toCpu()
```
