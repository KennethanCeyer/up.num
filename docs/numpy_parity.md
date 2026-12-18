# NumPy 1:1 Parity Matrix & `up`-Native Architecture

`up.num` combines **systematic 1:1 NumPy API parity** (`numpy`, `numpy.linalg`, `numpy.fft`, `numpy.random.Generator`, `numpy.polynomial`, `.npy`/`.npz` I/O) with **`up`'s unique language strengths**: receiver extensions, fluent chaining with named/default arguments & trailing block lambdas, `upflow` OS-threaded parallelism, zero-allocation `.lazy()` kernel fusion, and reactive numeric streams.

---

## 5 `up`-Native Pillars

| Pillar | Primary API | Example |
| --- | --- | --- |
| **1. Type Receiver Extensions** | `func [float].toNdArray()`, `func [[float]].toNdArray()`, `func [int].toNdArray()`, `NdArray.*`, `ComplexVec.*`, `CsrMatrix.*` | `[[4.0, 1.0], [1.0, 3.0]].toNdArray().solve([5.0, 4.0].toNdArray())` |
| **2. Fluent Chaining, Default/Named Args, Block Lambdas & `freeze`** | `.sub(...)`, `.div(...)`, `.clip(...)`, `.sumAxis(axis = 1, keepdims = true)`, `.std(ddof = 1)`, `.map { ... }`, `.filter { ... }`, `.frozen()` | `x.subScalar(mu).divScalar(sd).clip(-3.0, 3.0).relu().map { it * 2.0 }` |
| **3. `upflow` Multi-Threaded Parallelism** | `.parallel(workers)` (`.matmul`, `.fftRows`, `.sum`, `.mean`, `.scale`, `.relu`, `.add`, `.mul`), `rng.normalParallel` / `uniformParallel` | `a.parallel(4).matmul(b)`, `sig.parallel(4).fftRows()` |
| **4. Zero-Allocation `.lazy()` Kernel Fusion** | `a.lazy()...eval()` / `.sum()` / `.mean()` / `.norm()` / `.dot(b)` / `.parallel(workers)` | `x.lazy().parallel(4).mulScalar(1.75).addScalar(-0.4).clip(-2.5, 2.5).relu().sum()` |
| **5. Reactive Numeric Streams** | `watchValue(init)`, `watchArray(init)`, `.stream().filter { ... }.map { ... }.rollingMean(w).ema(a).zscore(w).threshold(t).subscribe { ... }` | `sensor.stream().ema(0.5).threshold(2.0).subscribe { v => print(v) }` |

---

## 1:1 NumPy Reference Parity Matrix

### 1. Array Creation, Manipulation & N-D Indexing (`src/ndarray.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.array(list)` / `np.asarray` | `[1.0, 2.0].toNdArray()`, `[[1.0, 2.0]].toNdArray()`, `[1, 2].toNdArray()`, `ndVec`, `ndMat`, `ndFrom2D` | Parity |
| `np.zeros`, `np.ones`, `np.full` | `ndZeros`, `ndOnes`, `ndFull` | Parity |
| `np.zeros_like`, `np.ones_like`, `np.full_like` | `ndZerosLike`, `ndOnesLike`, `ndFullLike` | Parity |
| `np.arange`, `np.linspace`, `np.logspace` | `ndArange`, `ndLinspace`, `ndLogspace` | Parity |
| `np.eye`, `np.identity`, `np.diag` | `ndEye`, `ndIdentity`, `ndDiag`, `a.diag()` | Parity |
| `np.tri`, `np.tril`, `np.triu` | `ndTri`, `ndTril`, `ndTriu`, `a.tril(k)`, `a.triu(k)` | Parity |
| `np.meshgrid`, `np.mgrid` | `ndMeshgrid`, `ndMgrid` (`Meshgrid2D`) | Parity |
| `a[start:stop:step]` (N-D + negative) | `a.sliceAxis(axis, start, stop, step)`, `a.sliceND(starts, stops, steps)` | Parity |
| `np.reshape`, `np.ravel` / `flatten` | `a.reshape`, `a.flatten` | Parity |
| `np.transpose`, `np.swapaxes`, `np.moveaxis` | `a.transpose`, `a.transpose2D`, `a.permute`, `a.swapaxes`, `a.moveaxis` | Parity |
| `np.expand_dims`, `np.squeeze(axis=...)` | `a.expandDims(axis)`, `a.squeeze()`, `a.squeezeAxis(axis)` | Parity |
| `np.concatenate`, `np.stack`, `np.vstack`, `np.hstack`, `np.dstack`, `np.column_stack` | `ndConcat`, `ndStack`, `ndVstack`, `ndHstack`, `ndDstack`, `ndColumnStack` | Parity |
| `np.split`, `np.array_split`, `np.hsplit`, `np.vsplit` | `ndSplit`, `ndArraySplit`, `ndHsplit`, `ndVsplit` | Parity |
| `np.repeat`, `np.tile` (N-D) | `ndRepeat`, `a.repeatElements`, `ndTileND`, `a.tileND` | Parity |
| `np.roll`, `np.flip`, `np.rot90` | `a.roll(shift, axis)`, `a.flip(axis)`, `a.rot90(k)` | Parity |
| `np.broadcast_to`, `np.broadcast_arrays` | `ndBroadcastTo`, `ndBroadcastArrays` | Parity |
| `np.pad` (`constant`/`edge`/`reflect`/`symmetric`) | `ndPadMode`, `a.pad(before, after, mode, val)`, `ndPad2D` | Parity |
| `np.nonzero`, `np.argwhere`, `np.flatnonzero` | `ndNonzero`, `ndArgwhere`, `ndFlatnonzero` | Parity |
| `np.take`, `np.put`, `np.choose`, `np.where`, `np.clip`, `np.select` | `ndTake`, `ndPut`, `ndChoose`, `ndWhere`, `a.clip`, `ndSelect` | Parity |

### 2. Sorting, Searching, Sets, Statistics & NaN Suite (`src/ops.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.sort`, `np.argsort` | `ndSort`, `a.sort()`, `ndArgsort`, `a.argsort()` | Parity |
| `np.partition`, `np.argpartition` | `ndPartition`, `ndArgpartition` | Parity |
| `np.searchsorted` | `ndSearchsorted(sorted, values, searchSide = "left")` | Parity |
| `np.unique` (values/counts/inverse) | `ndUnique`, `ndUniqueCounts` (`UniqueResult`) | Parity |
| `np.bincount`, `np.histogram`, `np.histogram2d`, `np.digitize` | `ndBincount`, `ndHistogram`, `ndHistogram2d`, `ndDigitize` | Parity |
| `np.percentile`, `np.quantile`, `np.median`, `np.average` | `ndPercentile`, `ndQuantile`, `ndMedian`, `ndAverage` | Parity |
| `np.cov`, `np.corrcoef` | `ndCov`, `ndCovMatrix`, `ndCorrcoef`, `ndCorrcoefMatrix` | Parity |
| `np.cumsum`, `np.cumprod`, `np.diff`, `np.ediff1d`, `np.gradient`, `np.trapezoid` | `ndCumsum`, `ndCumprod`, `ndDiffN`, `ndEdiff1d`, `ndGradient`, `trapezoid`/`trapz` | Parity |
| `np.sum`, `np.mean`, `np.std`, `np.var`, `np.min`, `np.max`, `np.argmin`, `np.argmax`, `np.prod` | `a.sum()`, `a.sumAxis(axis, keepdims)`, `a.mean()`, `a.meanAxis(axis, keepdims)`, `a.std(ddof)`, `a.var(ddof)`, `a.min()`, `a.max()`, `a.argmin()`, `a.argmax()`, `a.prod()` | Parity |
| `np.isnan`, `np.isinf`, `np.isfinite`, `np.nan_to_num` | `ndIsnan`, `ndIsinf`, `ndIsfinite`, `ndNanToNum` | Parity |
| `np.nansum`, `np.nanmean`, `np.nanvar`, `np.nanstd`, `np.nanmin`, `np.nanmax`, `np.nanmedian` | `ndNansum`, `ndNanmean`, `ndNanvar`, `ndNanstd`, `ndNanmin`, `ndNanmax`, `ndNanmedian` | Parity |
| `np.intersect1d`, `np.union1d`, `np.setdiff1d`, `np.isin` | `ndIntersect1d`, `ndUnion1d`, `ndSetdiff1d`, `ndIsin` | Parity |
| `np.allclose`, `np.all`, `np.any` | `a.allclose(b, atol, rtol)`, `a.all()`, `a.any()` | Parity |

### 3. Linear Algebra & Tensor Contractions (`src/linalg.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.dot`, `np.matmul`, `np.vdot`, `np.inner`, `np.outer`, `np.cross`, `np.kron` | `a.dot(b)`, `a.matmul(b)`, `ndVdot`, `a.inner(b)`, `a.outer(b)`, `a.cross(b)`, `a.kron(b)` | Parity |
| `np.tensordot`, `np.einsum` | `ndTensordot`, `ndEinsum` | Parity |
| `np.linalg.multi_dot`, `np.linalg.matrix_power` | `ndMultiDot`, `a.matrixPower(n)` | Parity |
| `np.linalg.svd`, `np.linalg.qr`, `np.linalg.cholesky` | `a.svd()`, `a.qr()`, `a.cholesky()` | Parity |
| `np.linalg.eigh`, `np.linalg.eig`, `np.linalg.eigvals` | `a.eigh()`, `a.eig()`, `a.eigvals()` | Parity |
| `np.linalg.solve`, `np.linalg.lstsq`, `np.linalg.inv`, `np.linalg.pinv` | `a.solve(b)`, `a.lstsq(b)`, `a.inv()`, `a.pinv(rcond)` | Parity |
| `np.linalg.det`, `np.linalg.slogdet`, `np.linalg.matrix_rank`, `np.linalg.cond` | `a.det()`, `a.slogdet()`, `a.rank(tol)`, `a.cond()` | Parity |
| `np.linalg.norm` (`fro`/`1`/`2`/`inf`/`-inf`/`nuc`) | `a.norm()`, `a.normOrd(ord)` | Parity |
| Parallel multi-threaded GEMM | `a.parallel(workers).matmul(b)`, `a.matmulPar(b, workers)` | `up`-Native |

### 4. FFT, Signal & Polynomials (`src/fft.up`, `src/calculus.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, `np.fft.irfft` | `a.fft()`, `c.ifft()`, `a.rfft()`, `c.irfft(n)` | Parity |
| `np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, `np.fft.irfft2` | `a.fft2()`, `ifft2`, `rfft2`, `irfft2` | Parity |
| `np.fft.fftn`, `np.fft.ifftn` | `fftn`, `ifftn` | Parity |
| `np.fft.fftfreq`, `np.fft.rfftfreq`, `np.fft.fftshift`, `np.fft.ifftshift` | `fftFreq`, `rfftfreq`, `fftShift`, `ifftshift` | Parity |
| Parallel batched row FFT | `mat.parallel(workers).fftRows()`, `fftBatchParallel` | `up`-Native |
| `np.convolve`, `np.correlate`, `np.interp` | `a.convolve(k)`, `a.correlate(k, mode)`, `ndInterp` | Parity |
| `np.polyval`, `np.polyfit`, `np.polyder`, `np.polyint`, `np.roots` | `polyval`, `polyfit`, `polyder`, `polyint`, `polyroots` | Parity |

### 5. Random Number Generation (`src/random.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.random.default_rng(seed)` | `defaultRng(seed)` (`NumRng`) | Parity |
| `rng.uniform`, `rng.normal`, `rng.standard_normal`, `rng.integers` | `rng.uniform`, `rng.normal`, `rng.standardNormal`, `rng.integers` | Parity |
| `rng.choice` (replace & weights), `rng.shuffle`, `rng.permutation` | `rng.choice`, `rng.shuffle`, `rng.permutation` | Parity |
| `rng.binomial`, `rng.poisson`, `rng.exponential`, `rng.gamma`, `rng.beta` | `rng.binomial`, `rng.poisson`, `rng.exponential`, `rng.gamma`, `rng.beta` | Parity |
| `rng.dirichlet`, `rng.multivariate_normal`, `rng.laplace`, `rng.lognormal` | `rng.dirichlet`, `rng.multivariateNormal`, `rng.laplace`, `rng.lognormal` | Parity |
| Deterministic parallel chunk sampling | `rng.uniformParallel`, `rng.normalParallel` | `up`-Native |

### 6. Binary & Text I/O (`src/io.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.save` / `np.load` (`.npy` v1.0/v2.0) | `npySave`, `npyLoad`, `a.saveNpy(path)` | Parity |
| `np.savez` / `np.load` (`.npz` multi-array ZIP) | `npzSave`, `npzLoad`, `npzEncode`, `npzDecode` (`NpzArchive`) | Parity |
| `np.savetxt` / `np.loadtxt` (CSV/TSV) | `savetxt`, `loadtxt`, `csvSave`, `csvLoad`, `a.saveCsv(path)` | Parity |

---

## `up 0.2.0` Compiler Compatibility Notes

All 601 exported symbols compile and pass 100% cleanly on the released `up 0.2.0` toolchain with 0 byte memory leaks:

1. **Reserved language keywords (`where`, `side`)**: `where` is reserved for `upquery` expressions and `side` is reserved for `side` coroutines. Accordingly, `up.num` exposes `a.whereMask { it > 0.0 }` (plus `ndWhere(cond, a, b)`) and `ndSearchsorted(sorted, values, searchSide = "left")`.
2. **Built-in `str.repeat` receiver resolution**: In `up 0.2.0`, calling `.repeat(...)` on a receiver resolves to `str.repeat` before user-defined receiver extensions. `up.num` provides `a.repeatElements(repeats, axis = -999)` and `ndRepeat(a, repeats, axis = -999)`.
3. **Single signature per receiver method**: `NdArray.sum()` remains a 0 argument method returning `float` for backward compatibility, while axis reductions use `a.sumAxis(axis = -1, keepdims = false)` and `a.meanAxis(axis = -1, keepdims = false)`.
4. **Language `watch` / `FlowPool` / `[T].lazy()`**: Built-in `watch` syntax and `FlowPool` target post-0.2.0 `up` releases; `up.num` implements full zero-allocation `NdArray.lazy()`, `upflow`-backed `NdArray.parallel(workers)`, and `watchValue(init)` / `watchArray(init)` / `NumStream` directly on `up 0.2.0` with identical fluent ergonomics.
