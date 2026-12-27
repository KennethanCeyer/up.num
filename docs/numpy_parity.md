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
| `np.zeros_like`, `np.ones_like`, `np.full_like` | `a.zerosLike()`, `a.onesLike()`, `a.fullLike(v)` | Parity |
| `np.arange`, `np.linspace`, `np.logspace` | `ndArange`, `ndLinspace`, `ndLogspace` | Parity |
| `np.eye`, `np.identity`, `np.diag` | `ndEye`, `ndIdentity`, `ndDiag`, `a.diag()` | Parity |
| `np.tri`, `np.tril`, `np.triu` | `ndTri`, `a.tril(k)`, `a.triu(k)` | Parity |
| `np.meshgrid`, `np.mgrid` | `x.meshgrid(y)`, `ndMgrid` (`Meshgrid2D`) | Parity |
| `a[start:stop:step]` (N-D + negative) | `a.sliceAxis(axis, start, stop, step)`, `a.sliceND(starts, stops, steps)`, `a.sliceSpec(spec)` | Parity |
| `np.reshape`, `np.ravel` / `flatten` | `a.reshape`, `a.flatten` | Parity |
| `np.transpose`, `np.swapaxes`, `np.moveaxis` | `a.transpose`, `a.transpose2D`, `a.permute`, `a.swapaxes`, `a.moveaxis` | Parity |
| `np.expand_dims`, `np.squeeze(axis=...)` | `a.unsqueeze(axis)`, `a.squeeze()`, `a.squeezeAxis(axis)` | Parity |
| `np.concatenate`, `np.stack`, `np.vstack`, `np.hstack`, `np.dstack`, `np.column_stack` | `a.concat(b, axis)`, `[a, b].concat(axis)`, `[a, b].stack()`, `a.vstack(b)`, `a.hstack(b)`, `a.dstack(b)`, `a.columnStack(b)` | Parity |
| `np.split`, `np.array_split`, `np.hsplit`, `np.vsplit` | `a.split`, `a.arraySplit`, `a.hsplit`, `a.vsplit` | Parity |
| `np.repeat`, `np.tile` (N-D) | `a.repeat`, `a.repeatElements`, `a.tile`, `a.tileND` | Parity |
| `np.roll`, `np.flip`, `np.rot90` | `a.roll(shift, axis)`, `a.flip(axis)`, `a.rot90(k)` | Parity |
| `np.broadcast_to`, `np.broadcast_arrays` | `a.broadcastTo(shape)`, `a.viewBroadcastTo(shape)`, `a.broadcastWith(b)` | Parity |
| `np.pad` (`constant`/`edge`/`reflect`/`symmetric`) | `a.pad(before, after, mode, val)`, `a.pad1D`, `a.pad2D` | Parity |
| `np.nonzero`, `np.argwhere`, `np.flatnonzero` | `a.nonzero()`, `a.argwhere()`, `a.flatnonzero()` | Parity |
| `np.take`, `np.put`, `np.choose`, `np.where`, `np.clip`, `np.select` | `a.take`, `a.put`, `choices.choose(idx)`, `mask.selectWhere(a, b)`, `a.clip`, `conds.select(choices)` | Parity |

### 2. Sorting, Searching, Sets, Statistics & NaN Suite (`src/ops.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.sort`, `np.argsort` | `a.sort()`, `a.argsort()` | Parity |
| `np.partition`, `np.argpartition` | `a.partition(kth)`, `a.argpartition(kth)` | Parity |
| `np.searchsorted` | `sorted.searchsorted(values, searchSide = "left")` | Parity |
| `np.unique` (values/counts/inverse) | `a.unique()`, `a.uniqueCounts()` (`UniqueResult`) | Parity |
| `np.bincount`, `np.histogram`, `np.histogram2d`, `np.digitize` | `a.bincount()`, `a.histogram(bins)`, `x.histogram2d(y, bx, by)`, `a.digitize(bins)` | Parity |
| `np.percentile`, `np.quantile`, `np.median`, `np.average` | `a.percentile(p)`, `a.quantile(q)`, `a.median()`, `a.average(w)` | Parity |
| `np.cov`, `np.corrcoef` | `x.cov(y)`, `m.covMatrix()`, `x.corrcoef(y)`, `m.corrcoefMatrix()` | Parity |
| `np.cumsum`, `np.cumprod`, `np.diff`, `np.ediff1d`, `np.gradient`, `np.trapezoid` | `a.cumsum()`, `a.cumprod()`, `a.diff(n)`, `a.ediff1d()`, `a.gradient(dx)`, `y.trapezoid(x)` / `y.trapz(x)` | Parity |
| `np.sum`, `np.mean`, `np.std`, `np.var`, `np.min`, `np.max`, `np.argmin`, `np.argmax`, `np.prod` | `a.sum()`, `a.sumAxis(axis, keepdims)`, `a.mean()`, `a.meanAxis(axis, keepdims)`, `a.std(ddof)`, `a.var(ddof)`, `a.min()`, `a.max()`, `a.argmin()`, `a.argmax()`, `a.prod()` | Parity |
| `np.isnan`, `np.isinf`, `np.isfinite`, `np.nan_to_num` | `a.isnan()`, `a.isinf()`, `a.isfinite()`, `a.nanToNum()` | Parity |
| `np.nansum`, `np.nanmean`, `np.nanvar`, `np.nanstd`, `np.nanmin`, `np.nanmax`, `np.nanmedian` | `a.nansum()`, `a.nanmean()`, `a.nanvar()`, `a.nanstd()`, `a.nanmin()`, `a.nanmax()`, `a.nanmedian()` | Parity |
| `np.intersect1d`, `np.union1d`, `np.setdiff1d`, `np.isin` | `a.intersect1d(b)`, `a.union1d(b)`, `a.setdiff1d(b)`, `a.isin(test)` | Parity |
| `np.allclose`, `np.all`, `np.any` | `a.allclose(b, atol, rtol)`, `a.all()`, `a.any()` | Parity |

### 3. Linear Algebra & Tensor Contractions (`src/linalg.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.dot`, `np.matmul`, `np.vdot`, `np.inner`, `np.outer`, `np.cross`, `np.kron` | `a.dot(b)`, `a.matmul(b)`, `a.matvec(x)`, `a.vdot(b)`, `a.inner(b)`, `a.outer(b)`, `a.cross(b)`, `a.kron(b)` | Parity |
| `np.tensordot`, `np.einsum` | `a.tensordot(b, axes)`, `a.einsum(sub, b)`, `a.einsumSelf(sub)`, `[a, b, c].einsum(sub)` | Parity |
| `np.linalg.multi_dot`, `np.linalg.matrix_power` | `[a, b, c].multiDot()`, `a.matrixPower(n)` | Parity |
| `np.linalg.svd`, `np.linalg.qr`, `np.linalg.cholesky` | `a.svd()`, `a.qr()`, `a.cholesky()` | Parity |
| `np.linalg.eigh`, `np.linalg.eig`, `np.linalg.eigvals` | `a.eigh()`, `a.eig()`, `a.eigvals()`, `a.schur()`, `a.eigComplex()`, `a.expm()` | Parity |
| `np.linalg.solve`, `np.linalg.lstsq`, `np.linalg.inv`, `np.linalg.pinv` | `a.solve(b)`, `a.solveMat(b)`, `a.lstsq(b)`, `a.inv()`, `a.pinv(rcond)` | Parity |
| `np.linalg.det`, `np.linalg.slogdet`, `np.linalg.matrix_rank`, `np.linalg.cond` | `a.det()`, `a.slogdet()`, `a.rank(tol)`, `a.cond()` | Parity |
| `np.linalg.norm` (`fro`/`1`/`2`/`inf`/`-inf`/`nuc`) | `a.norm()`, `a.normOrd(ord)`, `a.normFrob()` | Parity |
| Parallel multi-threaded GEMM | `a.parallel(workers).matmul(b)`, `a.matmulPar(b, workers)` | `up`-Native |

### 4. FFT, Signal & Polynomials (`src/fft.up`, `src/calculus.up`)

| NumPy API | `up.num` Equivalent | Status |
| --- | --- | --- |
| `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, `np.fft.irfft` | `a.fft()`, `c.ifft()`, `a.rfft()`, `a.rfftPower()`, `c.irfft(n)` | Parity |
| `np.fft.fft2`, `np.fft.ifft2`, `np.fft.rfft2`, `np.fft.irfft2` | `a.fft2()`, `m.ifft2()`, `a.rfft2()`, `m.irfft2(origCols)` | Parity |
| `np.fft.fftn`, `np.fft.ifftn` | `a.fftn()`, `c.ifftn(shape)` | Parity |
| `np.fft.fftfreq`, `np.fft.rfftfreq`, `np.fft.fftshift`, `np.fft.ifftshift` | `fftFreq`, `rfftfreq`, `a.fftShift()`, `a.ifftShift()` | Parity |
| Parallel batched row FFT | `mat.parallel(workers).fftRows()`, `mat.fftBatchParallel(w)` | `up`-Native |
| `np.convolve`, `np.correlate`, `np.interp` | `a.convolve(k)`, `a.correlate(k, mode)`, `x.interp(xp, fp)` | Parity |
| `np.polyval`, `np.polyfit`, `np.polyder`, `np.polyint`, `np.roots` | `poly(c).eval(x)`, `x.fitPoly(y, deg)`, `poly(c).deriv()`, `poly(c).integ()`, `poly(c).roots()` | Parity |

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
| `np.save` / `np.load` (`.npy` v1.0/v2.0) | `a.saveNpy(path)`, `a.encodeNpy()`, `npyLoad(path)`, `npyDecode(buf)` | Parity |
| `np.savez` / `np.load` (`.npz` multi-array ZIP) | `npzArchive().add(k, a).save(path)`, `npzLoad(path)`, `npzDecode(raw)` (`NpzArchive`) | Parity |
| `np.savetxt` / `np.loadtxt` (CSV/TSV) | `a.saveTxt(path)`, `a.saveCsv(path)`, `loadtxt(path)`, `csvLoad(path)` | Parity |

---

## `up 0.5.10` Toolchain & Chaining Design Notes

All 1,173 exported symbols compile and pass 100% cleanly on `up 0.5.10` with 0-byte memory leaks:

1. **Reserved language keywords (`where`, `side`)**: `where` is reserved for `upquery` expressions and `side` is reserved for `side` coroutines. Accordingly, `up.num` exposes `mask.selectWhere(a, b)`, `a.whereMask { it > 0.0 }`, and `sorted.searchsorted(values, searchSide = "left")`.
2. **Fluent chaining everywhere**: Every array, spectral, sparse, statistical, and I/O operation exposes chainable receiver methods (`a.gtScalar(5.0).selectWhere(...)`, `a.svd().reconstruct()`, `sig.mul(win).rfft().irfft(n)`, `npzArchive().add(...).save(...)`), while multi-option scientific solvers expose fluent builders (`ode(...).span(...).tol(...).solveRk45()`, `optimize(...).tol(...).lbfgs()`, `scalarFn(...).bracket(...).brentq()`, `poly(...).deriv().eval(...)`).
3. **Single signature per receiver method**: `NdArray.sum()` returns `float`, while axis reductions use `a.sumAxis(axis = -1, keepdims = false)` and `a.meanAxis(axis = -1, keepdims = false)`.
4. **Full backward compatibility**: All standalone functions (`ndAdd`, `ndMatmul`, `linalgSolve`, `odeRk45`, `minimizeBfgs`, `csrCgSolve`, etc.) remain exported alongside the canonical chaining methods and builders.
