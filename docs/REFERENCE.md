# `up.num` API Reference

- **Array Creation**: `ndZeros`, `ndOnes`, `ndFull`, `ndArange`, `ndLinspace`, `ndLogspace`, `ndEye`, `ndDiag`, `ndVec`, `ndMat`, `ndFrom2D`
- **Views & Combining**: `.reshape`, `.flatten`, `.squeeze`, `.unsqueeze`, `.T`, `.transpose2D`, `.permute`, `.sliceAxis0`, `.diag`, `.trace`, `ndBroadcastTo`, `ndConcat`, `ndStack`, `ndVstack`, `ndHstack`, `ndTake`, `ndTile`, `ndPad1D`, `ndWhere`
- **Arithmetic & Ufuncs**: `ndAdd`, `ndSub`, `ndMul`, `ndDiv`, `ndPow`, `ndFma`, `ndNeg`, `ndAbs`, `ndClip`, `ndExp`, `ndLog`, `ndLog2`, `ndLog10`, `ndSqrt`, `ndSin`, `ndCos`, `ndTan`, `ndSinh`, `ndCosh`, `ndTanh`, `ndErf`, `ndSigmoid`, `ndRelu`, `ndSoftplus`, `ndSoftmax`
- **Statistics**: `ndSum`, `ndSumAxis`, `ndProd`, `ndMean`, `ndMeanAxis`, `ndVar`, `ndStd`, `ndMin`, `ndMax`, `ndArgmin`, `ndArgmax`, `ndCumsum`, `ndCumprod`, `ndNorm`, `ndMedian`, `ndQuantile`, `ndPercentile`, `ndCov`, `ndCorrcoef`, `ndHistogram`
- **Linear Algebra**: `ndDot`, `ndOuter`, `ndMatvec`, `ndMatmul`, `ndMatmulPar`, `ndBmm`, `ndKron`, `luDecomp`, `linalgSolve`, `linalgInv`, `linalgDet`, `cholesky`, `qrDecomp`, `linalgLstsq`, `eigh`, `svd`, `linalgPinv`, `linalgMatrixRank`, `linalgCond`, `linalgNormFrob`
- **FFT & Signal**: `fft`, `ifft`, `rfft`, `irfft`, `fftFreq`, `fftShift`, `ndConvolve1D`, `ndCorrelate1D`
- **Random**: `NumRng` (`uniform`, `normal`, `exponential`, `bernoulli`, `poisson`, `gamma`, `beta`, `randint`, `permutation`, `ndUniform`, `ndRandn`)
- **Calculus & Optimization**: `polyval`, `polyfit`, `polyder`, `polyint`, `ndDiff`, `ndGradient`, `trapz`, `simpson`, `quadAdaptive`, `odeRk4`, `rootBisect`, `rootNewton`, `minimizeGradDescent`, `interp1dLinear`
- **Sparse & I/O**: `CsrMatrix`, `csrFromDense`, `csrCgSolve`, `npyEncode`, `npyDecode`, `npySave`, `npyLoad`, `csvSave`, `csvLoad`
