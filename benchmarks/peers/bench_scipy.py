#!/usr/bin/env python3
"""Fair peer-library numerical benchmark target: SciPy (scipy.linalg, scipy.fft, scipy.sparse.linalg)."""
import inspect
import resource
import statistics
import time
import numpy as np
import scipy
import scipy.fft
import scipy.linalg
import scipy.linalg.blas
import scipy.sparse
import scipy.sparse.linalg


class Lcg:
    def __init__(self, seed: int):
        self.state = seed

    def fill(self, shape):
        n = 1
        for d in shape:
            n *= d
        s = self.state
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            s = (s * 1103515245 + 12345) & 2147483647
            out[i] = s / 1073741824.0 - 1.0
        self.state = s
        return out.reshape(shape)


def emit_metric(wid: str, samples_ms, chk: float, rel_err: float = 0.0):
    s = sorted(samples_ms)
    med = statistics.median(s)
    p95 = s[min(len(s) - 1, int((len(s) - 1) * 0.95))]
    print(f"METRIC {wid} {med:.4f} {p95:.4f} {chk:.8f} {rel_err:.12f}")


def bench(fn, warmup: int, iters: int):
    res = None
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return ts, res


def main():
    print(f"VERSION SciPy {scipy.__version__}")

    # 1. Dense GEMM 256x256 via scipy.linalg.blas.dgemm (Fortran-ordered inputs avoid copy)
    r1 = Lcg(101)
    a256 = np.asfortranarray(r1.fill((256, 256)))
    b256 = np.asfortranarray(r1.fill((256, 256)))
    ts, c256 = bench(lambda: scipy.linalg.blas.dgemm(1.0, a256, b256), 3, 9)
    emit_metric("gemm_256", ts, float(c256[0, 0] + c256[128, 128] + c256[255, 255]))

    # 2. Dense GEMM 512x512
    r2 = Lcg(102)
    a512 = np.asfortranarray(r2.fill((512, 512)))
    b512 = np.asfortranarray(r2.fill((512, 512)))
    ts, c512 = bench(lambda: scipy.linalg.blas.dgemm(1.0, a512, b512), 2, 7)
    emit_metric("gemm_512", ts, float(c512[0, 0] + c512[256, 256] + c512[511, 511]))

    # 3. LU Linear Solve 256x256
    r3 = Lcg(103)
    m_lu = r3.fill((256, 256))
    lu256 = m_lu + np.eye(256) * 20.0
    rhs256 = r3.fill((256,))
    ts, x_lu = bench(lambda: scipy.linalg.solve(lu256, rhs256, check_finite=False), 3, 9)
    err_lu = float(np.linalg.norm(lu256 @ x_lu - rhs256) / np.linalg.norm(rhs256))
    emit_metric("lu_solve_256", ts, float(x_lu[0] + x_lu[128] + x_lu[255]), err_lu)

    # 4. Cholesky Factorization 256x256
    r4 = Lcg(104)
    m_chol = r4.fill((256, 256))
    spd256 = m_chol.T @ m_chol + np.eye(256) * 10.0
    ts, l_chol = bench(lambda: scipy.linalg.cholesky(spd256, lower=True, check_finite=False), 3, 9)
    err_chol = float(np.linalg.norm(l_chol @ l_chol.T - spd256) / np.linalg.norm(spd256))
    emit_metric(
        "cholesky_256",
        ts,
        float(l_chol[0, 0] + l_chol[128, 128] + l_chol[255, 255] + l_chol[255, 0]),
        err_chol,
    )

    # 5. QR Factorization 128x128
    r5 = Lcg(105)
    qr128 = r5.fill((128, 128))
    ts, (q, r) = bench(lambda: scipy.linalg.qr(qr128, check_finite=False), 3, 9)
    err_qr = float(np.linalg.norm(q @ r - qr128) / np.linalg.norm(qr128))
    emit_metric("qr_128", ts, float(np.sum(np.abs(np.diag(r)))), err_qr)

    # 6. Thin SVD 64x64
    r6 = Lcg(106)
    svd64 = r6.fill((64, 64))
    ts, (u, s, vt) = bench(lambda: scipy.linalg.svd(svd64, full_matrices=False, check_finite=False), 2, 7)
    err_svd = float(np.linalg.norm((u * s) @ vt - svd64) / np.linalg.norm(svd64))
    emit_metric("svd_64", ts, float(np.sum(s) + np.min(s) + np.max(s)), err_svd)

    # 7. Symmetric Eigendecomposition 64x64
    r7 = Lcg(107)
    m_sym = r7.fill((64, 64))
    sym64 = m_sym + m_sym.T
    ts, (vals, vecs) = bench(lambda: scipy.linalg.eigh(sym64, check_finite=False), 2, 7)
    err_eigh = float(np.linalg.norm(sym64 @ vecs - vecs * vals) / np.linalg.norm(vecs * vals))
    emit_metric("eigh_64", ts, float(np.min(vals) + np.max(vals) + np.sum(vals * vals)), err_eigh)

    # 8. 1D FFT 16,384
    r8 = Lcg(108)
    sig16k = r8.fill((16384,))
    ts, sp16 = bench(lambda: scipy.fft.fft(sig16k, workers=1), 3, 11)
    emit_metric("fft_1d_16384", ts, float(sp16[0].real + sp16[17].real + sp16[17].imag))

    # 9. 1D FFT 65,536
    r9 = Lcg(109)
    sig65k = r9.fill((65536,))
    ts, sp65 = bench(lambda: scipy.fft.fft(sig65k, workers=1), 2, 9)
    emit_metric("fft_1d_65536", ts, float(sp65[0].real + sp65[17].real + sp65[17].imag))

    # 10. 2D FFT 256x256
    r10 = Lcg(110)
    img256 = r10.fill((256, 256))
    ts, sp2d = bench(lambda: scipy.fft.fft2(img256, workers=1), 2, 7)
    emit_metric("fft_2d_256", ts, float(sp2d[0, 0].real + sp2d[7, 13].real + sp2d[7, 13].imag))

    # 11. CSR Sparse Conjugate Gradient 4,096
    n = 4096
    diag = np.full(n, 4.0, dtype=np.float64)
    off = np.full(n - 1, -1.0, dtype=np.float64)
    sp4096 = scipy.sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    b4096 = np.ones(n, dtype=np.float64)
    cg_sig = inspect.signature(scipy.sparse.linalg.cg).parameters
    if "rtol" in cg_sig:
        cg_fn = lambda: scipy.sparse.linalg.cg(sp4096, b4096, rtol=0.0, atol=1e-10, maxiter=500)[0]
    else:
        cg_fn = lambda: scipy.sparse.linalg.cg(sp4096, b4096, tol=1e-10 / 64.0, atol=1e-10, maxiter=500)[0]
    ts, x_cg = bench(cg_fn, 3, 11)
    err_cg = float(np.linalg.norm(sp4096 @ x_cg - b4096) / np.linalg.norm(b4096))
    emit_metric("sparse_cg_4096", ts, float(x_cg[0] + x_cg[2048] + x_cg[4095]), err_cg)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"RSS_MB {rss_mb:.2f}")


if __name__ == "__main__":
    main()
