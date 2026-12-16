/*
 * Native C (-O3) reference baseline for up.num benchmarks.
 * Implements identical algorithms, dimensions, warmups, and iterations so
 * timings against `up build -O3` are directly comparable on the same CPU.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int64_t now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (int64_t)tv.tv_sec * 1000000LL + (int64_t)tv.tv_usec;
}

static uint64_t rng_state = 42;
static double next_randn(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u1 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
    z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u2 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static double *alloc_randn(int n) {
    double *a = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) a[i] = next_randn();
    return a;
}

/* 1. Cache-blocked 32x32 i-p-j GEMM */
static void gemm_blocked(const double *A, const double *B, double *C, int n) {
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    const int bs = 32;
    for (int ib = 0; ib < n; ib += bs) {
        int iEnd = ib + bs < n ? ib + bs : n;
        for (int pb = 0; pb < n; pb += bs) {
            int pEnd = pb + bs < n ? pb + bs : n;
            for (int i = ib; i < iEnd; i++) {
                const double *aRow = A + (size_t)i * n;
                double *cRow = C + (size_t)i * n;
                for (int p = pb; p < pEnd; p++) {
                    double aip = aRow[p];
                    const double *bRow = B + (size_t)p * n;
                    for (int j = 0; j < n; j++) {
                        cRow[j] += aip * bRow[j];
                    }
                }
            }
        }
    }
}

/* 2. Partial-pivoting LU solve */
static double lu_solve_c(const double *A, const double *b, int n) {
    double *lu = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(lu, A, (size_t)n * (size_t)n * sizeof(double));
    int *piv = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) piv[i] = i;

    for (int k = 0; k < n; k++) {
        int pRow = k;
        double maxV = fabs(lu[(size_t)k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(lu[(size_t)i * n + k]);
            if (v > maxV) { maxV = v; pRow = i; }
        }
        if (pRow != k) {
            int tp = piv[k]; piv[k] = piv[pRow]; piv[pRow] = tp;
            for (int j = 0; j < n; j++) {
                double t = lu[(size_t)k * n + j];
                lu[(size_t)k * n + j] = lu[(size_t)pRow * n + j];
                lu[(size_t)pRow * n + j] = t;
            }
        }
        double diag = lu[(size_t)k * n + k];
        for (int i = k + 1; i < n; i++) {
            double lik = lu[(size_t)i * n + k] / diag;
            lu[(size_t)i * n + k] = lik;
            for (int j = k + 1; j < n; j++) {
                lu[(size_t)i * n + j] -= lik * lu[(size_t)k * n + j];
            }
        }
    }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    double *x = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = b[piv[i]];
        for (int j = 0; j < i; j++) s -= lu[(size_t)i * n + j] * y[j];
        y[i] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int j = i + 1; j < n; j++) s -= lu[(size_t)i * n + j] * x[j];
        x[i] = s / lu[(size_t)i * n + i];
    }
    double out = x[0];
    free(lu); free(piv); free(y); free(x);
    return out;
}

/* Thin SVD via cyclic Jacobi on A^T A */
static double svd_jacobi_c(const double *A, int n) {
    double *ata = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *v = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    for (int i = 0; i < n; i++) v[(size_t)i * n + i] = 1.0;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double aki = A[(size_t)k * n + i];
            for (int j = 0; j < n; j++) {
                ata[(size_t)i * n + j] += aki * A[(size_t)k * n + j];
            }
        }
    }
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++)
                off += ata[(size_t)p * n + q] * ata[(size_t)p * n + q];
        if (sqrt(off) < 1e-13) break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = ata[(size_t)p * n + q];
                if (fabs(apq) < 1e-15) continue;
                double app = ata[(size_t)p * n + p];
                double aqq = ata[(size_t)q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = 1.0 / (fabs(tau) + sqrt(1.0 + tau * tau));
                if (tau < 0.0) t = -t;
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                ata[(size_t)p * n + p] = app - t * apq;
                ata[(size_t)q * n + q] = aqq + t * apq;
                ata[(size_t)p * n + q] = 0.0;
                ata[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r != p && r != q) {
                        double arp = ata[(size_t)r * n + p];
                        double arq = ata[(size_t)r * n + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        ata[(size_t)r * n + p] = nrp; ata[(size_t)p * n + r] = nrp;
                        ata[(size_t)r * n + q] = nrq; ata[(size_t)q * n + r] = nrq;
                    }
                    double vrp = v[(size_t)r * n + p];
                    double vrq = v[(size_t)r * n + q];
                    v[(size_t)r * n + p] = c * vrp - s * vrq;
                    v[(size_t)r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    double maxEig = 0.0;
    for (int i = 0; i < n; i++) {
        if (ata[(size_t)i * n + i] > maxEig) maxEig = ata[(size_t)i * n + i];
    }
    free(ata); free(v);
    return sqrt(maxEig);
}

/* 3. Iterative Radix-2 Cooley-Tukey FFT */
static void fft_radix2_c(double *re, double *im, int n) {
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int size = 2; size <= n; size <<= 1) {
        int half = size >> 1;
        double ang = -2.0 * M_PI / (double)size;
        double wLenRe = cos(ang), wLenIm = sin(ang);
        for (int i = 0; i < n; i += size) {
            double wRe = 1.0, wIm = 0.0;
            for (int k = 0; k < half; k++) {
                double uRe = re[i + k], uIm = im[i + k];
                double vr = re[i + k + half], vi = im[i + k + half];
                double tRe = wRe * vr - wIm * vi;
                double tIm = wRe * vi + wIm * vr;
                re[i + k] = uRe + tRe;
                im[i + k] = uIm + tIm;
                re[i + k + half] = uRe - tRe;
                im[i + k + half] = uIm - tIm;
                double nwRe = wRe * wLenRe - wIm * wLenIm;
                wIm = wRe * wLenIm + wIm * wLenRe;
                wRe = nwRe;
            }
        }
    }
}

static double fft2d_c(const double *mat, int n) {
    double *re = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *im = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    memcpy(re, mat, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        fft_radix2_c(re + (size_t)i * n, im + (size_t)i * n, n);
    }
    double *colRe = (double *)malloc((size_t)n * sizeof(double));
    double *colIm = (double *)malloc((size_t)n * sizeof(double));
    double acc = 0.0;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            colRe[i] = re[(size_t)i * n + j];
            colIm[i] = im[(size_t)i * n + j];
        }
        fft_radix2_c(colRe, colIm, n);
        acc += colRe[0];
    }
    free(re); free(im); free(colRe); free(colIm);
    return acc;
}

/* 4. CSR Sparse Conjugate Gradient */
static double csr_cg_tridiag_c(int n, double tol, int maxIter) {
    int nnz = 3 * n - 2;
    double *vals = (double *)malloc((size_t)nnz * sizeof(double));
    int *cols = (int *)malloc((size_t)nnz * sizeof(int));
    int *rptr = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int idx = 0;
    rptr[0] = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) { vals[idx] = -1.0; cols[idx] = i - 1; idx++; }
        vals[idx] = 4.0; cols[idx] = i; idx++;
        if (i + 1 < n) { vals[idx] = -1.0; cols[idx] = i + 1; idx++; }
        rptr[i + 1] = idx;
    }
    double *x = (double *)calloc((size_t)n, sizeof(double));
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    double *ap = (double *)malloc((size_t)n * sizeof(double));
    double rsOld = 0.0;
    for (int i = 0; i < n; i++) { r[i] = 1.0; p[i] = 1.0; rsOld += 1.0; }
    for (int iter = 0; iter < maxIter; iter++) {
        double pAp = 0.0;
        for (int row = 0; row < n; row++) {
            double acc = 0.0;
            for (int k = rptr[row]; k < rptr[row + 1]; k++) acc += vals[k] * p[cols[k]];
            ap[row] = acc;
            pAp += p[row] * acc;
        }
        if (fabs(pAp) < 1e-30) break;
        double alpha = rsOld / pAp;
        double rsNew = 0.0;
        for (int i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rsNew += r[i] * r[i];
        }
        if (sqrt(rsNew) <= tol) break;
        double beta = rsNew / rsOld;
        for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
        rsOld = rsNew;
    }
    double out = x[0];
    free(vals); free(cols); free(rptr); free(x); free(r); free(p); free(ap);
    return out;
}

/* 5. Broadcast row-bias add + sum reduction */
static double bcast_reduce_c(const double *mat, const double *bias, int rows, int cols) {
    double *out = (double *)malloc((size_t)rows * (size_t)cols * sizeof(double));
    for (int i = 0; i < rows; i++) {
        const double *row = mat + (size_t)i * cols;
        double *oRow = out + (size_t)i * cols;
        for (int j = 0; j < cols; j++) oRow[j] = row[j] + bias[j];
    }
    double s = 0.0;
    for (int k = 0; k < rows * cols; k++) s += out[k];
    free(out);
    return s;
}

static void emit(const char *id, int warmup, int iters, int64_t elapsed_us, double chk) {
    printf("BENCH %s %d %d %lld %.4f\n", id, warmup, iters, (long long)elapsed_us, chk);
}

int main(void) {
    double *a128 = alloc_randn(128 * 128), *b128 = alloc_randn(128 * 128), *c128 = (double *)malloc(128 * 128 * sizeof(double));
    gemm_blocked(a128, b128, c128, 128);
    int64_t t0 = now_us(); double chk = 0.0;
    for (int i = 0; i < 8; i++) { gemm_blocked(a128, b128, c128, 128); chk += c128[0]; }
    emit("gemm_128", 1, 8, now_us() - t0, chk);

    double *a256 = alloc_randn(256 * 256), *b256 = alloc_randn(256 * 256), *c256 = (double *)malloc(256 * 256 * sizeof(double));
    gemm_blocked(a256, b256, c256, 256);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 5; i++) { gemm_blocked(a256, b256, c256, 256); chk += c256[0]; }
    emit("gemm_256", 1, 5, now_us() - t0, chk);

    double *a512 = alloc_randn(512 * 512), *b512 = alloc_randn(512 * 512), *c512 = (double *)malloc(512 * 512 * sizeof(double));
    gemm_blocked(a512, b512, c512, 512);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 3; i++) { gemm_blocked(a512, b512, c512, 512); chk += c512[0]; }
    emit("gemm_512", 1, 3, now_us() - t0, chk);

    for (int i = 0; i < 128; i++) a128[i * 128 + i] += 10.0;
    double *rhs128 = alloc_randn(128);
    (void)lu_solve_c(a128, rhs128, 128);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 10; i++) chk += lu_solve_c(a128, rhs128, 128);
    emit("lu_solve_128", 1, 10, now_us() - t0, chk);

    for (int i = 0; i < 256; i++) a256[i * 256 + i] += 12.0;
    double *rhs256 = alloc_randn(256);
    (void)lu_solve_c(a256, rhs256, 256);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 5; i++) chk += lu_solve_c(a256, rhs256, 256);
    emit("lu_solve_256", 1, 5, now_us() - t0, chk);

    double *svd64 = alloc_randn(64 * 64);
    (void)svd_jacobi_c(svd64, 64);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 3; i++) chk += svd_jacobi_c(svd64, 64);
    emit("svd_64", 1, 3, now_us() - t0, chk);

    int fftSizes[3] = {4096, 16384, 65536};
    int fftIters[3] = {30, 12, 5};
    const char *fftIds[3] = {"fft_1d_4096", "fft_1d_16384", "fft_1d_65536"};
    for (int s = 0; s < 3; s++) {
        int n = fftSizes[s];
        double *src = alloc_randn(n);
        double *re = (double *)malloc((size_t)n * sizeof(double));
        double *im = (double *)malloc((size_t)n * sizeof(double));
        memcpy(re, src, (size_t)n * sizeof(double)); memset(im, 0, (size_t)n * sizeof(double));
        fft_radix2_c(re, im, n);
        t0 = now_us(); chk = 0.0;
        for (int i = 0; i < fftIters[s]; i++) {
            memcpy(re, src, (size_t)n * sizeof(double)); memset(im, 0, (size_t)n * sizeof(double));
            fft_radix2_c(re, im, n);
            chk += re[0];
        }
        emit(fftIds[s], 1, fftIters[s], now_us() - t0, chk);
        free(src); free(re); free(im);
    }

    double *img64 = alloc_randn(64 * 64);
    (void)fft2d_c(img64, 64);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 15; i++) chk += fft2d_c(img64, 64);
    emit("fft_2d_64x64", 1, 15, now_us() - t0, chk);

    (void)csr_cg_tridiag_c(1024, 1e-10, 500);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 20; i++) chk += csr_cg_tridiag_c(1024, 1e-10, 500);
    emit("sparse_cg_1024", 1, 20, now_us() - t0, chk);

    (void)csr_cg_tridiag_c(4096, 1e-10, 500);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 10; i++) chk += csr_cg_tridiag_c(4096, 1e-10, 500);
    emit("sparse_cg_4096", 1, 10, now_us() - t0, chk);

    double *m100k = alloc_randn(200 * 500), *bias100k = alloc_randn(500);
    (void)bcast_reduce_c(m100k, bias100k, 200, 500);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 20; i++) chk += bcast_reduce_c(m100k, bias100k, 200, 500);
    emit("bcast_reduce_100k", 1, 20, now_us() - t0, chk);

    double *m500k = alloc_randn(500 * 1000), *bias500k = alloc_randn(1000);
    (void)bcast_reduce_c(m500k, bias500k, 500, 1000);
    t0 = now_us(); chk = 0.0;
    for (int i = 0; i < 8; i++) chk += bcast_reduce_c(m500k, bias500k, 500, 1000);
    emit("bcast_reduce_500k", 1, 8, now_us() - t0, chk);

    return 0;
}
