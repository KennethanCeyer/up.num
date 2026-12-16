// Cross-language benchmark suite: Java 21 (JIT-warmed primitive double[] kernels).
// Identical deterministic inputs, algorithms, and checksum verification.

import java.util.Arrays;

public class BenchJava {
    static final double PI = 3.14159265358979323846;
    static volatile double sink = 0.0;

    static class Lcg {
        long state;
        Lcg(long seed) { this.state = seed; }
        double nextFloat() {
            state = (state * 1103515245L + 12345L) & 2147483647L;
            return (double) state / 1073741824.0 - 1.0;
        }
        double[] fill(int n) {
            double[] v = new double[n];
            for (int i = 0; i < n; i++) v[i] = nextFloat();
            return v;
        }
    }

    static double[] gemm(double[] a, double[] b, int n) {
        double[] c = new double[n * n];
        final int BS = 32;
        for (int ib = 0; ib < n; ib += BS) {
            int iEnd = Math.min(ib + BS, n);
            for (int pb = 0; pb < n; pb += BS) {
                int pEnd = Math.min(pb + BS, n);
                for (int i = ib; i < iEnd; i++) {
                    int aBase = i * n;
                    int cBase = i * n;
                    for (int p = pb; p < pEnd; p++) {
                        double aip = a[aBase + p];
                        int bBase = p * n;
                        for (int j = 0; j < n; j++) {
                            c[cBase + j] += aip * b[bBase + j];
                        }
                    }
                }
            }
        }
        return c;
    }

    static double[] luSolve(double[] aIn, double[] b, int n) {
        double[] lu = Arrays.copyOf(aIn, aIn.length);
        int[] piv = new int[n];
        for (int i = 0; i < n; i++) piv[i] = i;
        for (int k = 0; k < n; k++) {
            int pRow = k;
            double maxVal = Math.abs(lu[k * n + k]);
            for (int i = k + 1; i < n; i++) {
                double v = Math.abs(lu[i * n + k]);
                if (v > maxVal) { maxVal = v; pRow = i; }
            }
            if (pRow != k) {
                int tp = piv[k]; piv[k] = piv[pRow]; piv[pRow] = tp;
                for (int j = 0; j < n; j++) {
                    double t = lu[k * n + j];
                    lu[k * n + j] = lu[pRow * n + j];
                    lu[pRow * n + j] = t;
                }
            }
            double diag = lu[k * n + k];
            int kBase = k * n;
            for (int i = k + 1; i < n; i++) {
                int iBase = i * n;
                double lik = lu[iBase + k] / diag;
                lu[iBase + k] = lik;
                for (int j = k + 1; j < n; j++) {
                    lu[iBase + j] -= lik * lu[kBase + j];
                }
            }
        }
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double s = b[piv[i]];
            int iBase = i * n;
            for (int j = 0; j < i; j++) s -= lu[iBase + j] * y[j];
            y[i] = s;
        }
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double s = y[i];
            int iBase = i * n;
            for (int j = i + 1; j < n; j++) s -= lu[iBase + j] * x[j];
            x[i] = s / lu[iBase + i];
        }
        return x;
    }

    static double[][] fftRadix2(double[] x) {
        int n = x.length;
        double[] re = Arrays.copyOf(x, n);
        double[] im = new double[n];
        int j = 0;
        for (int i = 1; i < n; i++) {
            int bit = n >> 1;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (int size = 2; size <= n; size <<= 1) {
            int half = size >> 1;
            double ang = -2.0 * PI / (double) size;
            double wLenRe = Math.cos(ang);
            double wLenIm = Math.sin(ang);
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
        return new double[][] { re, im };
    }

    static class Csr {
        int n;
        double[] vals;
        int[] cols;
        int[] rptr;
    }

    static Csr buildTridiagCsr(int n) {
        int nnz = 3 * n - 2;
        Csr c = new Csr();
        c.n = n;
        c.vals = new double[nnz];
        c.cols = new int[nnz];
        c.rptr = new int[n + 1];
        int pos = 0;
        for (int i = 0; i < n; i++) {
            if (i > 0) { c.vals[pos] = -1.0; c.cols[pos] = i - 1; pos++; }
            c.vals[pos] = 4.0; c.cols[pos] = i; pos++;
            if (i + 1 < n) { c.vals[pos] = -1.0; c.cols[pos] = i + 1; pos++; }
            c.rptr[i + 1] = pos;
        }
        return c;
    }

    static double[] csrCgSolve(Csr a, double[] b, double tol, int maxIter) {
        int n = a.n;
        double[] x = new double[n];
        double[] r = Arrays.copyOf(b, n);
        double[] p = Arrays.copyOf(r, n);
        double[] ap = new double[n];
        double rsOld = 0.0;
        for (int i = 0; i < n; i++) rsOld += r[i] * r[i];
        if (Math.sqrt(rsOld) <= tol) return x;
        for (int iter = 0; iter < maxIter; iter++) {
            for (int row = 0; row < n; row++) {
                double acc = 0.0;
                int st = a.rptr[row], en = a.rptr[row + 1];
                for (int k = st; k < en; k++) acc += a.vals[k] * p[a.cols[k]];
                ap[row] = acc;
            }
            double pAp = 0.0;
            for (int i = 0; i < n; i++) pAp += p[i] * ap[i];
            if (Math.abs(pAp) < 1e-30) break;
            double alpha = rsOld / pAp;
            double rsNew = 0.0;
            for (int i = 0; i < n; i++) {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                rsNew += r[i] * r[i];
            }
            if (Math.sqrt(rsNew) <= tol) break;
            double beta = rsNew / rsOld;
            for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
            rsOld = rsNew;
        }
        return x;
    }

    static double broadcastAddSum(double[] m, double[] bias, int rows, int cols) {
        double[] out = new double[rows * cols];
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            for (int j = 0; j < cols; j++) out[base + j] = m[base + j] + bias[j];
        }
        double s = 0.0;
        for (double v : out) s += v;
        return s;
    }

    static void emitSample(String id, long dtUs, double chk) {
        System.out.printf("SAMPLE %s %d %.6f%n", id, dtUs, chk);
    }

    public static void main(String[] args) {
        Lcg rng = new Lcg(42);

        double[] a256 = rng.fill(256 * 256);
        double[] b256 = rng.fill(256 * 256);
        for (int w = 0; w < 6; w++) { sink += gemm(a256, b256, 256)[0]; }
        for (int s = 0; s < 7; s++) {
            long t0 = System.nanoTime();
            double[] c = gemm(a256, b256, 256);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = c[0] + c[128 * 256 + 128] + c[255 * 256 + 255];
            emitSample("gemm_256", dt, chk);
        }

        double[] a512 = rng.fill(512 * 512);
        double[] b512 = rng.fill(512 * 512);
        for (int w = 0; w < 3; w++) { sink += gemm(a512, b512, 512)[0]; }
        for (int s = 0; s < 5; s++) {
            long t0 = System.nanoTime();
            double[] c = gemm(a512, b512, 512);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = c[0] + c[256 * 512 + 256] + c[511 * 512 + 511];
            emitSample("gemm_512", dt, chk);
        }

        double[] lu256 = Arrays.copyOf(a256, a256.length);
        for (int i = 0; i < 256; i++) lu256[i * 256 + i] += 12.0;
        double[] rhs256 = rng.fill(256);
        for (int w = 0; w < 8; w++) { sink += luSolve(lu256, rhs256, 256)[0]; }
        for (int s = 0; s < 9; s++) {
            long t0 = System.nanoTime();
            double[] x = luSolve(lu256, rhs256, 256);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = x[0] + x[128] + x[255];
            emitSample("lu_solve_256", dt, chk);
        }

        double[] sig16k = rng.fill(16384);
        for (int w = 0; w < 10; w++) { sink += fftRadix2(sig16k)[0][0]; }
        for (int s = 0; s < 11; s++) {
            long t0 = System.nanoTime();
            double[][] sp = fftRadix2(sig16k);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = sp[0][0] + sp[0][17] + sp[1][17];
            emitSample("fft_1d_16384", dt, chk);
        }

        double[] sig64k = rng.fill(65536);
        for (int w = 0; w < 6; w++) { sink += fftRadix2(sig64k)[0][0]; }
        for (int s = 0; s < 9; s++) {
            long t0 = System.nanoTime();
            double[][] sp = fftRadix2(sig64k);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = sp[0][0] + sp[0][17] + sp[1][17];
            emitSample("fft_1d_65536", dt, chk);
        }

        Csr sp4096 = buildTridiagCsr(4096);
        double[] b4096 = new double[4096];
        Arrays.fill(b4096, 1.0);
        for (int w = 0; w < 10; w++) { sink += csrCgSolve(sp4096, b4096, 1e-10, 500)[0]; }
        for (int s = 0; s < 11; s++) {
            long t0 = System.nanoTime();
            double[] x = csrCgSolve(sp4096, b4096, 1e-10, 500);
            long dt = (System.nanoTime() - t0) / 1000L;
            double chk = x[0] + x[2048] + x[4095];
            emitSample("sparse_cg_4096", dt, chk);
        }

        double[] m500k = rng.fill(500 * 1000);
        double[] bias500k = rng.fill(1000);
        for (int w = 0; w < 10; w++) { sink += broadcastAddSum(m500k, bias500k, 500, 1000); }
        for (int s = 0; s < 11; s++) {
            long t0 = System.nanoTime();
            double chk = broadcastAddSum(m500k, bias500k, 500, 1000);
            long dt = (System.nanoTime() - t0) / 1000L;
            emitSample("bcast_reduce_500k", dt, chk);
        }
    }
}
