// Cross-language benchmark suite: C++20 (-O3 -march=native).
// Identical deterministic inputs, algorithms, and checksum verification.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr double PI = 3.14159265358979323846;

struct Lcg {
    int64_t state;
    explicit Lcg(int64_t seed) : state(seed) {}
    double nextFloat() {
        state = (state * 1103515245LL + 12345LL) & 2147483647LL;
        return static_cast<double>(state) / 1073741824.0 - 1.0;
    }
    std::vector<double> fill(size_t n) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = nextFloat();
        return v;
    }
};

static int64_t nowUs() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

static std::vector<double> gemm(const std::vector<double>& a, const std::vector<double>& b, int n) {
    std::vector<double> c(static_cast<size_t>(n) * n, 0.0);
    constexpr int BS = 32;
    for (int ib = 0; ib < n; ib += BS) {
        int iEnd = std::min(ib + BS, n);
        for (int pb = 0; pb < n; pb += BS) {
            int pEnd = std::min(pb + BS, n);
            for (int i = ib; i < iEnd; ++i) {
                const double* aRow = &a[static_cast<size_t>(i) * n];
                double* cRow = &c[static_cast<size_t>(i) * n];
                for (int p = pb; p < pEnd; ++p) {
                    double aip = aRow[p];
                    const double* bRow = &b[static_cast<size_t>(p) * n];
                    for (int j = 0; j < n; ++j) {
                        cRow[j] += aip * bRow[j];
                    }
                }
            }
        }
    }
    return c;
}

static std::vector<double> luSolve(const std::vector<double>& aIn, const std::vector<double>& b, int n) {
    std::vector<double> lu = aIn;
    std::vector<int> piv(n);
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int pRow = k;
        double maxVal = std::fabs(lu[static_cast<size_t>(k) * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(lu[static_cast<size_t>(i) * n + k]);
            if (v > maxVal) { maxVal = v; pRow = i; }
        }
        if (pRow != k) {
            std::swap(piv[k], piv[pRow]);
            for (int j = 0; j < n; ++j) {
                std::swap(lu[static_cast<size_t>(k) * n + j], lu[static_cast<size_t>(pRow) * n + j]);
            }
        }
        double diag = lu[static_cast<size_t>(k) * n + k];
        for (int i = k + 1; i < n; ++i) {
            double lik = lu[static_cast<size_t>(i) * n + k] / diag;
            lu[static_cast<size_t>(i) * n + k] = lik;
            double* rowI = &lu[static_cast<size_t>(i) * n];
            const double* rowK = &lu[static_cast<size_t>(k) * n];
            for (int j = k + 1; j < n; ++j) {
                rowI[j] -= lik * rowK[j];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[piv[i]];
        const double* rowI = &lu[static_cast<size_t>(i) * n];
        for (int j = 0; j < i; ++j) s -= rowI[j] * y[j];
        y[i] = s;
    }
    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        const double* rowI = &lu[static_cast<size_t>(i) * n];
        for (int j = i + 1; j < n; ++j) s -= rowI[j] * x[j];
        x[i] = s / rowI[i];
    }
    return x;
}

static void fftRadix2(const std::vector<double>& x, std::vector<double>& re, std::vector<double>& im) {
    int n = static_cast<int>(x.size());
    re = x;
    im.assign(n, 0.0);
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int size = 2; size <= n; size <<= 1) {
        int half = size >> 1;
        double ang = -2.0 * PI / static_cast<double>(size);
        double wLenRe = std::cos(ang);
        double wLenIm = std::sin(ang);
        for (int i = 0; i < n; i += size) {
            double wRe = 1.0, wIm = 0.0;
            for (int k = 0; k < half; ++k) {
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

struct Csr {
    int n;
    std::vector<double> vals;
    std::vector<int> cols;
    std::vector<int> rptr;
};

static Csr buildTridiagCsr(int n) {
    Csr csr;
    csr.n = n;
    csr.rptr.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        if (i > 0) { csr.vals.push_back(-1.0); csr.cols.push_back(i - 1); }
        csr.vals.push_back(4.0); csr.cols.push_back(i);
        if (i + 1 < n) { csr.vals.push_back(-1.0); csr.cols.push_back(i + 1); }
        csr.rptr[i + 1] = static_cast<int>(csr.vals.size());
    }
    return csr;
}

static std::vector<double> csrCgSolve(const Csr& a, const std::vector<double>& b, double tol, int maxIter) {
    int n = a.n;
    std::vector<double> x(n, 0.0);
    std::vector<double> r = b;
    std::vector<double> p = r;
    std::vector<double> ap(n, 0.0);
    double rsOld = 0.0;
    for (int i = 0; i < n; ++i) rsOld += r[i] * r[i];
    if (std::sqrt(rsOld) <= tol) return x;
    for (int iter = 0; iter < maxIter; ++iter) {
        for (int row = 0; row < n; ++row) {
            double acc = 0.0;
            for (int k = a.rptr[row]; k < a.rptr[row + 1]; ++k) {
                acc += a.vals[k] * p[a.cols[k]];
            }
            ap[row] = acc;
        }
        double pAp = 0.0;
        for (int i = 0; i < n; ++i) pAp += p[i] * ap[i];
        if (std::fabs(pAp) < 1e-30) break;
        double alpha = rsOld / pAp;
        double rsNew = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rsNew += r[i] * r[i];
        }
        if (std::sqrt(rsNew) <= tol) break;
        double beta = rsNew / rsOld;
        for (int i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
        rsOld = rsNew;
    }
    return x;
}

static double broadcastAddSum(const std::vector<double>& m, const std::vector<double>& bias, int rows, int cols) {
    std::vector<double> out(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i) {
        const double* mRow = &m[static_cast<size_t>(i) * cols];
        double* oRow = &out[static_cast<size_t>(i) * cols];
        for (int j = 0; j < cols; ++j) oRow[j] = mRow[j] + bias[j];
    }
    double s = 0.0;
    for (double v : out) s += v;
    return s;
}

static void emitSample(const char* id, int64_t dt, double chk) {
    std::printf("SAMPLE %s %lld %.6f\n", id, static_cast<long long>(dt), chk);
}

int main() {
    Lcg rng(42);
    volatile double sink = 0.0;

    auto a256 = rng.fill(256 * 256);
    auto b256 = rng.fill(256 * 256);
    for (int w = 0; w < 2; ++w) { auto c = gemm(a256, b256, 256); sink += c[0]; }
    for (int s = 0; s < 7; ++s) {
        int64_t t0 = nowUs();
        auto c = gemm(a256, b256, 256);
        int64_t dt = nowUs() - t0;
        double chk = c[0] + c[128 * 256 + 128] + c[255 * 256 + 255];
        emitSample("gemm_256", dt, chk);
    }

    auto a512 = rng.fill(512 * 512);
    auto b512 = rng.fill(512 * 512);
    for (int w = 0; w < 1; ++w) { auto c = gemm(a512, b512, 512); sink += c[0]; }
    for (int s = 0; s < 5; ++s) {
        int64_t t0 = nowUs();
        auto c = gemm(a512, b512, 512);
        int64_t dt = nowUs() - t0;
        double chk = c[0] + c[256 * 512 + 256] + c[511 * 512 + 511];
        emitSample("gemm_512", dt, chk);
    }

    auto lu256 = a256;
    for (int i = 0; i < 256; ++i) lu256[i * 256 + i] += 12.0;
    auto rhs256 = rng.fill(256);
    for (int w = 0; w < 2; ++w) { auto x = luSolve(lu256, rhs256, 256); sink += x[0]; }
    for (int s = 0; s < 9; ++s) {
        int64_t t0 = nowUs();
        auto x = luSolve(lu256, rhs256, 256);
        int64_t dt = nowUs() - t0;
        double chk = x[0] + x[128] + x[255];
        emitSample("lu_solve_256", dt, chk);
    }

    auto sig16k = rng.fill(16384);
    std::vector<double> re, im;
    for (int w = 0; w < 3; ++w) { fftRadix2(sig16k, re, im); sink += re[0]; }
    for (int s = 0; s < 11; ++s) {
        int64_t t0 = nowUs();
        fftRadix2(sig16k, re, im);
        int64_t dt = nowUs() - t0;
        double chk = re[0] + re[17] + im[17];
        emitSample("fft_1d_16384", dt, chk);
    }

    auto sig64k = rng.fill(65536);
    for (int w = 0; w < 2; ++w) { fftRadix2(sig64k, re, im); sink += re[0]; }
    for (int s = 0; s < 9; ++s) {
        int64_t t0 = nowUs();
        fftRadix2(sig64k, re, im);
        int64_t dt = nowUs() - t0;
        double chk = re[0] + re[17] + im[17];
        emitSample("fft_1d_65536", dt, chk);
    }

    auto sp4096 = buildTridiagCsr(4096);
    std::vector<double> b4096(4096, 1.0);
    for (int w = 0; w < 3; ++w) { auto x = csrCgSolve(sp4096, b4096, 1e-10, 500); sink += x[0]; }
    for (int s = 0; s < 11; ++s) {
        int64_t t0 = nowUs();
        auto x = csrCgSolve(sp4096, b4096, 1e-10, 500);
        int64_t dt = nowUs() - t0;
        double chk = x[0] + x[2048] + x[4095];
        emitSample("sparse_cg_4096", dt, chk);
    }

    auto m500k = rng.fill(500 * 1000);
    auto bias500k = rng.fill(1000);
    for (int w = 0; w < 3; ++w) { sink += broadcastAddSum(m500k, bias500k, 500, 1000); }
    for (int s = 0; s < 11; ++s) {
        int64_t t0 = nowUs();
        double chk = broadcastAddSum(m500k, bias500k, 500, 1000);
        int64_t dt = nowUs() - t0;
        emitSample("bcast_reduce_500k", dt, chk);
    }
    (void)sink;
    return 0;
}
