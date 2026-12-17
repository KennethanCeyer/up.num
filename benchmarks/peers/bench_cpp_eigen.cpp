// Fair peer-library numerical benchmark target: C++20 Eigen 3.4 + OpenBLAS + FFTW3 (-O3 -march=native).
// Emits machine-readable lines:
//   VERSION <string>
//   METRIC <id> <median_ms> <p95_ms> <checksum> <rel_err>
//   RSS_MB <mb>

#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <cblas.h>
#include <fftw3.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Lcg {
    int64_t state;
    explicit Lcg(int64_t seed) : state(seed) {}
    double next() {
        state = (state * 1103515245LL + 12345LL) & 2147483647LL;
        return static_cast<double>(state) / 1073741824.0 - 1.0;
    }
    std::vector<double> fillVec(size_t n) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = next();
        return v;
    }
    Eigen::MatrixXd fillMat(int r, int c) {
        Eigen::MatrixXd m(r, c);
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < c; ++j) {
                m(i, j) = next();
            }
        }
        return m;
    }
};

static volatile double g_sink = 0.0;

static void emitMetric(const char* id, std::vector<double>& samplesMs, double chk, double relErr = 0.0) {
    std::sort(samplesMs.begin(), samplesMs.end());
    size_t n = samplesMs.size();
    double med = (n % 2 == 1) ? samplesMs[n / 2] : 0.5 * (samplesMs[n / 2 - 1] + samplesMs[n / 2]);
    size_t p95Idx = std::min(n - 1, static_cast<size_t>((n - 1) * 0.95));
    double p95 = samplesMs[p95Idx];
    std::printf("METRIC %s %.4f %.4f %.8f %.12f\n", id, med, p95, chk, relErr);
}

int main() {
    std::printf("VERSION C++ Eigen %d.%d.%d + OpenBLAS + FFTW3\n",
                EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION);

    using clk = std::chrono::steady_clock;
    auto msSince = [](clk::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };

    // 1. Dense GEMM 256x256 via OpenBLAS cblas_dgemm
    {
        Lcg r(101);
        auto a = r.fillVec(256 * 256);
        auto b = r.fillVec(256 * 256);
        std::vector<double> c(256 * 256, 0.0);
        for (int w = 0; w < 3; ++w) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256,
                        1.0, a.data(), 256, b.data(), 256, 0.0, c.data(), 256);
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 256, 256, 256,
                        1.0, a.data(), 256, b.data(), 256, 0.0, c.data(), 256);
            ts.push_back(msSince(t0));
            g_sink += c[0];
        }
        double chk = c[0] + c[128 * 256 + 128] + c[255 * 256 + 255];
        emitMetric("gemm_256", ts, chk);
    }

    // 2. Dense GEMM 512x512 via OpenBLAS cblas_dgemm
    {
        Lcg r(102);
        auto a = r.fillVec(512 * 512);
        auto b = r.fillVec(512 * 512);
        std::vector<double> c(512 * 512, 0.0);
        for (int w = 0; w < 2; ++w) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 512, 512, 512,
                        1.0, a.data(), 512, b.data(), 512, 0.0, c.data(), 512);
        }
        std::vector<double> ts;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clk::now();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 512, 512, 512,
                        1.0, a.data(), 512, b.data(), 512, 0.0, c.data(), 512);
            ts.push_back(msSince(t0));
            g_sink += c[0];
        }
        double chk = c[0] + c[256 * 512 + 256] + c[511 * 512 + 511];
        emitMetric("gemm_512", ts, chk);
    }

    // 3. LU Linear Solve 256x256 via Eigen::PartialPivLU
    {
        Lcg r(103);
        Eigen::MatrixXd a = r.fillMat(256, 256);
        a += 20.0 * Eigen::MatrixXd::Identity(256, 256);
        Eigen::VectorXd b(256);
        for (int i = 0; i < 256; ++i) b(i) = r.next();
        Eigen::VectorXd x(256);
        for (int w = 0; w < 3; ++w) {
            x = a.partialPivLu().solve(b);
            g_sink += x(0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            x = a.partialPivLu().solve(b);
            ts.push_back(msSince(t0));
            g_sink += x(0);
        }
        double err = (a * x - b).norm() / b.norm();
        emitMetric("lu_solve_256", ts, x(0) + x(128) + x(255), err);
    }

    // 4. Cholesky Factorization 256x256 via Eigen::LLT
    {
        Lcg r(104);
        Eigen::MatrixXd m = r.fillMat(256, 256);
        Eigen::MatrixXd spd = m.transpose() * m + 10.0 * Eigen::MatrixXd::Identity(256, 256);
        Eigen::MatrixXd L;
        for (int w = 0; w < 3; ++w) {
            Eigen::LLT<Eigen::MatrixXd> llt(spd);
            L = llt.matrixL();
            g_sink += L(0, 0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            Eigen::LLT<Eigen::MatrixXd> llt(spd);
            L = llt.matrixL();
            ts.push_back(msSince(t0));
            g_sink += L(0, 0);
        }
        double err = (L * L.transpose() - spd).norm() / spd.norm();
        emitMetric("cholesky_256", ts, L(0, 0) + L(128, 128) + L(255, 255) + L(255, 0), err);
    }

    // 5. QR Factorization 128x128 via Eigen::HouseholderQR
    {
        Lcg r(105);
        Eigen::MatrixXd a = r.fillMat(128, 128);
        Eigen::MatrixXd Q, R;
        for (int w = 0; w < 3; ++w) {
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(a);
            Q = qr.householderQ();
            R = qr.matrixQR().triangularView<Eigen::Upper>();
            g_sink += R(0, 0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(a);
            Q = qr.householderQ();
            R = qr.matrixQR().triangularView<Eigen::Upper>();
            ts.push_back(msSince(t0));
            g_sink += R(0, 0);
        }
        double diagSum = 0.0;
        for (int i = 0; i < 128; ++i) diagSum += std::abs(R(i, i));
        double err = (Q * R - a).norm() / a.norm();
        emitMetric("qr_128", ts, diagSum, err);
    }

    // 6. Thin SVD 64x64 via Eigen::BDCSVD
    {
        Lcg r(106);
        Eigen::MatrixXd a = r.fillMat(64, 64);
        Eigen::VectorXd s;
        Eigen::MatrixXd u, v;
        for (int w = 0; w < 2; ++w) {
            Eigen::BDCSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
            s = svd.singularValues();
            g_sink += s(0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clk::now();
            Eigen::BDCSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
            s = svd.singularValues();
            u = svd.matrixU();
            v = svd.matrixV();
            ts.push_back(msSince(t0));
            g_sink += s(0);
        }
        double err = (u * s.asDiagonal() * v.transpose() - a).norm() / a.norm();
        emitMetric("svd_64", ts, s.sum() + s.minCoeff() + s.maxCoeff(), err);
    }

    // 7. Symmetric Eigendecomposition 64x64 via Eigen::SelfAdjointEigenSolver
    {
        Lcg r(107);
        Eigen::MatrixXd m = r.fillMat(64, 64);
        Eigen::MatrixXd sym = m + m.transpose();
        Eigen::VectorXd vals;
        Eigen::MatrixXd vecs;
        for (int w = 0; w < 2; ++w) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(sym);
            vals = es.eigenvalues();
            g_sink += vals(0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clk::now();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(sym);
            vals = es.eigenvalues();
            vecs = es.eigenvectors();
            ts.push_back(msSince(t0));
            g_sink += vals(0);
        }
        Eigen::MatrixXd vl = vecs * vals.asDiagonal();
        double err = (sym * vecs - vl).norm() / vl.norm();
        emitMetric("eigh_64", ts, vals.minCoeff() + vals.maxCoeff() + vals.squaredNorm(), err);
    }

    // 8. 1D FFT 16,384 via FFTW3
    {
        Lcg r(108);
        auto sig = r.fillVec(16384);
        fftw_complex* in = fftw_alloc_complex(16384);
        fftw_complex* out = fftw_alloc_complex(16384);
        fftw_plan plan = fftw_plan_dft_1d(16384, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        for (int i = 0; i < 16384; ++i) {
            in[i][0] = sig[i];
            in[i][1] = 0.0;
        }
        for (int w = 0; w < 3; ++w) {
            fftw_execute(plan);
            g_sink += out[0][0];
        }
        std::vector<double> ts;
        for (int it = 0; it < 11; ++it) {
            auto t0 = clk::now();
            fftw_execute(plan);
            ts.push_back(msSince(t0));
            g_sink += out[0][0];
        }
        double chk = out[0][0] + out[17][0] + out[17][1];
        emitMetric("fft_1d_16384", ts, chk);
        fftw_destroy_plan(plan);
        fftw_free(in);
        fftw_free(out);
    }

    // 9. 1D FFT 65,536 via FFTW3
    {
        Lcg r(109);
        auto sig = r.fillVec(65536);
        fftw_complex* in = fftw_alloc_complex(65536);
        fftw_complex* out = fftw_alloc_complex(65536);
        fftw_plan plan = fftw_plan_dft_1d(65536, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        for (int i = 0; i < 65536; ++i) {
            in[i][0] = sig[i];
            in[i][1] = 0.0;
        }
        for (int w = 0; w < 2; ++w) {
            fftw_execute(plan);
            g_sink += out[0][0];
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            fftw_execute(plan);
            ts.push_back(msSince(t0));
            g_sink += out[0][0];
        }
        double chk = out[0][0] + out[17][0] + out[17][1];
        emitMetric("fft_1d_65536", ts, chk);
        fftw_destroy_plan(plan);
        fftw_free(in);
        fftw_free(out);
    }

    // 10. 2D FFT 256x256 via FFTW3
    {
        Lcg r(110);
        auto img = r.fillVec(256 * 256);
        fftw_complex* in = fftw_alloc_complex(256 * 256);
        fftw_complex* out = fftw_alloc_complex(256 * 256);
        fftw_plan plan = fftw_plan_dft_2d(256, 256, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        for (int i = 0; i < 256 * 256; ++i) {
            in[i][0] = img[i];
            in[i][1] = 0.0;
        }
        for (int w = 0; w < 2; ++w) {
            fftw_execute(plan);
            g_sink += out[0][0];
        }
        std::vector<double> ts;
        for (int it = 0; it < 7; ++it) {
            auto t0 = clk::now();
            fftw_execute(plan);
            ts.push_back(msSince(t0));
            g_sink += out[0][0];
        }
        double chk = out[0][0] + out[7 * 256 + 13][0] + out[7 * 256 + 13][1];
        emitMetric("fft_2d_256", ts, chk);
        fftw_destroy_plan(plan);
        fftw_free(in);
        fftw_free(out);
    }

    // 11. Broadcast Add + Sum Reduction 500K via Eigen expression templates
    {
        Lcg r(111);
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> m(500, 1000);
        for (int i = 0; i < 500; ++i)
            for (int j = 0; j < 1000; ++j)
                m(i, j) = r.next();
        Eigen::RowVectorXd bias(1000);
        for (int j = 0; j < 1000; ++j) bias(j) = r.next();
        double chk = 0.0;
        for (int w = 0; w < 3; ++w) {
            chk = (m.rowwise() + bias).sum();
            g_sink += chk;
        }
        std::vector<double> ts;
        for (int it = 0; it < 11; ++it) {
            auto t0 = clk::now();
            chk = (m.rowwise() + bias).sum();
            ts.push_back(msSince(t0));
            g_sink += chk;
        }
        emitMetric("bcast_reduce_500k", ts, chk);
    }

    // 12. 5-Op Fused Elementwise Chain + Sum 1M via Eigen ArrayXd expression templates
    {
        Lcg r(112);
        Eigen::ArrayXd a(1000000), b(1000000);
        for (int i = 0; i < 1000000; ++i) a(i) = r.next();
        for (int i = 0; i < 1000000; ++i) b(i) = r.next();
        double chk = 0.0;
        for (int w = 0; w < 3; ++w) {
            chk = (((a - 0.1) * 1.25 + b).max(-2.0).min(2.0).max(0.0)).sum();
            g_sink += chk;
        }
        std::vector<double> ts;
        for (int it = 0; it < 9; ++it) {
            auto t0 = clk::now();
            chk = (((a - 0.1) * 1.25 + b).max(-2.0).min(2.0).max(0.0)).sum();
            ts.push_back(msSince(t0));
            g_sink += chk;
        }
        emitMetric("fused_chain_1m", ts, chk);
    }

    // 13. CSR Sparse Conjugate Gradient 4,096 via Eigen::SparseMatrix + Eigen::ConjugateGradient
    {
        const int n = 4096;
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(3 * n);
        for (int i = 0; i < n; ++i) {
            if (i > 0) triplets.emplace_back(i, i - 1, -1.0);
            triplets.emplace_back(i, i, 4.0);
            if (i + 1 < n) triplets.emplace_back(i, i + 1, -1.0);
        }
        Eigen::SparseMatrix<double, Eigen::RowMajor> sp(n, n);
        sp.setFromTriplets(triplets.begin(), triplets.end());
        sp.makeCompressed();
        Eigen::VectorXd b = Eigen::VectorXd::Ones(n);

        Eigen::ConjugateGradient<Eigen::SparseMatrix<double, Eigen::RowMajor>,
                                 Eigen::Lower | Eigen::Upper,
                                 Eigen::IdentityPreconditioner> cg;
        cg.setTolerance(1e-10 / 64.0);
        cg.setMaxIterations(500);
        cg.compute(sp);

        Eigen::VectorXd x(n);
        for (int w = 0; w < 3; ++w) {
            x = cg.solve(b);
            g_sink += x(0);
        }
        std::vector<double> ts;
        for (int it = 0; it < 11; ++it) {
            auto t0 = clk::now();
            x = cg.solve(b);
            ts.push_back(msSince(t0));
            g_sink += x(0);
        }
        double err = (sp * x - b).norm() / b.norm();
        emitMetric("sparse_cg_4096", ts, x(0) + x(2048) + x(4095), err);
    }

    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    std::printf("RSS_MB %.2f\n", static_cast<double>(ru.ru_maxrss) / 1024.0);
    return 0;
}
