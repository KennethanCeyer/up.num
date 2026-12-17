// Fair peer-library numerical benchmark target: Rust faer 0.19 + ndarray 0.16 + rustfft 6.2 (--release).
// Emits machine-readable lines:
//   VERSION <string>
//   METRIC <id> <median_ms> <p95_ms> <checksum> <rel_err>

use faer::prelude::*;
use faer::sparse::SparseColMat;
use faer::{Parallelism, Side};
use ndarray::{Array1, Array2, Zip};
use rustfft::{num_complex::Complex, FftPlanner};
use std::hint::black_box;
use std::time::Instant;

struct Lcg {
    state: i64,
}

impl Lcg {
    fn new(seed: i64) -> Self {
        Self { state: seed }
    }
    fn next(&mut self) -> f64 {
        self.state = (self.state * 1103515245 + 12345) & 2147483647;
        (self.state as f64) / 1073741824.0 - 1.0
    }
    fn fill_vec(&mut self, n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next());
        }
        out
    }
    fn fill_mat(&mut self, rows: usize, cols: usize) -> Mat<f64> {
        let data = self.fill_vec(rows * cols);
        Mat::<f64>::from_fn(rows, cols, |i, j| data[i * cols + j])
    }
}

fn emit_metric(id: &str, samples_ms: &mut [f64], chk: f64, rel_err: f64) {
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let med = if n % 2 == 1 {
        samples_ms[n / 2]
    } else {
        0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2])
    };
    let p95_idx = ((n - 1) as f64 * 0.95).floor() as usize;
    let p95 = samples_ms[p95_idx.min(n - 1)];
    println!("METRIC {} {:.4} {:.4} {:.8} {:.12}", id, med, p95, chk, rel_err);
}

fn frob_rel_err(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let d = a.read(i, j) - b.read(i, j);
            let bv = b.read(i, j);
            num += d * d;
            den += bv * bv;
        }
    }
    if den <= 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn sparse_cg_faer(sp: &SparseColMat<usize, f64>, b: &Mat<f64>, tol: f64, max_iter: usize) -> Mat<f64> {
    let n = b.nrows();
    let mut x = Mat::<f64>::zeros(n, 1);
    let mut r = b.clone();
    let mut p = b.clone();
    let mut ap = Mat::<f64>::zeros(n, 1);

    let mut rs_old = 0.0_f64;
    for i in 0..n {
        let v = r.read(i, 0);
        rs_old += v * v;
    }
    let tol_sq = tol * tol;
    if rs_old <= tol_sq {
        return x;
    }

    for _ in 0..max_iter {
        faer::sparse::linalg::matmul::sparse_dense_matmul(
            ap.as_mut(),
            sp.as_ref(),
            p.as_ref(),
            None,
            1.0,
            Parallelism::None,
        );
        let mut p_ap = 0.0_f64;
        for i in 0..n {
            p_ap += p.read(i, 0) * ap.read(i, 0);
        }
        if p_ap.abs() < 1e-30 {
            break;
        }
        let alpha = rs_old / p_ap;
        let mut rs_new = 0.0_f64;
        for i in 0..n {
            let xi = x.read(i, 0) + alpha * p.read(i, 0);
            let ri = r.read(i, 0) - alpha * ap.read(i, 0);
            x.write(i, 0, xi);
            r.write(i, 0, ri);
            rs_new += ri * ri;
        }
        if rs_new <= tol_sq {
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            let pi = r.read(i, 0) + beta * p.read(i, 0);
            p.write(i, 0, pi);
        }
        rs_old = rs_new;
    }
    x
}

fn main() {
    faer::set_global_parallelism(Parallelism::None);
    println!("VERSION Rust faer 0.19 + ndarray 0.16 + rustfft 6.2");

    // 1. Dense GEMM 256x256 via faer
    {
        let mut r = Lcg::new(101);
        let a = r.fill_mat(256, 256);
        let b = r.fill_mat(256, 256);
        for _ in 0..3 {
            black_box(&a * &b);
        }
        let mut ts = Vec::with_capacity(9);
        let mut c = Mat::<f64>::zeros(1, 1);
        for _ in 0..9 {
            let t0 = Instant::now();
            c = black_box(&a * &b);
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let chk = c.read(0, 0) + c.read(128, 128) + c.read(255, 255);
        emit_metric("gemm_256", &mut ts, chk, 0.0);
    }

    // 2. Dense GEMM 512x512 via faer
    {
        let mut r = Lcg::new(102);
        let a = r.fill_mat(512, 512);
        let b = r.fill_mat(512, 512);
        for _ in 0..2 {
            black_box(&a * &b);
        }
        let mut ts = Vec::with_capacity(7);
        let mut c = Mat::<f64>::zeros(1, 1);
        for _ in 0..7 {
            let t0 = Instant::now();
            c = black_box(&a * &b);
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let chk = c.read(0, 0) + c.read(256, 256) + c.read(511, 511);
        emit_metric("gemm_512", &mut ts, chk, 0.0);
    }

    // 3. LU Linear Solve 256x256 via faer PartialPivLu
    {
        let mut r = Lcg::new(103);
        let mut a = r.fill_mat(256, 256);
        for i in 0..256 {
            a.write(i, i, a.read(i, i) + 20.0);
        }
        let b = r.fill_mat(256, 1);
        for _ in 0..3 {
            let lu = a.partial_piv_lu();
            black_box(lu.solve(b.as_ref()));
        }
        let mut ts = Vec::with_capacity(9);
        let mut x = Mat::<f64>::zeros(256, 1);
        for _ in 0..9 {
            let t0 = Instant::now();
            let lu = a.partial_piv_lu();
            x = black_box(lu.solve(b.as_ref()));
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let err = frob_rel_err(&(&a * &x), &b);
        let chk = x.read(0, 0) + x.read(128, 0) + x.read(255, 0);
        emit_metric("lu_solve_256", &mut ts, chk, err);
    }

    // 4. Cholesky Factorization 256x256 via faer Cholesky
    {
        let mut r = Lcg::new(104);
        let m = r.fill_mat(256, 256);
        let mut spd = m.transpose() * m.as_ref();
        for i in 0..256 {
            spd.write(i, i, spd.read(i, i) + 10.0);
        }
        for _ in 0..3 {
            let chol = spd.cholesky(Side::Lower).unwrap();
            black_box(chol.compute_l());
        }
        let mut ts = Vec::with_capacity(9);
        let mut l = Mat::<f64>::zeros(256, 256);
        for _ in 0..9 {
            let t0 = Instant::now();
            let chol = spd.cholesky(Side::Lower).unwrap();
            l = black_box(chol.compute_l());
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let err = frob_rel_err(&(l.as_ref() * l.transpose()), &spd);
        let chk = l.read(0, 0) + l.read(128, 128) + l.read(255, 255) + l.read(255, 0);
        emit_metric("cholesky_256", &mut ts, chk, err);
    }

    // 5. QR Factorization 128x128 via faer Qr
    {
        let mut r = Lcg::new(105);
        let a = r.fill_mat(128, 128);
        for _ in 0..3 {
            let qr = a.qr();
            black_box((qr.compute_q(), qr.compute_r()));
        }
        let mut ts = Vec::with_capacity(9);
        let mut q = Mat::<f64>::zeros(128, 128);
        let mut r_mat = Mat::<f64>::zeros(128, 128);
        for _ in 0..9 {
            let t0 = Instant::now();
            let qr = a.qr();
            q = black_box(qr.compute_q());
            r_mat = black_box(qr.compute_r());
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let mut diag_sum = 0.0_f64;
        for i in 0..128 {
            diag_sum += r_mat.read(i, i).abs();
        }
        let err = frob_rel_err(&(&q * &r_mat), &a);
        emit_metric("qr_128", &mut ts, diag_sum, err);
    }

    // 6. Thin SVD 64x64 via faer ThinSvd
    {
        let mut r = Lcg::new(106);
        let a = r.fill_mat(64, 64);
        for _ in 0..2 {
            black_box(a.thin_svd());
        }
        let mut ts = Vec::with_capacity(7);
        let mut sv = a.thin_svd();
        for _ in 0..7 {
            let t0 = Instant::now();
            sv = black_box(a.thin_svd());
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let s = sv.s_diagonal();
        let u = sv.u();
        let v = sv.v();
        let mut s_sum = 0.0_f64;
        let mut s_min = s.read(0);
        let mut s_max = s.read(0);
        for i in 0..64 {
            let val = s.read(i);
            s_sum += val;
            if val < s_min {
                s_min = val;
            }
            if val > s_max {
                s_max = val;
            }
        }
        let us = Mat::<f64>::from_fn(64, 64, |i, j| u.read(i, j) * s.read(j));
        let err = frob_rel_err(&(us.as_ref() * v.transpose()), &a);
        emit_metric("svd_64", &mut ts, s_sum + s_min + s_max, err);
    }

    // 7. Symmetric Eigendecomposition 64x64 via faer SelfAdjointEigendecomposition
    {
        let mut r = Lcg::new(107);
        let m = r.fill_mat(64, 64);
        let sym = m.as_ref() + m.transpose();
        for _ in 0..2 {
            black_box(sym.selfadjoint_eigendecomposition(Side::Lower));
        }
        let mut ts = Vec::with_capacity(7);
        let mut eg = sym.selfadjoint_eigendecomposition(Side::Lower);
        for _ in 0..7 {
            let t0 = Instant::now();
            eg = black_box(sym.selfadjoint_eigendecomposition(Side::Lower));
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let vals = eg.s().column_vector();
        let vecs = eg.u();
        let mut e_min = vals.read(0);
        let mut e_max = vals.read(0);
        let mut e_sq = 0.0_f64;
        for i in 0..64 {
            let v = vals.read(i);
            e_sq += v * v;
            if v < e_min {
                e_min = v;
            }
            if v > e_max {
                e_max = v;
            }
        }
        let sv = sym.as_ref() * vecs;
        let vl = Mat::<f64>::from_fn(64, 64, |i, j| vecs.read(i, j) * vals.read(j));
        let err = frob_rel_err(&sv, &vl);
        emit_metric("eigh_64", &mut ts, e_min + e_max + e_sq, err);
    }

    // 8. 1D FFT 16,384 via rustfft
    {
        let mut r = Lcg::new(108);
        let sig = r.fill_vec(16384);
        let src: Vec<Complex<f64>> = sig.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(16384);
        let mut buf = src.clone();
        let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        for _ in 0..3 {
            buf.copy_from_slice(&src);
            fft.process_with_scratch(&mut buf, &mut scratch);
            black_box(buf[0]);
        }
        let mut ts = Vec::with_capacity(11);
        for _ in 0..11 {
            buf.copy_from_slice(&src);
            let t0 = Instant::now();
            fft.process_with_scratch(&mut buf, &mut scratch);
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
            black_box(buf[0]);
        }
        let chk = buf[0].re + buf[17].re + buf[17].im;
        emit_metric("fft_1d_16384", &mut ts, chk, 0.0);
    }

    // 9. 1D FFT 65,536 via rustfft
    {
        let mut r = Lcg::new(109);
        let sig = r.fill_vec(65536);
        let src: Vec<Complex<f64>> = sig.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(65536);
        let mut buf = src.clone();
        let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        for _ in 0..2 {
            buf.copy_from_slice(&src);
            fft.process_with_scratch(&mut buf, &mut scratch);
            black_box(buf[0]);
        }
        let mut ts = Vec::with_capacity(9);
        for _ in 0..9 {
            buf.copy_from_slice(&src);
            let t0 = Instant::now();
            fft.process_with_scratch(&mut buf, &mut scratch);
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
            black_box(buf[0]);
        }
        let chk = buf[0].re + buf[17].re + buf[17].im;
        emit_metric("fft_1d_65536", &mut ts, chk, 0.0);
    }

    // 10. 2D FFT 256x256 via rustfft (row pass + transpose + col pass + transpose)
    {
        let mut r = Lcg::new(110);
        let img = r.fill_vec(256 * 256);
        let src: Vec<Complex<f64>> = img.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(256);
        let mut buf = src.clone();
        let mut tmp = vec![Complex::new(0.0, 0.0); 256 * 256];
        let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        let run_fft2 = |buf: &mut [Complex<f64>], tmp: &mut [Complex<f64>], scratch: &mut [Complex<f64>]| {
            for row in 0..256 {
                fft.process_with_scratch(&mut buf[row * 256..(row + 1) * 256], scratch);
            }
            for i in 0..256 {
                for j in 0..256 {
                    tmp[j * 256 + i] = buf[i * 256 + j];
                }
            }
            for col in 0..256 {
                fft.process_with_scratch(&mut tmp[col * 256..(col + 1) * 256], scratch);
            }
            for i in 0..256 {
                for j in 0..256 {
                    buf[i * 256 + j] = tmp[j * 256 + i];
                }
            }
        };

        for _ in 0..2 {
            buf.copy_from_slice(&src);
            run_fft2(&mut buf, &mut tmp, &mut scratch);
            black_box(buf[0]);
        }
        let mut ts = Vec::with_capacity(7);
        for _ in 0..7 {
            buf.copy_from_slice(&src);
            let t0 = Instant::now();
            run_fft2(&mut buf, &mut tmp, &mut scratch);
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
            black_box(buf[0]);
        }
        let chk = buf[0].re + buf[7 * 256 + 13].re + buf[7 * 256 + 13].im;
        emit_metric("fft_2d_256", &mut ts, chk, 0.0);
    }

    // 11. Broadcast Add + Sum Reduction 500K via ndarray Zip (zero-alloc rowwise fold)
    {
        let mut r = Lcg::new(111);
        let m = Array2::<f64>::from_shape_vec((500, 1000), r.fill_vec(500 * 1000)).unwrap();
        let bias = Array1::<f64>::from_vec(r.fill_vec(1000));
        let run_bcast = || -> f64 {
            let mut total = 0.0_f64;
            for row in m.rows() {
                total += Zip::from(&row).and(&bias).fold(0.0_f64, |acc, &x, &b| acc + (x + b));
            }
            total
        };
        for _ in 0..3 {
            black_box(run_bcast());
        }
        let mut ts = Vec::with_capacity(11);
        let mut chk = 0.0_f64;
        for _ in 0..11 {
            let t0 = Instant::now();
            chk = black_box(run_bcast());
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        emit_metric("bcast_reduce_500k", &mut ts, chk, 0.0);
    }

    // 12. 5-Op Fused Elementwise Chain + Sum 1M via ndarray Zip
    {
        let mut r = Lcg::new(112);
        let a = Array1::<f64>::from_vec(r.fill_vec(1_000_000));
        let b = Array1::<f64>::from_vec(r.fill_vec(1_000_000));
        let run_chain = || -> f64 {
            Zip::from(&a).and(&b).fold(0.0_f64, |acc, &x, &y| {
                acc + ((x - 0.1) * 1.25 + y).clamp(-2.0, 2.0).max(0.0)
            })
        };
        for _ in 0..3 {
            black_box(run_chain());
        }
        let mut ts = Vec::with_capacity(9);
        let mut chk = 0.0_f64;
        for _ in 0..9 {
            let t0 = Instant::now();
            chk = black_box(run_chain());
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        emit_metric("fused_chain_1m", &mut ts, chk, 0.0);
    }

    // 13. Sparse Conjugate Gradient 4,096 via faer::sparse::SparseColMat
    {
        let n = 4096usize;
        let mut triplets = Vec::with_capacity(3 * n);
        for i in 0..n {
            if i > 0 {
                triplets.push((i, i - 1, -1.0_f64));
            }
            triplets.push((i, i, 4.0_f64));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0_f64));
            }
        }
        let sp = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets).unwrap();
        let b = Mat::<f64>::from_fn(n, 1, |_, _| 1.0_f64);
        for _ in 0..3 {
            black_box(sparse_cg_faer(&sp, &b, 1e-10, 500));
        }
        let mut ts = Vec::with_capacity(11);
        let mut x = Mat::<f64>::zeros(n, 1);
        for _ in 0..11 {
            let t0 = Instant::now();
            x = black_box(sparse_cg_faer(&sp, &b, 1e-10, 500));
            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let mut ax = Mat::<f64>::zeros(n, 1);
        faer::sparse::linalg::matmul::sparse_dense_matmul(
            ax.as_mut(),
            sp.as_ref(),
            x.as_ref(),
            None,
            1.0,
            Parallelism::None,
        );
        let err = frob_rel_err(&ax, &b);
        let chk = x.read(0, 0) + x.read(2048, 0) + x.read(4095, 0);
        emit_metric("sparse_cg_4096", &mut ts, chk, err);
    }
}
