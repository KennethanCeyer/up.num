// Cross-language benchmark suite: Rust (-C opt-level=3 -C target-cpu=native).
// Identical deterministic inputs, algorithms, and checksum verification.

use std::hint::black_box;
use std::time::Instant;

const PI: f64 = 3.14159265358979323846;

struct Lcg {
    state: i64,
}

impl Lcg {
    fn new(seed: i64) -> Self {
        Self { state: seed }
    }
    fn next_float(&mut self) -> f64 {
        self.state = (self.state * 1103515245 + 12345) & 2147483647;
        (self.state as f64) / 1073741824.0 - 1.0
    }
    fn fill(&mut self, n: usize) -> Vec<f64> {
        let mut v = vec![0.0; n];
        for x in v.iter_mut() {
            *x = self.next_float();
        }
        v
    }
}

fn gemm(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    const BS: usize = 32;
    let mut ib = 0;
    while ib < n {
        let i_end = (ib + BS).min(n);
        let mut pb = 0;
        while pb < n {
            let p_end = (pb + BS).min(n);
            for i in ib..i_end {
                let a_row = &a[i * n..(i + 1) * n];
                let c_row = &mut c[i * n..(i + 1) * n];
                for p in pb..p_end {
                    let aip = a_row[p];
                    let b_row = &b[p * n..(p + 1) * n];
                    for j in 0..n {
                        c_row[j] += aip * b_row[j];
                    }
                }
            }
            pb += BS;
        }
        ib += BS;
    }
    c
}

fn lu_solve(a_in: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut lu = a_in.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut p_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                p_row = i;
            }
        }
        if p_row != k {
            piv.swap(k, p_row);
            for j in 0..n {
                lu.swap(k * n + j, p_row * n + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let lik = lu[i * n + k] / diag;
            lu[i * n + k] = lik;
            for j in (k + 1)..n {
                lu[i * n + j] -= lik * lu[k * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[piv[i]];
        for j in 0..i {
            s -= lu[i * n + j] * y[j];
        }
        y[i] = s;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= lu[i * n + j] * x[j];
        }
        x[i] = s / lu[i * n + i];
    }
    x
}

fn fft_radix2(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut re = x.to_vec();
    let mut im = vec![0.0; n];
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut size = 2usize;
    while size <= n {
        let half = size >> 1;
        let ang = -2.0 * PI / (size as f64);
        let w_len_re = ang.cos();
        let w_len_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let vr = re[i + k + half];
                let vi = im[i + k + half];
                let t_re = w_re * vr - w_im * vi;
                let t_im = w_re * vi + w_im * vr;
                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;
                let nw_re = w_re * w_len_re - w_im * w_len_im;
                w_im = w_re * w_len_im + w_im * w_len_re;
                w_re = nw_re;
            }
            i += size;
        }
        size <<= 1;
    }
    (re, im)
}

struct Csr {
    n: usize,
    vals: Vec<f64>,
    cols: Vec<usize>,
    rptr: Vec<usize>,
}

fn build_tridiag_csr(n: usize) -> Csr {
    let mut vals = Vec::with_capacity(3 * n);
    let mut cols = Vec::with_capacity(3 * n);
    let mut rptr = vec![0usize; n + 1];
    for i in 0..n {
        if i > 0 {
            vals.push(-1.0);
            cols.push(i - 1);
        }
        vals.push(4.0);
        cols.push(i);
        if i + 1 < n {
            vals.push(-1.0);
            cols.push(i + 1);
        }
        rptr[i + 1] = vals.len();
    }
    Csr { n, vals, cols, rptr }
}

fn csr_cg_solve(a: &Csr, b: &[f64], tol: f64, max_iter: usize) -> Vec<f64> {
    let n = a.n;
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut ap = vec![0.0; n];
    let mut rs_old = 0.0;
    for i in 0..n {
        rs_old += r[i] * r[i];
    }
    if rs_old.sqrt() <= tol {
        return x;
    }
    for _ in 0..max_iter {
        for row in 0..n {
            let mut acc = 0.0;
            for k in a.rptr[row]..a.rptr[row + 1] {
                acc += a.vals[k] * p[a.cols[k]];
            }
            ap[row] = acc;
        }
        let mut p_ap = 0.0;
        for i in 0..n {
            p_ap += p[i] * ap[i];
        }
        if p_ap.abs() < 1e-30 {
            break;
        }
        let alpha = rs_old / p_ap;
        let mut rs_new = 0.0;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rs_new += r[i] * r[i];
        }
        if rs_new.sqrt() <= tol {
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    x
}

fn broadcast_add_sum(m: &[f64], bias: &[f64], rows: usize, cols: usize) -> f64 {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        let m_row = &m[i * cols..(i + 1) * cols];
        let o_row = &mut out[i * cols..(i + 1) * cols];
        for j in 0..cols {
            o_row[j] = m_row[j] + bias[j];
        }
    }
    out.iter().sum()
}

fn emit_sample(id: &str, dt_us: u128, chk: f64) {
    println!("SAMPLE {} {} {:.6}", id, dt_us, chk);
}

fn main() {
    let mut rng = Lcg::new(42);

    let a256 = rng.fill(256 * 256);
    let b256 = rng.fill(256 * 256);
    for _ in 0..2 {
        black_box(gemm(&a256, &b256, 256));
    }
    for _ in 0..7 {
        let t0 = Instant::now();
        let c = black_box(gemm(black_box(&a256), black_box(&b256), 256));
        let dt = t0.elapsed().as_micros();
        let chk = c[0] + c[128 * 256 + 128] + c[255 * 256 + 255];
        emit_sample("gemm_256", dt, chk);
    }

    let a512 = rng.fill(512 * 512);
    let b512 = rng.fill(512 * 512);
    for _ in 0..1 {
        black_box(gemm(&a512, &b512, 512));
    }
    for _ in 0..5 {
        let t0 = Instant::now();
        let c = black_box(gemm(black_box(&a512), black_box(&b512), 512));
        let dt = t0.elapsed().as_micros();
        let chk = c[0] + c[256 * 512 + 256] + c[511 * 512 + 511];
        emit_sample("gemm_512", dt, chk);
    }

    let mut lu256 = a256.clone();
    for i in 0..256 {
        lu256[i * 256 + i] += 12.0;
    }
    let rhs256 = rng.fill(256);
    for _ in 0..2 {
        black_box(lu_solve(&lu256, &rhs256, 256));
    }
    for _ in 0..9 {
        let t0 = Instant::now();
        let x = black_box(lu_solve(black_box(&lu256), black_box(&rhs256), 256));
        let dt = t0.elapsed().as_micros();
        let chk = x[0] + x[128] + x[255];
        emit_sample("lu_solve_256", dt, chk);
    }

    let sig16k = rng.fill(16384);
    for _ in 0..3 {
        black_box(fft_radix2(&sig16k));
    }
    for _ in 0..11 {
        let t0 = Instant::now();
        let (re, im) = black_box(fft_radix2(black_box(&sig16k)));
        let dt = t0.elapsed().as_micros();
        let chk = re[0] + re[17] + im[17];
        emit_sample("fft_1d_16384", dt, chk);
    }

    let sig64k = rng.fill(65536);
    for _ in 0..2 {
        black_box(fft_radix2(&sig64k));
    }
    for _ in 0..9 {
        let t0 = Instant::now();
        let (re, im) = black_box(fft_radix2(black_box(&sig64k)));
        let dt = t0.elapsed().as_micros();
        let chk = re[0] + re[17] + im[17];
        emit_sample("fft_1d_65536", dt, chk);
    }

    let sp4096 = build_tridiag_csr(4096);
    let b4096 = vec![1.0; 4096];
    for _ in 0..3 {
        black_box(csr_cg_solve(&sp4096, &b4096, 1e-10, 500));
    }
    for _ in 0..11 {
        let t0 = Instant::now();
        let x = black_box(csr_cg_solve(&sp4096, black_box(&b4096), 1e-10, 500));
        let dt = t0.elapsed().as_micros();
        let chk = x[0] + x[2048] + x[4095];
        emit_sample("sparse_cg_4096", dt, chk);
    }

    let m500k = rng.fill(500 * 1000);
    let bias500k = rng.fill(1000);
    for _ in 0..3 {
        black_box(broadcast_add_sum(&m500k, &bias500k, 500, 1000));
    }
    for _ in 0..11 {
        let t0 = Instant::now();
        let chk = black_box(broadcast_add_sum(black_box(&m500k), black_box(&bias500k), 500, 1000));
        let dt = t0.elapsed().as_micros();
        emit_sample("bcast_reduce_500k", dt, chk);
    }
}
