// Cross-language benchmark suite: Go (go build).
// Identical deterministic inputs, algorithms, and checksum verification.

package main

import (
	"fmt"
	"math"
	"time"
)

const pi = 3.14159265358979323846

type lcg struct {
	state int64
}

func (g *lcg) nextFloat() float64 {
	g.state = (g.state*1103515245 + 12345) & 2147483647
	return float64(g.state)/1073741824.0 - 1.0
}

func (g *lcg) fill(n int) []float64 {
	v := make([]float64, n)
	for i := 0; i < n; i++ {
		v[i] = g.nextFloat()
	}
	return v
}

func gemm(a, b []float64, n int) []float64 {
	c := make([]float64, n*n)
	const bs = 32
	for ib := 0; ib < n; ib += bs {
		iEnd := ib + bs
		if iEnd > n {
			iEnd = n
		}
		for pb := 0; pb < n; pb += bs {
			pEnd := pb + bs
			if pEnd > n {
				pEnd = n
			}
			for i := ib; i < iEnd; i++ {
				aRow := a[i*n : (i+1)*n]
				cRow := c[i*n : (i+1)*n]
				for p := pb; p < pEnd; p++ {
					aip := aRow[p]
					bRow := b[p*n : (p+1)*n]
					for j := 0; j < n; j++ {
						cRow[j] += aip * bRow[j]
					}
				}
			}
		}
	}
	return c
}

func luSolve(aIn, b []float64, n int) []float64 {
	lu := make([]float64, len(aIn))
	copy(lu, aIn)
	piv := make([]int, n)
	for i := 0; i < n; i++ {
		piv[i] = i
	}
	for k := 0; k < n; k++ {
		pRow := k
		maxVal := math.Abs(lu[k*n+k])
		for i := k + 1; i < n; i++ {
			v := math.Abs(lu[i*n+k])
			if v > maxVal {
				maxVal = v
				pRow = i
			}
		}
		if pRow != k {
			piv[k], piv[pRow] = piv[pRow], piv[k]
			for j := 0; j < n; j++ {
				lu[k*n+j], lu[pRow*n+j] = lu[pRow*n+j], lu[k*n+j]
			}
		}
		diag := lu[k*n+k]
		rowK := lu[k*n : (k+1)*n]
		for i := k + 1; i < n; i++ {
			rowI := lu[i*n : (i+1)*n]
			lik := rowI[k] / diag
			rowI[k] = lik
			for j := k + 1; j < n; j++ {
				rowI[j] -= lik * rowK[j]
			}
		}
	}
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		s := b[piv[i]]
		rowI := lu[i*n : (i+1)*n]
		for j := 0; j < i; j++ {
			s -= rowI[j] * y[j]
		}
		y[i] = s
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		s := y[i]
		rowI := lu[i*n : (i+1)*n]
		for j := i + 1; j < n; j++ {
			s -= rowI[j] * x[j]
		}
		x[i] = s / rowI[i]
	}
	return x
}

func fftRadix2(x []float64) ([]float64, []float64) {
	n := len(x)
	re := make([]float64, n)
	copy(re, x)
	im := make([]float64, n)
	j := 0
	for i := 1; i < n; i++ {
		bit := n >> 1
		for (j & bit) != 0 {
			j ^= bit
			bit >>= 1
		}
		j ^= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		ang := -2.0 * pi / float64(size)
		wLenRe := math.Cos(ang)
		wLenIm := math.Sin(ang)
		for i := 0; i < n; i += size {
			wRe := 1.0
			wIm := 0.0
			for k := 0; k < half; k++ {
				uRe := re[i+k]
				uIm := im[i+k]
				vr := re[i+k+half]
				vi := im[i+k+half]
				tRe := wRe*vr - wIm*vi
				tIm := wRe*vi + wIm*vr
				re[i+k] = uRe + tRe
				im[i+k] = uIm + tIm
				re[i+k+half] = uRe - tRe
				im[i+k+half] = uIm - tIm
				nwRe := wRe*wLenRe - wIm*wLenIm
				wIm = wRe*wLenIm + wIm*wLenRe
				wRe = nwRe
			}
		}
	}
	return re, im
}

type csr struct {
	n    int
	vals []float64
	cols []int
	rptr []int
}

func buildTridiagCsr(n int) csr {
	vals := make([]float64, 0, 3*n)
	cols := make([]int, 0, 3*n)
	rptr := make([]int, n+1)
	for i := 0; i < n; i++ {
		if i > 0 {
			vals = append(vals, -1.0)
			cols = append(cols, i-1)
		}
		vals = append(vals, 4.0)
		cols = append(cols, i)
		if i+1 < n {
			vals = append(vals, -1.0)
			cols = append(cols, i+1)
		}
		rptr[i+1] = len(vals)
	}
	return csr{n: n, vals: vals, cols: cols, rptr: rptr}
}

func csrCgSolve(a csr, b []float64, tol float64, maxIter int) []float64 {
	n := a.n
	x := make([]float64, n)
	r := make([]float64, n)
	copy(r, b)
	p := make([]float64, n)
	copy(p, r)
	ap := make([]float64, n)
	rsOld := 0.0
	for i := 0; i < n; i++ {
		rsOld += r[i] * r[i]
	}
	if math.Sqrt(rsOld) <= tol {
		return x
	}
	for iter := 0; iter < maxIter; iter++ {
		for row := 0; row < n; row++ {
			acc := 0.0
			for k := a.rptr[row]; k < a.rptr[row+1]; k++ {
				acc += a.vals[k] * p[a.cols[k]]
			}
			ap[row] = acc
		}
		pAp := 0.0
		for i := 0; i < n; i++ {
			pAp += p[i] * ap[i]
		}
		if math.Abs(pAp) < 1e-30 {
			break
		}
		alpha := rsOld / pAp
		rsNew := 0.0
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
			rsNew += r[i] * r[i]
		}
		if math.Sqrt(rsNew) <= tol {
			break
		}
		beta := rsNew / rsOld
		for i := 0; i < n; i++ {
			p[i] = r[i] + beta*p[i]
		}
		rsOld = rsNew
	}
	return x
}

func broadcastAddSum(m, bias []float64, rows, cols int) float64 {
	out := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		mRow := m[i*cols : (i+1)*cols]
		oRow := out[i*cols : (i+1)*cols]
		for j := 0; j < cols; j++ {
			oRow[j] = mRow[j] + bias[j]
		}
	}
	s := 0.0
	for _, v := range out {
		s += v
	}
	return s
}

func emitSample(id string, dtUs int64, chk float64) {
	fmt.Printf("SAMPLE %s %d %.6f\n", id, dtUs, chk)
}

func main() {
	rng := &lcg{state: 42}
	var sink float64

	a256 := rng.fill(256 * 256)
	b256 := rng.fill(256 * 256)
	for w := 0; w < 2; w++ {
		c := gemm(a256, b256, 256)
		sink += c[0]
	}
	for s := 0; s < 7; s++ {
		t0 := time.Now()
		c := gemm(a256, b256, 256)
		dt := time.Since(t0).Microseconds()
		chk := c[0] + c[128*256+128] + c[255*256+255]
		emitSample("gemm_256", dt, chk)
	}

	a512 := rng.fill(512 * 512)
	b512 := rng.fill(512 * 512)
	for w := 0; w < 1; w++ {
		c := gemm(a512, b512, 512)
		sink += c[0]
	}
	for s := 0; s < 5; s++ {
		t0 := time.Now()
		c := gemm(a512, b512, 512)
		dt := time.Since(t0).Microseconds()
		chk := c[0] + c[256*512+256] + c[511*512+511]
		emitSample("gemm_512", dt, chk)
	}

	lu256 := make([]float64, len(a256))
	copy(lu256, a256)
	for i := 0; i < 256; i++ {
		lu256[i*256+i] += 12.0
	}
	rhs256 := rng.fill(256)
	for w := 0; w < 2; w++ {
		x := luSolve(lu256, rhs256, 256)
		sink += x[0]
	}
	for s := 0; s < 9; s++ {
		t0 := time.Now()
		x := luSolve(lu256, rhs256, 256)
		dt := time.Since(t0).Microseconds()
		chk := x[0] + x[128] + x[255]
		emitSample("lu_solve_256", dt, chk)
	}

	sig16k := rng.fill(16384)
	for w := 0; w < 3; w++ {
		re, _ := fftRadix2(sig16k)
		sink += re[0]
	}
	for s := 0; s < 11; s++ {
		t0 := time.Now()
		re, im := fftRadix2(sig16k)
		dt := time.Since(t0).Microseconds()
		chk := re[0] + re[17] + im[17]
		emitSample("fft_1d_16384", dt, chk)
	}

	sig64k := rng.fill(65536)
	for w := 0; w < 2; w++ {
		re, _ := fftRadix2(sig64k)
		sink += re[0]
	}
	for s := 0; s < 9; s++ {
		t0 := time.Now()
		re, im := fftRadix2(sig64k)
		dt := time.Since(t0).Microseconds()
		chk := re[0] + re[17] + im[17]
		emitSample("fft_1d_65536", dt, chk)
	}

	sp4096 := buildTridiagCsr(4096)
	b4096 := make([]float64, 4096)
	for i := range b4096 {
		b4096[i] = 1.0
	}
	for w := 0; w < 3; w++ {
		x := csrCgSolve(sp4096, b4096, 1e-10, 500)
		sink += x[0]
	}
	for s := 0; s < 11; s++ {
		t0 := time.Now()
		x := csrCgSolve(sp4096, b4096, 1e-10, 500)
		dt := time.Since(t0).Microseconds()
		chk := x[0] + x[2048] + x[4095]
		emitSample("sparse_cg_4096", dt, chk)
	}

	m500k := rng.fill(500 * 1000)
	bias500k := rng.fill(1000)
	for w := 0; w < 3; w++ {
		sink += broadcastAddSum(m500k, bias500k, 500, 1000)
	}
	for s := 0; s < 11; s++ {
		t0 := time.Now()
		chk := broadcastAddSum(m500k, bias500k, 500, 1000)
		dt := time.Since(t0).Microseconds()
		emitSample("bcast_reduce_500k", dt, chk)
	}
	_ = sink
}
