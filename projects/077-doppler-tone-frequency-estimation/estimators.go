// Astron Built this AP
// Project 077 | Signal processing | Doppler tone frequency estimation: DFT interpolators, MLE, CRB and threshold
// Author: Aditya (aditya-astron)
// Date: 2026-12-03 IST
//
// Conventions: x[n], n = 0..N-1, DFT X[m] = sum x[n] exp(-j 2 pi m n / N).
// A tone at f = (k + delta)/N cycles/sample has its peak in bin k and a
// fractional offset delta in (-1/2, 1/2]. Every interpolator below maps the
// three bins X[k-1], X[k], X[k+1] to an estimate of delta.

package main

import (
	"math"
	"math/cmplx"
)

// FFT computes the DFT in place-free form by iterative radix-2 decimation in
// time. len(x) must be a power of two.
func FFT(x []complex128) []complex128 {
	n := len(x)
	if n&(n-1) != 0 || n == 0 {
		panic("FFT length must be a power of two")
	}
	y := make([]complex128, n)
	bitsN := 0
	for 1<<bitsN < n {
		bitsN++
	}
	for i := range x {
		r := 0
		for b := 0; b < bitsN; b++ {
			r |= ((i >> b) & 1) << (bitsN - 1 - b)
		}
		y[r] = x[i]
	}
	for size := 2; size <= n; size <<= 1 {
		half := size / 2
		w := cmplx.Exp(complex(0, -2*math.Pi/float64(size)))
		for start := 0; start < n; start += size {
			tw := complex(1, 0)
			for j := 0; j < half; j++ {
				a, b := y[start+j], tw*y[start+j+half]
				y[start+j], y[start+j+half] = a+b, a-b
				tw *= w
			}
		}
	}
	return y
}

// Interp is a three-bin interpolator returning delta in bins.
type Interp func(xm, x0, xp complex128, n int) float64

// Parabolic fit through the three bin magnitudes.
func Parabolic(xm, x0, xp complex128, n int) float64 {
	a, b, c := cmplx.Abs(xm), cmplx.Abs(x0), cmplx.Abs(xp)
	return (c - a) / (2 * (2*b - a - c))
}

// Jacobsen's complex-bin estimator (exact for a sampled parabola in the
// complex spectrum; biased because the Dirichlet kernel is not one).
func Jacobsen(xm, x0, xp complex128, n int) float64 {
	return real((xm - xp) / (2*x0 - xm - xp))
}

// Candan (2011): Jacobsen scaled by tan(pi/N)/(pi/N), which removes the
// leading bias term of the finite-N Dirichlet kernel.
func Candan(xm, x0, xp complex128, n int) float64 {
	c := math.Pi / float64(n)
	return math.Tan(c) / c * Jacobsen(xm, x0, xp, n)
}

func quinnTau(x float64) float64 {
	r := math.Sqrt(2.0 / 3.0)
	return 0.25*math.Log(3*x*x+6*x+1) - math.Sqrt(6)/24*math.Log((x+1-r)/(x+1+r))
}

// Quinn's second estimator (1997): one-sided estimates from the bin ratios,
// combined with the tau() correction that makes the variance nearly flat in
// delta.
func Quinn2(xm, x0, xp complex128, n int) float64 {
	d2 := real(x0 * cmplx.Conj(x0))
	ap := real(xp*cmplx.Conj(x0)) / d2
	am := real(xm*cmplx.Conj(x0)) / d2
	dp := -ap / (1 - ap)
	dm := am / (1 - am)
	return (dp+dm)/2 + quinnTau(dp*dp) - quinnTau(dm*dm)
}

// PeakBin returns the index of the largest |X|.
func PeakBin(X []complex128) int {
	k, best := 0, -1.0
	for i, v := range X {
		if p := real(v * cmplx.Conj(v)); p > best {
			k, best = i, p
		}
	}
	return k
}

// Neighbours returns X[k-1], X[k], X[k+1] with circular indexing.
func Neighbours(X []complex128, k int) (complex128, complex128, complex128) {
	n := len(X)
	return X[(k-1+n)%n], X[k], X[(k+1)%n]
}

// dtftDerivs evaluates S0, S1, S2 = sum x[n] (-j t)^p exp(-j w t), p = 0,1,2,
// with t = n - (N-1)/2. Centring the time axis keeps the derivatives well
// scaled and does not change |S0|.
func dtftDerivs(x []complex128, w float64) (s0, s1, s2 complex128) {
	c := float64(len(x)-1) / 2
	for i, v := range x {
		t := float64(i) - c
		e := v * cmplx.Exp(complex(0, -w*t))
		s0 += e
		s1 += complex(0, -t) * e
		s2 += complex(-t*t, 0) * e
	}
	return
}

// MLE maximises the periodogram P(w) = |S0(w)|^2, which is the exact ML
// frequency estimate for one complex tone in white Gaussian noise. Coarse
// search on a zero-padded FFT (pad x the next power of two of N), then a
// safeguarded Newton on P'(w) = 2 Re(S0* S1) inside the bracket formed by
// the grid neighbours of the coarse peak. Returns f in cycles/sample in
// [-1/2, 1/2).
func MLE(x []complex128, pad int) float64 {
	n := len(x)
	m := 1
	for m < n*pad {
		m <<= 1
	}
	buf := make([]complex128, m)
	copy(buf, x)
	k := PeakBin(FFT(buf))
	// FFT bin k refers to time origin n = 0; the centred phase does not
	// affect |S0|, so the grid peak is valid for the centred DTFT too.
	step := 2 * math.Pi / float64(m)
	lo, hi := float64(k-1)*step, float64(k+1)*step
	dP := func(w float64) (float64, float64) {
		s0, s1, s2 := dtftDerivs(x, w)
		d1 := 2 * real(cmplx.Conj(s0)*s1)
		d2 := 2 * (real(cmplx.Conj(s1)*s1) + real(cmplx.Conj(s0)*s2))
		return d1, d2
	}
	flo, _ := dP(lo)
	fhi, _ := dP(hi)
	w := float64(k) * step
	if flo <= 0 || fhi >= 0 {
		// Grid peak not bracketed by a sign change (can happen only when two
		// lobes tie); fall back to the grid value.
		return wrapCycles(w / (2 * math.Pi))
	}
	for it := 0; it < 60; it++ {
		d1, d2 := dP(w)
		if d1 > 0 {
			lo = w
		} else {
			hi = w
		}
		next := w - d1/d2
		if d2 >= 0 || next <= lo || next >= hi {
			next = 0.5 * (lo + hi)
		}
		if math.Abs(next-w) < 1e-15*math.Max(1, math.Abs(w)) || hi-lo < 1e-14 {
			w = next
			break
		}
		w = next
	}
	return wrapCycles(w / (2 * math.Pi))
}

func wrapCycles(f float64) float64 {
	f -= math.Floor(f + 0.5)
	return f
}
