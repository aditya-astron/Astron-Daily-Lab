// Astron Built this AP
// Project 077 | Signal processing | Doppler tone frequency estimation: DFT interpolators, MLE, CRB and threshold
// Author: Aditya (aditya-astron)
// Date: 2026-12-03 IST

package main

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

func relErr(a, b float64) float64 { return math.Abs(a-b) / math.Abs(b) }

func TestFFTAgainstDFT(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, n := range []int{1, 2, 8, 64, 256} {
		x := make([]complex128, n)
		for i := range x {
			x[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		X := FFT(x)
		for m := 0; m < n; m++ {
			var ref complex128
			for i := 0; i < n; i++ {
				ref += x[i] * cmplx.Exp(complex(0, -2*math.Pi*float64(m*i)/float64(n)))
			}
			if cmplx.Abs(X[m]-ref) > 1e-11*math.Sqrt(float64(n)) {
				t.Fatalf("N=%d bin %d: fft %v dft %v", n, m, X[m], ref)
			}
		}
	}
}

func TestCRBClosedFormMatchesFisher(t *testing.T) {
	for _, n := range []int{2, 3, 16, 100, 1024} {
		for _, eta := range []float64{0.01, 1, 50} {
			if e := relErr(CRBOmegaFIM(eta, n), CRBOmega(eta, n)); e > 1e-10 {
				t.Errorf("N=%d eta=%g: rel diff %g", n, eta, e)
			}
		}
	}
}

// At delta = 0 the side bins are pure noise, so Jacobsen reduces to
// Re(Wm - Wp) / (2 N A), var = 1/(4 N eta) bins^2, i.e. pi^2 (N^2-1)/(6 N^2)
// times the CRB (pi^2/6 = 1.645 for large N).
func TestJacobsenVarianceAtBinCentre(t *testing.T) {
	for _, n := range []int{16, 64, 1024} {
		N := float64(n)
		want := math.Pi * math.Pi * (N*N - 1) / (6 * N * N)
		got := InterpLinVar(Jacobsen, 0, 0.3, n) / CRBBins(0.3, n)
		if relErr(got, want) > 1e-6 {
			t.Errorf("N=%d: %v want %v", n, got, want)
		}
	}
}

func TestNoiseFreeBias(t *testing.T) {
	// Candan's correction is exact to first order in delta, so its bias is
	// far below Jacobsen's for small offsets; both shrink as 1/N^2.
	for _, d := range []float64{0.02, 0.05} {
		j, c := InterpBias(Jacobsen, d, 64), InterpBias(Candan, d, 64)
		if math.Abs(c) > 0.01*math.Abs(j) {
			t.Errorf("delta=%g: Candan bias %g vs Jacobsen %g", d, c, j)
		}
	}
	for _, f := range []Interp{Jacobsen, Candan} {
		r := InterpBias(f, 0.3, 64) / InterpBias(f, 0.3, 256)
		if r < 15 || r > 17 {
			t.Errorf("bias ratio N=64/N=256 = %g, want ~16", r)
		}
	}
	// Without noise both one-sided Quinn estimates agree and the tau terms
	// cancel; the result coincides with Jacobsen's.
	for _, d := range []float64{0.07, 0.31, 0.49} {
		if e := math.Abs(InterpBias(Quinn2, d, 32) - InterpBias(Jacobsen, d, 32)); e > 1e-12 {
			t.Errorf("Quinn vs Jacobsen noise-free delta=%g differ by %g", d, e)
		}
	}
}

func TestMLENoiseFree(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	for _, n := range []int{64, 100, 257} {
		x := make([]complex128, n)
		for trial := 0; trial < 20; trial++ {
			f := rng.Float64() - 0.5
			for i := range x {
				x[i] = cmplx.Exp(complex(0, 2*math.Pi*f*float64(i)+1.3))
			}
			if e := math.Abs(wrapCycles(MLE(x, 4) - f)); e > 1e-12 {
				t.Fatalf("N=%d f=%v: error %g cycles/sample", n, f, e)
			}
		}
	}
}

// Delta-method variance of the periodogram maximiser for a pure tone must
// reproduce the CRB, since the MLE is asymptotically efficient.
func TestMLELinVarEqualsCRB(t *testing.T) {
	for _, n := range []int{16, 64, 257} {
		s := ChirpSignal(0, n)
		if e := relErr(MLELinVar(s, 0, 0.25), CRBOmega(4, n)); e > 1e-10 {
			t.Errorf("N=%d: rel diff %g", n, e)
		}
	}
}

func TestI0eAgainstScipy(t *testing.T) {
	for _, c := range []struct{ x, want float64 }{
		{0, 1},
		{1, 0.46575960759364043},
		{10, 0.1278333371634286},
		{100, 0.03994437929909668},
		{5000, 0.005642036898744589},
	} {
		if e := relErr(I0e(c.x), c.want); e > 1e-12 {
			t.Errorf("I0e(%g) rel err %g", c.x, e)
		}
	}
}

func TestOutlierIntegralMatchesBinomialSeries(t *testing.T) {
	for _, n := range []int{4, 8, 16} {
		for _, post := range []float64{0, 5, 10, 13} {
			eta := math.Pow(10, post/10) / float64(n)
			a, b := POutlier(eta, n), POutlierSeries(eta, n)
			if math.Abs(a-b) > 1e-9 {
				t.Errorf("N=%d post=%g dB: integral %g series %g", n, post, a, b)
			}
		}
	}
}

func TestOutlierMonteCarlo(t *testing.T) {
	n, trials := 32, 20000
	eta := math.Pow(10, 0.9) / float64(n) // 9 dB post-FFT
	q := POutlier(eta, n)
	rng := rand.New(rand.NewPCG(3, 3))
	x := make([]complex128, n)
	out := 0
	for i := 0; i < trials; i++ {
		noisyTone(x, 5.0/float64(n), eta, rng)
		if PeakBin(FFT(x)) != 5 {
			out++
		}
	}
	qmc := float64(out) / float64(trials)
	if sd := math.Sqrt(q * (1 - q) / float64(trials)); math.Abs(qmc-q) > 4*sd {
		t.Errorf("q exact %g, MC %g (sd %g)", q, qmc, sd)
	}
}

func TestQuinnVarianceMonteCarlo(t *testing.T) {
	n, trials, d := 64, 20000, 0.3
	eta := 1000.0 / float64(n)
	lin := InterpLinVar(Quinn2, d, eta, n)
	rng := rand.New(rand.NewPCG(4, 4))
	x := make([]complex128, n)
	var st stats
	for i := 0; i < trials; i++ {
		noisyTone(x, (11+d)/float64(n), eta, rng)
		X := FFT(x)
		k := PeakBin(X)
		xm, x0, xp := Neighbours(X, k)
		st.add(float64(k) + Quinn2(xm, x0, xp, n) - 11 - d)
	}
	// Sample variance has relative sd sqrt(2/trials) = 1 %.
	if e := relErr(st.variance(), lin); e > 0.04 {
		t.Errorf("Quinn var MC %g vs delta method %g", st.variance(), lin)
	}
}

func TestFresnelAndChirpGain(t *testing.T) {
	for _, c := range []struct{ z, C, S float64 }{
		{1, 0.779893400376823, 0.4382591473903547},
		{2.5, 0.45741300964177706, 0.6191817558195929},
	} {
		C, S := FresnelCS(c.z)
		if math.Abs(C-c.C) > 1e-12 || math.Abs(S-c.S) > 1e-12 {
			t.Errorf("Fresnel(%g) = %g, %g", c.z, C, S)
		}
	}
	for _, u := range []float64{0.3, 1, 2.6, 5} {
		// Direct Simpson quadrature of |int_{-1/2}^{1/2} exp(j pi u x^2) dx|^2.
		m := 2000
		var acc complex128
		for i := 0; i <= m; i++ {
			x := -0.5 + float64(i)/float64(m)
			w := 2.0
			if i == 0 || i == m {
				w = 1
			} else if i%2 == 1 {
				w = 4
			}
			acc += complex(w, 0) * cmplx.Exp(complex(0, math.Pi*u*x*x))
		}
		acc /= complex(3*float64(m), 0)
		ref := real(acc * cmplx.Conj(acc))
		if e := relErr(ChirpPeakGain(u), ref); e > 1e-10 {
			t.Errorf("u=%g: gain %g quadrature %g", u, ChirpPeakGain(u), ref)
		}
	}
	// Small-u expansion: 1 - (pi u)^2 Var(x^2) = 1 - pi^2 u^2 / 180.
	u := 1e-2
	if e := math.Abs(ChirpPeakGain(u) - (1 - math.Pi*math.Pi*u*u/180)); e > 1e-9 {
		t.Errorf("small-u expansion off by %g", e)
	}
}

func TestChirpCentreAndSplit(t *testing.T) {
	n := 256
	if p := ChirpPenalty(0, n); math.Abs(p-1) > 1e-10 {
		t.Errorf("penalty at u=0 is %g", p)
	}
	us := ChirpSplitU(n)
	if us < 4.5 || us > 5 {
		t.Fatalf("split at u=%g", us)
	}
	// Noise-free chirp: the tone MLE returns the centre frequency below the
	// split (symmetry of |X(f)|) and a side hump above it.
	for _, c := range []struct {
		u      float64
		centre bool
	}{{1, true}, {us - 0.05, true}, {us + 0.2, false}} {
		f := wrapCycles(MLE(ChirpSignal(c.u, n), 4)) * float64(n)
		if c.centre && math.Abs(f) > 1e-9 {
			t.Errorf("u=%g: MLE at %g bins, want 0", c.u, f)
		}
		if !c.centre && math.Abs(f) < 0.5 {
			t.Errorf("u=%g: MLE at %g bins, want a side hump", c.u, f)
		}
	}
}
