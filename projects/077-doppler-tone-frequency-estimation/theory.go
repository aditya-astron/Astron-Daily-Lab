// Astron Built this AP
// Project 077 | Signal processing | Doppler tone frequency estimation: DFT interpolators, MLE, CRB and threshold
// Author: Aditya (aditya-astron)
// Date: 2026-12-03 IST
//
// Analytic side of the study: Cramer-Rao bound, first-order (delta-method)
// variance of each estimator, the exact outlier probability that sets the
// threshold, and the coherent-integration penalty of an uncompensated
// Doppler rate.

package main

import (
	"math"
	"math/cmplx"
)

// CRBOmega is the bound on var(omega) in rad^2/sample^2 for a complex tone of
// unknown amplitude, phase and frequency in complex white noise, eta = A^2 /
// sigma^2 per sample:  6 / (eta N (N^2 - 1)).
func CRBOmega(eta float64, n int) float64 {
	N := float64(n)
	return 6 / (eta * N * (N*N - 1))
}

// CRBBins converts the bound to fractional-bin units: delta = omega N / 2 pi.
func CRBBins(eta float64, n int) float64 {
	s := float64(n) / (2 * math.Pi)
	return CRBOmega(eta, n) * s * s
}

// CRBOmegaFIM builds the 3x3 Fisher matrix for (A, omega, phi) with the time
// origin at n = 0 and inverts it. Independent of the closed form above.
func CRBOmegaFIM(eta float64, n int) float64 {
	// I_ij = (2/sigma^2) Re sum conj(ds/di) ds/dj with s = A exp(j(w n + phi)),
	// sigma = 1, A = sqrt(eta). ds/dA = s/A, ds/dw = j n s, ds/dphi = j s.
	A := math.Sqrt(eta)
	var F [3][3]float64
	for i := 0; i < n; i++ {
		s := complex(A, 0)
		d := []complex128{s / complex(A, 0), complex(0, float64(i)) * s, complex(0, 1) * s}
		for a := 0; a < 3; a++ {
			for b := 0; b < 3; b++ {
				F[a][b] += 2 * real(cmplx.Conj(d[a])*d[b])
			}
		}
	}
	return inv3(F)[1][1]
}

func inv3(m [3][3]float64) [3][3]float64 {
	var r [3][3]float64
	det := m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			a, b := (j+1)%3, (j+2)%3
			c, d := (i+1)%3, (i+2)%3
			r[i][j] = (m[a][c]*m[b][d] - m[a][d]*m[b][c]) / det
		}
	}
	return r
}

// ToneBins returns the noise-free bins X[k-1], X[k], X[k+1] of a unit tone
// at offset delta from bin k (k = 0 without loss of generality).
func ToneBins(delta float64, n int) (complex128, complex128, complex128) {
	var b [3]complex128
	for i := 0; i < n; i++ {
		ph := 2 * math.Pi * delta * float64(i) / float64(n)
		for m := -1; m <= 1; m++ {
			b[m+1] += cmplx.Exp(complex(0, ph-2*math.Pi*float64(m*i)/float64(n)))
		}
	}
	return b[0], b[1], b[2]
}

// InterpBias is the noise-free error of an interpolator, in bins.
func InterpBias(f Interp, delta float64, n int) float64 {
	xm, x0, xp := ToneBins(delta, n)
	return f(xm, x0, xp, n) - delta
}

// InterpLinVar is the delta-method variance of an interpolator in bins^2.
// Rectangular-window DFT bins of complex white noise are uncorrelated with
// variance N sigma^2 (N sigma^2 / 2 per real component), so with sigma = 1
// and amplitude sqrt(eta): var = (N/2) sum_i (d g / d u_i)^2 over the six
// real components u_i of the three bins.
func InterpLinVar(f Interp, delta, eta float64, n int) float64 {
	xm, x0, xp := ToneBins(delta, n)
	a := complex(math.Sqrt(eta), 0)
	b := [3]complex128{a * xm, a * x0, a * xp}
	h := 1e-6 * cmplx.Abs(b[1])
	sum := 0.0
	for i := 0; i < 3; i++ {
		for _, dir := range []complex128{complex(h, 0), complex(0, h)} {
			p, m := b, b
			p[i] += dir
			m[i] -= dir
			g := (f(p[0], p[1], p[2], n) - f(m[0], m[1], m[2], n)) / (2 * h)
			sum += g * g
		}
	}
	return float64(n) / 2 * sum
}

// MLELinVar is the delta-method variance (rad^2/sample^2) of the periodogram
// maximiser for an arbitrary noise-free signal s at its peak w0, in complex
// white noise of variance sigma2. Expanding P'(w0) = 2 Re(S0* S1) to first
// order in the noise w, with e_n = exp(-j w0 t_n):
//
//	dP' = 2 Re(conj(S0s) W1 + conj(W0) S1s) = 2 Re sum g_n w_n,
//	g_n = conj(S0s) (-j t_n) e_n + conj(S1s) e_n
//
// For circular noise var(Re sum g w) = (sigma2/2) sum |g|^2, and the
// frequency error is -dP'/P”(w0).
func MLELinVar(s []complex128, w0, sigma2 float64) float64 {
	S0, S1, S2 := dtftDerivs(s, w0)
	c := float64(len(s)-1) / 2
	sum := 0.0
	for i := range s {
		t := float64(i) - c
		e := cmplx.Exp(complex(0, -w0*t))
		// Re(conj(W0) S1s) = Re(W0 conj(S1s)) puts both terms on w_n.
		g := cmplx.Conj(S0)*complex(0, -t)*e + cmplx.Conj(S1)*e
		sum += real(g * cmplx.Conj(g))
	}
	varDP := 4 * sigma2 / 2 * sum
	d2 := 2 * (real(cmplx.Conj(S1)*S1) + real(cmplx.Conj(S0)*S2))
	return varDP / (d2 * d2)
}

// I0e is exp(-x) I0(x) for x >= 0, from I0(x) = (1/pi) int_0^pi exp(x cos t)
// dt. The integrand is smooth and periodic, so the trapezoid rule converges
// geometrically once the step resolves the 1/sqrt(x) peak at t = 0.
func I0e(x float64) float64 {
	m := 32 + int(8*math.Sqrt(x))
	sum := 0.0
	for i := 0; i <= m; i++ {
		t := math.Pi * float64(i) / float64(m)
		w := 1.0
		if i == 0 || i == m {
			w = 0.5
		}
		sum += w * math.Exp(x*(math.Cos(t)-1))
	}
	return sum / float64(m)
}

// POutlier is the probability that, for a tone centred on bin k, some other
// bin of the N-point periodogram exceeds bin k. With noise normalised to unit
// variance per bin, |X_k| is Rician with nu^2 = N eta and the other N-1 bins
// are independent Rayleigh:
//
//	P(correct) = int_0^inf 2r exp(-(r^2+nu^2)) I0(2 r nu) (1 - exp(-r^2))^(N-1) dr
func POutlier(eta float64, n int) float64 {
	nu := math.Sqrt(float64(n) * eta)
	// Integrand is negligible outside nu +- 9 (Gaussian-like with sd 1/sqrt2)
	// and near r = 0 where the Rayleigh CDF factor vanishes.
	lo := math.Max(0, nu-9)
	hi := nu + 9 + math.Sqrt(math.Log(float64(n)))*3
	m := 4000
	h := (hi - lo) / float64(m)
	f := func(r float64) float64 {
		if r == 0 {
			return 0
		}
		cdf := -math.Expm1(-r * r)
		return 2 * r * math.Exp(-(r-nu)*(r-nu)) * I0e(2*r*nu) * math.Pow(cdf, float64(n-1))
	}
	s := f(lo) + f(hi)
	for i := 1; i < m; i++ {
		w := 2.0
		if i%2 == 1 {
			w = 4
		}
		s += w * f(lo+float64(i)*h)
	}
	return math.Max(0, 1-s*h/3)
}

// POutlierSeries is the binomial expansion of the same probability using
// E[exp(-k R^2)] = exp(-k nu^2/(1+k)) / (1+k) for a Rician R. Exact, but the
// alternating sum cancels badly, so only usable for small N.
func POutlierSeries(eta float64, n int) float64 {
	nu2 := float64(n) * eta
	p, binom := 0.0, 1.0
	for k := 0; k <= n-1; k++ {
		if k > 0 {
			binom *= float64(n-k) / float64(k)
		}
		sign := 1.0
		if k%2 == 1 {
			sign = -1
		}
		kk := float64(k)
		p += sign * binom / (1 + kk) * math.Exp(-kk*nu2/(1+kk))
	}
	return 1 - p
}

// ThresholdMSE is the Rife-Boorstyn style model of the MLE mean-square error
// in bins^2: with probability q the estimate lands near a noise peak, roughly
// uniform over the band (variance N^2/12 bins^2), otherwise it attains the
// CRB.
func ThresholdMSE(eta float64, n int) float64 {
	q := POutlier(eta, n)
	N := float64(n)
	return (1-q)*CRBBins(eta, n) + q*N*N/12
}

// FresnelCS evaluates C(z) and S(z) = int_0^z cos, sin(pi t^2 / 2) dt by
// their power series; fine for z <= 3 (cancellation costs ~5 digits there).
func FresnelCS(z float64) (float64, float64) {
	c, s := 0.0, 0.0
	a := math.Pi / 2 * z * z
	// term_k = (-1)^.. a^k / k! * z / (2k+1); even k -> C, odd k -> S
	pow := 1.0
	for k := 0; k < 120; k++ {
		if k > 0 {
			pow *= a / float64(k)
		}
		t := pow * z / float64(2*k+1)
		switch k % 4 {
		case 0:
			c += t
		case 1:
			s += t
		case 2:
			c -= t
		case 3:
			s -= t
		}
		if t < 1e-18 && k > 4 {
			break
		}
	}
	return c, s
}

// ChirpPeakGain is |(1/T) int_{-T/2}^{T/2} exp(j pi beta t^2) dt|^2 with
// u = beta T^2, i.e. the periodogram height of a linear chirp at its centre
// frequency relative to a pure tone. Equals (2/u)(C(z)^2 + S(z)^2), z = sqrt(u/2).
func ChirpPeakGain(u float64) float64 {
	if u == 0 {
		return 1
	}
	c, s := FresnelCS(math.Sqrt(u / 2))
	return 2 / u * (c*c + s*s)
}

// ChirpSignal returns a unit-amplitude chirp exp(j pi u tau^2) sampled at
// tau_n = (n - (N-1)/2)/N, i.e. a tone at zero frequency whose instantaneous
// frequency sweeps beta T over the record.
func ChirpSignal(u float64, n int) []complex128 {
	s := make([]complex128, n)
	c := float64(n-1) / 2
	for i := range s {
		tau := (float64(i) - c) / float64(n)
		s[i] = cmplx.Exp(complex(0, math.Pi*u*tau*tau))
	}
	return s
}

// ChirpPenalty is var(tone MLE on a chirp) / CRB at the same SNR and length,
// from the delta method. The CRB for the centre frequency of a known-shape
// chirp equals the tone CRB (frequency and chirp rate decouple on a centred
// record), so this is the price of estimating with a mismatched tone model.
func ChirpPenalty(u float64, n int) float64 {
	return MLELinVar(ChirpSignal(u, n), 0, 1) / CRBOmega(1, n)
}

// chirpCentreIsMax reports whether the periodogram of the chirp still peaks
// at its centre frequency, scanning +-(u/2 + 3) bins in 0.01-bin steps.
func chirpCentreIsMax(u float64, n int) bool {
	s := ChirpSignal(u, n)
	s0, _, _ := dtftDerivs(s, 0)
	p0 := real(s0 * cmplx.Conj(s0))
	span := u/2 + 3
	for b := 0.01; b <= span; b += 0.01 {
		for _, sg := range []float64{-1, 1} {
			a, _, _ := dtftDerivs(s, sg*b*2*math.Pi/float64(n))
			if real(a*cmplx.Conj(a)) > p0*(1+1e-12) {
				return false
			}
		}
	}
	return true
}

// ChirpSplitU is the smallest u at which the chirp periodogram stops peaking
// at the centre (the main lobe splits into two side humps). Beyond it the
// tone MLE jumps to a hump about a bin away and the delta method no longer
// describes it. Bisection on [lo, hi] with the centre a max at lo only.
func ChirpSplitU(n int) float64 {
	lo, hi := 3.0, 6.0
	for it := 0; it < 30; it++ {
		mid := 0.5 * (lo + hi)
		if chirpCentreIsMax(mid, n) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}
