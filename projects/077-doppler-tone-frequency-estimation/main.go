// Astron Built this AP
// Project 077 | Signal processing | Doppler tone frequency estimation: DFT interpolators, MLE, CRB and threshold
// Author: Aditya (aditya-astron)
// Date: 2026-12-03 IST
//
// Study driver. Sections:
//  1. Bound and transform checks
//  2. Noise-free bias of the three-bin interpolators
//  3. Variance vs. fractional offset: delta method vs. Monte Carlo, against the CRB
//  4. Threshold: exact outlier probability and the MLE MSE knee
//  5. Uncompensated Doppler rate: chirp penalty on the tone estimator
//  6. X-band LEO Doppler: optimal coherent time and range-rate accuracy

package main

import (
	"flag"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
)

type namedInterp struct {
	name string
	f    Interp
}

var interps = []namedInterp{
	{"parabolic|X|", Parabolic},
	{"Jacobsen", Jacobsen},
	{"Candan", Candan},
	{"Quinn-2", Quinn2},
}

// noisyTone fills x with sqrt(eta) exp(j(2 pi f n + phi)) + w, E|w|^2 = 1.
func noisyTone(x []complex128, f, eta float64, rng *rand.Rand) {
	a := math.Sqrt(eta)
	phi := 2 * math.Pi * rng.Float64()
	for i := range x {
		x[i] = complex(a, 0)*cmplx.Exp(complex(0, 2*math.Pi*f*float64(i)+phi)) +
			complex(rng.NormFloat64(), rng.NormFloat64())*complex(math.Sqrt(0.5), 0)
	}
}

// wrapBins maps an error in bins to [-N/2, N/2).
func wrapBins(e float64, n int) float64 {
	N := float64(n)
	return e - N*math.Floor(e/N+0.5)
}

type stats struct {
	s, s2 float64
	n     int
}

func (st *stats) add(e float64) { st.s += e; st.s2 += e * e; st.n++ }
func (st stats) mean() float64  { return st.s / float64(st.n) }
func (st stats) mse() float64   { return st.s2 / float64(st.n) }
func (st stats) variance() float64 {
	m := st.mean()
	return st.mse() - m*m
}

func db(x float64) float64 { return 10 * math.Log10(x) }

func section1() {
	fmt.Println("== 1. Checks ==")
	for _, n := range []int{16, 64, 1024} {
		c, f := CRBOmega(1, n), CRBOmegaFIM(1, n)
		fmt.Printf("CRB(omega), eta = 1, N = %4d: closed form %.6e  Fisher inverse %.6e  rel diff %.1e\n",
			n, c, f, math.Abs(c-f)/c)
	}
	fmt.Println()
}

func section2() {
	fmt.Println("== 2. Noise-free bias (bins), N = 64 ==")
	n := 64
	fmt.Printf("%7s", "delta")
	for _, e := range interps {
		fmt.Printf(" %13s", e.name)
	}
	fmt.Println()
	for _, d := range []float64{0.05, 0.1, 0.2, 0.3, 0.4, 0.45} {
		fmt.Printf("%7.2f", d)
		for _, e := range interps {
			fmt.Printf(" %13.3e", InterpBias(e.f, d, n))
		}
		fmt.Println()
	}
	fmt.Println("\nmax |bias| over delta in [0, 0.5] (bins):")
	fmt.Printf("%7s", "N")
	for _, e := range interps {
		fmt.Printf(" %13s", e.name)
	}
	fmt.Println()
	for _, n := range []int{8, 16, 64, 256, 1024} {
		fmt.Printf("%7d", n)
		for _, e := range interps {
			mx := 0.0
			for i := 1; i < 500; i++ {
				mx = math.Max(mx, math.Abs(InterpBias(e.f, 0.5*float64(i)/500, n)))
			}
			fmt.Printf(" %13.3e", mx)
		}
		fmt.Println()
	}
	fmt.Println()
}

func section3(trials int) {
	n := 64
	postDB := 30.0
	eta := math.Pow(10, postDB/10) / float64(n)
	crb := CRBBins(eta, n)
	fmt.Printf("== 3. Variance / CRB vs offset, N = %d, post-FFT SNR N*eta = %.0f dB, %d trials ==\n", n, postDB, trials)
	fmt.Printf("CRB = %.3e bins^2 (sd %.4f bin)\n", crb, math.Sqrt(crb))
	fmt.Printf("%6s %-10s %10s %10s %10s %11s\n", "delta", "estimator", "lin/CRB", "MC/CRB", "MC/lin-1", "MC bias")
	ests := interps[1:] // |X| parabola is biased by ~0.2 bin; see section 2
	rng := rand.New(rand.NewPCG(77, 1))
	x := make([]complex128, n)
	for _, d := range []float64{0, 0.1, 0.25, 0.4, 0.45} {
		var st [4]stats
		for t := 0; t < trials; t++ {
			k0 := 9
			noisyTone(x, (float64(k0)+d)/float64(n), eta, rng)
			X := FFT(x)
			k := PeakBin(X)
			xm, x0, xp := Neighbours(X, k)
			for i, e := range ests {
				st[i].add(wrapBins(float64(k)+e.f(xm, x0, xp, n)-float64(k0)-d, n))
			}
			st[3].add(wrapBins(MLE(x, 4)*float64(n)-float64(k0)-d, n))
		}
		for i := 0; i < 4; i++ {
			name, lin := "MLE", crb
			if i < 3 {
				name = ests[i].name
				lin = InterpLinVar(ests[i].f, d, eta, n)
			}
			fmt.Printf("%6.2f %-10s %10.4f %10.4f %+10.4f %+11.2e\n", d, name, lin/crb,
				st[i].mse()/crb, st[i].variance()/lin-1, st[i].mean())
		}
	}
	fmt.Println("(MC/CRB is mean-square error over the CRB; MC/lin-1 compares variance with the delta method)")
	fmt.Println()
}

func section4(trials int) {
	n := 64
	fmt.Printf("== 4. Threshold, N = %d, tone on bin centre, MLE, %d trials ==\n", n, trials)
	fmt.Println("q = P(FFT peak not on the tone bin), the outlier rate of every 3-bin interpolator;")
	fmt.Println("qMLE = P(|MLE error| > 1 bin); model = (1-q) CRB + q N^2/12")
	fmt.Printf("%8s %8s %10s %10s %9s %10s %10s %10s %10s\n", "N*eta dB", "eta dB", "q exact", "q MC", "2-sigma",
		"qMLE MC", "MSE/CRB", "model(q)", "model(qMLE)")
	rng := rand.New(rand.NewPCG(77, 2))
	x := make([]complex128, n)
	N := float64(n)
	for post := 4.0; post <= 20.01; post += 2 {
		eta := math.Pow(10, post/10) / N
		q := POutlier(eta, n)
		var st stats
		out, outMLE := 0, 0
		for t := 0; t < trials; t++ {
			k0 := 20
			noisyTone(x, float64(k0)/N, eta, rng)
			if PeakBin(FFT(x)) != k0 {
				out++
			}
			e := wrapBins(MLE(x, 4)*N-float64(k0), n)
			if math.Abs(e) > 1 {
				outMLE++
			}
			st.add(e)
		}
		crb := CRBBins(eta, n)
		qmc := float64(out) / float64(trials)
		qm := float64(outMLE) / float64(trials)
		fmt.Printf("%8.1f %8.2f %10.3e %10.3e %9.1e %10.3e %10.2f %10.2f %10.2f\n", post, db(eta), q, qmc,
			2*math.Sqrt(q*(1-q)/float64(trials)), qm, st.mse()/crb, ThresholdMSE(eta, n)/crb,
			((1-qm)*crb+qm*N*N/12)/crb)
	}
	// Post-FFT SNR needed for q = 1e-3 at several N: the threshold creeps up
	// with log N because there are more noise bins to beat.
	fmt.Println("\npost-FFT SNR for outlier probability 1e-3:")
	for _, nn := range []int{64, 256, 1024, 4096, 16384} {
		lo, hi := 0.0, 30.0
		for it := 0; it < 60; it++ {
			mid := 0.5 * (lo + hi)
			if POutlier(math.Pow(10, mid/10)/float64(nn), nn) > 1e-3 {
				lo = mid
			} else {
				hi = mid
			}
		}
		fmt.Printf("  N = %5d: %.2f dB\n", nn, hi)
	}
	fmt.Println()
}

// uStar minimises penalty(u) u^(-3/2), which is the frequency variance at a
// fixed chirp rate beta as a function of T = sqrt(u / beta).
func uStar(n int) (float64, float64) {
	g := func(u float64) float64 { return ChirpPenalty(u, n) * math.Pow(u, -1.5) }
	// Search only below the lobe split (u ~ 4.9), where the delta method holds.
	a, b := 0.5, 4.0
	r := (math.Sqrt(5) - 1) / 2
	c, d := b-r*(b-a), a+r*(b-a)
	for it := 0; it < 80; it++ {
		if g(c) < g(d) {
			b = d
		} else {
			a = c
		}
		c, d = b-r*(b-a), a+r*(b-a)
	}
	u := 0.5 * (a + b)
	return u, ChirpPenalty(u, n)
}

func section5(trials int) {
	fmt.Println("== 5. Linear chirp seen by the tone MLE (u = beta T^2) ==")
	nMC := 256
	postDB := 30.0
	eta := math.Pow(10, postDB/10) / float64(nMC)
	fmt.Printf("%6s %10s %10s %10s %10s %12s %11s\n", "u", "gain dB", "disc. dB", "pen N=4096", "pen N=256", "MC N=256", "MC bias")
	rng := rand.New(rand.NewPCG(77, 3))
	x := make([]complex128, nMC)
	for _, u := range []float64{0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5} {
		gain := ChirpPeakGain(u)
		s := ChirpSignal(u, 4096)
		s0, _, _ := dtftDerivs(s, 0)
		disc := real(s0*cmplx.Conj(s0)) / (4096.0 * 4096.0)
		base := ChirpSignal(u, nMC)
		var st stats
		f0 := 37.3 / float64(nMC)
		for t := 0; t < trials; t++ {
			a := math.Sqrt(eta)
			phi := 2 * math.Pi * rng.Float64()
			for i := range x {
				x[i] = complex(a, 0)*base[i]*cmplx.Exp(complex(0, 2*math.Pi*f0*float64(i)+phi)) +
					complex(rng.NormFloat64(), rng.NormFloat64())*complex(math.Sqrt(0.5), 0)
			}
			st.add(wrapBins((MLE(x, 4)-f0)*float64(nMC), nMC))
		}
		crb := CRBBins(eta, nMC)
		pen256 := MLELinVar(base, 0, 1/eta) / CRBOmega(eta, nMC)
		fmt.Printf("%6.2f %10.3f %10.3f %10.4f %10.4f %12.4f %+11.1e\n", u, db(gain), db(disc),
			ChirpPenalty(u, 4096), pen256, st.variance()/crb, st.mean())
	}
	fmt.Printf("\nperiodogram main lobe splits at u = %.3f (N = 1024); past it the MLE locks to a side hump\n", ChirpSplitU(1024))
	u, p := uStar(4096)
	fmt.Printf("variance-optimal record at fixed beta: u* = beta T*^2 = %.3f, penalty %.3f (%.2f dB peak loss)\n",
		u, p, -db(ChirpPeakGain(u)))
	fmt.Println()
}

func section6() {
	const c = 299792458.0
	fc := 8.45e9
	fmt.Println("== 6. X-band (8.45 GHz) one-way Doppler from a LEO beacon ==")
	// Peak range acceleration on an overhead pass is v^2 / h at closest
	// approach (relative velocity perpendicular to the line of sight).
	mu, re, h := 3.986004418e14, 6378137.0, 550e3
	v := math.Sqrt(mu / (re + h))
	// Ground site rotates with Earth; neglected here (a few percent on beta).
	acc := v * v / h
	beta := acc / c * fc
	fmt.Printf("h = %.0f km, v = %.0f m/s, peak range accel %.1f m/s^2 -> Doppler rate %.0f Hz/s\n",
		h/1e3, v, acc, beta)
	us, pen := uStar(4096)
	// Large-N CRB in Hz^2: 6 / ((2 pi)^2 (C/N0) T^3); independent of the
	// sample rate as long as the band holds the tone.
	sigF := func(cn0dB, T, k float64) float64 {
		cn0 := math.Pow(10, cn0dB/10)
		return math.Sqrt(k * 6 / (4 * math.Pi * math.Pi * cn0 * T * T * T))
	}
	fmt.Printf("%-34s %10s %9s %12s %12s\n", "case", "beta Hz/s", "T", "sigma_f Hz", "sigma_v mm/s")
	cn0 := 45.0
	for _, cs := range []struct {
		name string
		b    float64
	}{
		{"raw, at closest approach", beta},
		{"predicted rate removed, 1% left", beta * 0.01},
		{"predicted rate removed, 0.1% left", beta * 0.001},
	} {
		T := math.Sqrt(us / cs.b)
		sf := sigF(cn0, T, pen)
		fmt.Printf("%-34s %10.1f %7.0fms %12.4f %12.3f\n", cs.name, cs.b, T*1e3, sf, sf*c/fc*1e3)
	}
	fmt.Printf("(C/N0 = %.0f dB-Hz, T = sqrt(u*/beta), sigma_f includes the %.3f chirp penalty;\n", cn0, pen)
	fmt.Println(" sigma_f scales as beta^(3/4): 10x less residual rate gives 5.6x better range rate)")
	// Threshold check: post-integration SNR at the shortest T must clear the
	// outlier knee for a search band of +-fs/2.
	T := math.Sqrt(us / beta)
	fs := 2 * 250e3 // complex rate covering +-200 kHz LEO Doppler plus margin
	N := int(T * fs)
	eta := math.Pow(10, cn0/10) / fs * ChirpPeakGain(us)
	fmt.Printf("raw case: N = T fs = %d samples at %.0f kS/s, post-FFT SNR %.1f dB, outlier probability %.1e\n",
		N, fs/1e3, db(float64(N)*eta), POutlier(eta, N))
	fmt.Println()
}

func main() {
	trials := flag.Int("trials", 20000, "Monte Carlo trials per point")
	flag.Parse()
	section1()
	section2()
	section3(*trials)
	section4(*trials)
	section5(*trials)
	section6()
}
