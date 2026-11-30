/*
 * Astron Built this AP
 * Project 072 | Numerical methods / Orbital mechanics | Kepler's equation near the parabolic limit
 * Author: Aditya (aditya-astron)
 * Date: 2026-11-30 IST
 */
#include "kepler.h"

#include <float.h>
#include <math.h>

static const double PI = 3.14159265358979323846;
static const double TWO_PI = 6.28318530717958647692;

double kep_wrap(double M, double *base)
{
    double b = TWO_PI * nearbyint(M / TWO_PI);
    if (base) *base = b;
    return M - b;
}

/* E0 = M is the obvious guess; it lands where f' = 1 - e cos M is tiny when
 * e -> 1 and M -> 0, so the first step is thrown far to the right. */
double kep_start_M(double M, double e) { (void)e; return M; }

/* E0 = pi: f is convex on (0, pi) and f(pi) = pi - M >= 0, so Newton from the
 * right end converges monotonically for every e < 1. */
double kep_start_pi(double M, double e) { (void)M; (void)e; return PI; }

/* Danby's E0 = M + 0.85 e (folded into [0, pi]). */
double kep_start_danby(double M, double e)
{
    double E = M + 0.85 * e;
    return E > PI ? PI : E;
}

/* Run an iteration on the reduced problem m in [0, pi] and map back. */
typedef double (*step_fn)(double E, double m, double e);

static double iterate(double M, double e, double (*start)(double, double),
                      step_fn step, double tol, int max_it, int *iters)
{
    double base, m = kep_wrap(M, &base);
    double s = m < 0.0 ? -1.0 : 1.0;
    m = fabs(m);

    double E = start(m, e);
    int k = 0;
    for (;;) {
        if (k >= max_it) { k = max_it + 1; break; }
        double dE = step(E, m, e);
        E -= dE;
        ++k;
        if (fabs(dE) <= tol) break;
    }
    if (iters) *iters = k;
    return base + s * E;
}

static double newton_step(double E, double m, double e)
{
    return (E - e * sin(E) - m) / (1.0 - e * cos(E));
}

static double halley_step(double E, double m, double e)
{
    double f = E - e * sin(E) - m;
    double f1 = 1.0 - e * cos(E);
    double f2 = e * sin(E);
    return f / (f1 - 0.5 * f * f2 / f1);
}

double kep_newton_naive(double M, double e, double (*start)(double, double),
                        double tol, int max_it, int *iters)
{
    return iterate(M, e, start, newton_step, tol, max_it, iters);
}

double kep_halley_naive(double M, double e, double (*start)(double, double),
                        double tol, int max_it, int *iters)
{
    return iterate(M, e, start, halley_step, tol, max_it, iters);
}

/* Markley, "Kepler equation solver", Celest. Mech. Dyn. Astron. 63 (1995).
 * A Pade-type cubic in E fitted at M = 0 and M = pi gives E1 in closed form,
 * then one step of a 5th-order Householder-like correction. */
double kep_markley(double M, double e)
{
    double base, m = kep_wrap(M, &base);
    double s = m < 0.0 ? -1.0 : 1.0;
    m = fabs(m);
    if (m == 0.0) return base;

    const double pi2 = PI * PI;
    double alpha = (3.0 * pi2 + 1.6 * PI * (PI - m) / (1.0 + e)) / (pi2 - 6.0);
    double d = 3.0 * (1.0 - e) + alpha * e;
    double q = 2.0 * alpha * d * (1.0 - e) - m * m;
    double r = 3.0 * alpha * d * (d - 1.0 + e) * m + m * m * m;
    double w = pow(fabs(r) + sqrt(q * q * q + r * r), 2.0 / 3.0);
    double E = (2.0 * r * w / (w * w + w * q + q * q) + m) / d;

    double se = e * sin(E), ce = e * cos(E);
    double f0 = E - se - m;
    double f1 = 1.0 - ce, f2 = se, f3 = ce, f4 = -se;
    double d3 = -f0 / (f1 - 0.5 * f0 * f2 / f1);
    double d4 = -f0 / (f1 + 0.5 * d3 * f2 + d3 * d3 * f3 / 6.0);
    double d5 = -f0 / (f1 + 0.5 * d4 * f2 + d4 * d4 * f3 / 6.0
                       + d4 * d4 * d4 * f4 / 24.0);
    return base + s * (E + d5);
}

/* E - sin E = E^3/3! - E^5/5! + ...  For |E| >= 1, E - sin E >= 0.158 |E| and
 * the direct difference loses at most ~3 bits. */
double kep_e_minus_sin(double E)
{
    if (fabs(E) >= 1.0) return E - sin(E);
    const double E2 = E * E;
    double term = E * E2 / 6.0, sum = 0.0;
    for (int k = 2;; ++k) {          /* term k-1 is E^(2k-1) / (2k-1)! */
        sum += term;
        term *= -E2 / ((2.0 * k) * (2.0 * k + 1.0));
        if (fabs(term) <= 0.25 * DBL_EPSILON * fabs(sum)) break;
    }
    return sum;
}

long double kep_e_minus_sinl(long double E)
{
    if (fabsl(E) >= 1.0L) return E - sinl(E);
    const long double E2 = E * E;
    long double term = E * E2 / 6.0L, sum = 0.0L;
    for (int k = 2;; ++k) {          /* term k-1 is E^(2k-1) / (2k-1)! */
        sum += term;
        term *= -E2 / ((2.0L * k) * (2.0L * k + 1.0L));
        if (fabsl(term) <= 0.25L * LDBL_EPSILON * fabsl(sum)) break;
    }
    return sum;
}

/* The accurate residual.  1 - e is exact for e in [0.5, 1] (Sterbenz) and
 * both terms are non-negative for E in [0, pi], so f carries only a few ulps
 * of relative error in M no matter how close e is to 1. */
double kep_solve(double M, double e, int *iters)
{
    double base, m = kep_wrap(M, &base);
    double s = m < 0.0 ? -1.0 : 1.0;
    m = fabs(m);
    int k = 0;
    if (m == 0.0) { if (iters) *iters = 0; return base; }

    const double ome = 1.0 - e;
    double lo = 0.0, hi = PI;
    /* Markley's cubic starter, without its correction step. */
    const double pi2 = PI * PI;
    double alpha = (3.0 * pi2 + 1.6 * PI * (PI - m) / (1.0 + e)) / (pi2 - 6.0);
    double d = 3.0 * ome + alpha * e;
    double q = 2.0 * alpha * d * ome - m * m;
    double r = 3.0 * alpha * d * (d - ome) * m + m * m * m;
    double w = pow(r + sqrt(q * q * q + r * r), 2.0 / 3.0);
    double E = (2.0 * r * w / (w * w + w * q + q * q) + m) / d;
    if (!(E > lo && E < hi)) E = 0.5 * (lo + hi);

    for (k = 1; k <= 60; ++k) {
        double f = ome * E + e * kep_e_minus_sin(E) - m;
        if (f == 0.0) break;
        if (f > 0.0) hi = E; else lo = E;
        double sh = sin(0.5 * E);
        double fp = ome + 2.0 * e * sh * sh;
        double dE = -f / fp;
        /* Test the step before the bracket: near the root a sub-ulp step
         * leaves E on the bracket edge, which must not trigger a bisection. */
        if (fabs(dE) <= 4.0 * DBL_EPSILON * E) { E += dE; break; }
        double En = E + dE;
        E = (En > lo && En < hi) ? En : 0.5 * (lo + hi);   /* else bisect */
    }
    if (iters) *iters = k;
    return base + s * E;
}

long double kep_reference(long double M, long double e)
{
    const long double TWO_PIL = 6.283185307179586476925286766559L;
    const long double PIL = 3.141592653589793238462643383279L;
    long double base = TWO_PIL * nearbyintl(M / TWO_PIL);
    long double m = M - base;
    long double s = m < 0.0L ? -1.0L : 1.0L;
    m = fabsl(m);
    if (m == 0.0L) return base;

    const long double ome = 1.0L - e;
    long double lo = 0.0L, hi = PIL;
    long double E = (long double)kep_markley((double)m, (double)e);
    if (!(E > lo && E < hi)) E = 0.5L * (lo + hi);

    for (int k = 0; k < 200; ++k) {
        long double f = ome * E + e * kep_e_minus_sinl(E) - m;
        if (f == 0.0L) break;
        if (f > 0.0L) hi = E; else lo = E;
        long double sh = sinl(0.5L * E);
        long double dE = -f / (ome + 2.0L * e * sh * sh);
        if (fabsl(dE) <= 4.0L * LDBL_EPSILON * E) { E += dE; break; }
        long double En = E + dE;
        E = (En > lo && En < hi) ? En : 0.5L * (lo + hi);
    }
    return base + s * E;
}

/* M = e sinh F - F.  For large |M| the root is near log(2|M|/e); the +1.8
 * keeps the guess on the convex side for small |M|, where Newton then
 * descends monotonically. */
double kep_hyperbolic(double Mh, double e, int *iters)
{
    double s = Mh < 0.0 ? -1.0 : 1.0, m = fabs(Mh);
    if (m == 0.0) { if (iters) *iters = 0; return 0.0; }
    double F = log(2.0 * m / e + 1.8);
    int k;
    for (k = 1; k <= 100; ++k) {
        double dF = (e * sinh(F) - F - m) / (e * cosh(F) - 1.0);
        F -= dF;
        if (fabs(dF) <= 4.0 * DBL_EPSILON * (F > 1.0 ? F : 1.0)) break;
    }
    if (iters) *iters = k;
    return s * F;
}
