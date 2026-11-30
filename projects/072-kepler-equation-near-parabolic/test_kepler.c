/*
 * Astron Built this AP
 * Project 072 | Numerical methods / Orbital mechanics | Kepler's equation near the parabolic limit
 * Author: Aditya (aditya-astron)
 * Date: 2026-11-30 IST
 *
 * Verification: textbook cases, series and residual identities, accuracy of
 * every solver against the long double reference, branch handling, and an
 * independent RK4 integration of the two-body problem.
 */
#include "kepler.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

static const double PI = 3.14159265358979323846;
static int failures = 0, checks = 0;

static void check(int ok, const char *what, double got, double lim)
{
    ++checks;
    if (!ok) ++failures;
    printf("  [%s] %-58s %11.3e  (limit %.1e)\n", ok ? "PASS" : "FAIL", what, got, lim);
}

static double grid_M(int i, int nu, int nl)
{
    if (i < nu) return PI * (i + 0.5) / nu;
    return pow(10.0, -12.0 + 11.0 * (i - nu) / (nl - 1));
}

int main(void)
{
    int it;
    const double deg = PI / 180.0;

    printf("Textbook cases\n");
    double E = kep_solve(235.4 * deg, 0.4, &it);
    check(fabs(E / deg - 220.512074767522) < 1e-11, "Vallado Ex 2-1, E (deg)",
          fabs(E / deg - 220.512074767522), 1e-11);
    E = kep_markley(235.4 * deg, 0.4);
    check(fabs(E / deg - 220.512074767522) < 1e-11, "Vallado Ex 2-1 via Markley",
          fabs(E / deg - 220.512074767522), 1e-11);
    double F = kep_hyperbolic(40.69, 2.7696, &it);
    check(fabs(F - 3.4631) < 5e-5, "Curtis Ex 3.5 hyperbolic F (4 figures)", fabs(F - 3.4631), 5e-5);
    check(fabs(2.7696 * sinh(F) - F - 40.69) < 1e-12, "hyperbolic residual", fabs(2.7696 * sinh(F) - F - 40.69), 1e-12);

    printf("Series for E - sin E\n");
    {
        /* x - sin x in long double keeps >= 50 good bits for x >= 0.3, so it
         * is an independent reference there; below that compare against the
         * long double series. */
        double w_dir = 0.0, w_ser = 0.0;
        for (int i = 1; i <= 1000; ++i) {
            double x = i / 1000.0;
            long double ref = x >= 0.3 ? (long double)x - sinl((long double)x)
                                       : kep_e_minus_sinl((long double)x);
            double r = (double)fabsl((kep_e_minus_sin(x) - ref) / ref);
            if (x >= 0.3) { if (r > w_dir) w_dir = r; }
            else if (r > w_ser) w_ser = r;
        }
        check(w_dir < 4 * DBL_EPSILON, "series vs long double x - sin x, x in [0.3, 1]", w_dir, 4 * DBL_EPSILON);
        check(w_ser < 4 * DBL_EPSILON, "series vs long double series, x in (0, 0.3)", w_ser, 4 * DBL_EPSILON);
        double lo = kep_e_minus_sin(nextafter(1.0, 0.0)), hi = kep_e_minus_sin(1.0);
        check(fabs(hi - lo) / hi < 8 * DBL_EPSILON, "continuity at the x = 1 switch", fabs(hi - lo) / hi, 8 * DBL_EPSILON);
        double x = 1e-5, approx = x * x * x / 6.0 * (1.0 - x * x / 20.0);
        check(fabs(kep_e_minus_sin(x) / approx - 1.0) < 2 * DBL_EPSILON, "x = 1e-5 against x^3/6 (1 - x^2/20)",
              fabs(kep_e_minus_sin(x) / approx - 1.0), 2 * DBL_EPSILON);
    }

    printf("Accuracy over (0, pi] with a log tail to 1e-12\n");
    {
        static const double ecc[] = {0.0, 0.3, 0.7, 0.9, 0.99, 0.9999, 1 - 1e-8, 1 - 1e-12};
        double w_solve = 0, w_mark = 0, w_floor = 0;
        int w_it = 0, w_pi = 0;
        for (size_t j = 0; j < sizeof ecc / sizeof *ecc; ++j) {
            double e = ecc[j];
            for (int i = 0; i < 2400; ++i) {
                double M = grid_M(i, 2000, 400);
                long double Er = kep_reference(M, e);
                double Es = kep_solve(M, e, &it);
                if (it > w_it) w_it = it;
                double r = (double)fabsl((Es - Er) / Er);
                if (r > w_solve) w_solve = r;

                double fp = (1.0 - e) + 2.0 * e * pow(sin(0.5 * (double)Er), 2);
                double rm = (double)fabsl((kep_markley(M, e) - Er) / Er) / (DBL_EPSILON / fp);
                if (rm > w_mark) w_mark = rm;

                int itn;
                double En = kep_newton_naive(M, e, kep_start_pi, 0.0, 60, &itn);
                double rn = (double)fabsl((En - Er) / Er) / (DBL_EPSILON / fp);
                if (rn > w_floor) w_floor = rn;
                kep_newton_naive(M, e, kep_start_pi, 1e-8, 200, &itn);
                if (itn > w_pi) w_pi = itn;
            }
        }
        check(w_solve < 2 * DBL_EPSILON, "bracketed solver relative error, all e", w_solve, 2 * DBL_EPSILON);
        check(w_it <= 5, "bracketed solver worst iteration count", w_it, 5);
        check(w_floor < 3.0, "naive Newton error / (eps / f'(E))", w_floor, 3.0);
        check(w_mark < 5.0, "Markley error / (eps / f'(E))", w_mark, 5.0);
        check(w_pi <= 30, "Newton from E0 = pi to |dE| < 1e-8, worst iterations", w_pi, 30);
    }

    printf("Branches and symmetry\n");
    {
        double a = kep_solve(10 * PI + 0.3, 0.6, &it) - 10 * PI;
        double b = kep_solve(0.3, 0.6, &it);
        check(fabs(a - b) < 1e-13, "E(M + 10 pi) - 10 pi = E(M)", fabs(a - b), 1e-13);
        double c = kep_solve(-0.3, 0.6, &it);
        check(fabs(c + b) == 0.0, "odd symmetry E(-M) = -E(M)", fabs(c + b), 0.0);
        double d = kep_solve(PI, 0.95, &it);
        check(fabs(d - PI) < 1e-15, "apoapsis M = pi gives E = pi", fabs(d - PI), 1e-15);
        double z = kep_solve(-7.5, 0.3, &it);
        check(fabs(z - 0.3 * sin(z) + 7.5) < 4e-15, "negative M off the principal branch, residual",
              fabs(z - 0.3 * sin(z) + 7.5), 4e-15);
    }

    printf("Independent RK4 propagation (mu = a = 1, e = 0.7, t = 4.0 from perigee)\n");
    {
        const double e = 0.7, t = 4.0;
        double s[4] = {1.0 - e, 0.0, 0.0, sqrt((1.0 + e) / (1.0 - e))};
        const int n = 10000;
        const double h = t / n;
        for (int i = 0; i < n; ++i) {
            double k[4][4], u[4];
            for (int st = 0; st < 4; ++st) {
                double c = st == 0 ? 0.0 : (st == 3 ? 1.0 : 0.5);
                for (int j = 0; j < 4; ++j) u[j] = s[j] + (st ? c * h * k[st - 1][j] : 0.0);
                double r3 = pow(u[0] * u[0] + u[1] * u[1], 1.5);
                k[st][0] = u[2]; k[st][1] = u[3];
                k[st][2] = -u[0] / r3; k[st][3] = -u[1] / r3;
            }
            for (int j = 0; j < 4; ++j)
                s[j] += h / 6.0 * (k[0][j] + 2 * k[1][j] + 2 * k[2][j] + k[3][j]);
        }
        double Ek = kep_solve(t, e, &it);
        double dx = s[0] - (cos(Ek) - e), dy = s[1] - sqrt(1 - e * e) * sin(Ek);
        check(hypot(dx, dy) < 1e-10, "|r_rk4 - r_kepler|", hypot(dx, dy), 1e-10);
    }

    printf("\n%d/%d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}
