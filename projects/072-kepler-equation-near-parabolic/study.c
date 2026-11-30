/*
 * Astron Built this AP
 * Project 072 | Numerical methods / Orbital mechanics | Kepler's equation near the parabolic limit
 * Author: Aditya (aditya-astron)
 * Date: 2026-11-30 IST
 *
 * Study driver: starter comparison, accuracy against a long double reference,
 * the near-parabolic error floor of the textbook residual and what it costs
 * in position for a sungrazing comet, an RK4 cross-check and timing.
 */
#include "kepler.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

static const double PI = 3.14159265358979323846;
static const double DEG = 3.14159265358979323846 / 180.0;

/* Test points in (0, pi]: a uniform set plus a log-spaced set toward M = 0,
 * where the e -> 1 trouble lives. */
#define NU 2000
#define NL 400
#define NPTS (NU + NL)
static double grid[NPTS];

static void build_grid(void)
{
    for (int i = 0; i < NU; ++i) grid[i] = PI * (i + 0.5) / NU;
    for (int i = 0; i < NL; ++i) grid[NU + i] = pow(10.0, -12.0 + 11.0 * i / (NL - 1));
}

static double rel_err(double E, long double Eref)
{
    return (double)(fabsl((long double)E - Eref) / fabsl(Eref));
}

static void section_reference(void)
{
    printf("1. Reference cases\n");
    int it;
    double E = kep_solve(235.4 * DEG, 0.4, &it);
    printf("   Vallado Ex 2-1  M = 235.4 deg, e = 0.4    E = %.12f deg"
           "  (book 220.512074767522)  %d iter\n", E / DEG, it);
    double F = kep_hyperbolic(40.69, 2.7696, &it);
    printf("   Curtis Ex 3.5   Mh = 40.69, e = 2.7696   F = %.6f"
           "            (book 3.4631)             %d iter\n", F, it);
    double Mk = kep_markley(235.4 * DEG, 0.4);
    printf("   Markley, same Vallado case               E = %.12f deg\n\n", Mk / DEG);
}

typedef struct {
    const char *name;
    int halley;
    double (*start)(double, double);
} method_t;

static void section_starters(void)
{
    static const double ecc[] = {0.1, 0.5, 0.9, 0.99, 0.999, 0.999999};
    static const method_t meth[] = {
        {"Newton, E0 = M     ", 0, kep_start_M},
        {"Newton, E0 = pi    ", 0, kep_start_pi},
        {"Newton, E0 = M+.85e", 0, kep_start_danby},
        {"Halley, E0 = M+.85e", 1, kep_start_danby},
    };
    const double tol = 1e-12;
    const int cap = 50;

    printf("2. Starters on the textbook residual (|dE| <= 1e-12, cap 50; %d points per e)\n", NPTS);
    printf("   %-20s", "method / e");
    for (size_t j = 0; j < sizeof ecc / sizeof *ecc; ++j) printf("  %9g", ecc[j]);
    printf("\n");

    for (size_t m = 0; m < sizeof meth / sizeof *meth; ++m) {
        printf("   %-20s", meth[m].name);
        for (size_t j = 0; j < sizeof ecc / sizeof *ecc; ++j) {
            int worst = 0, fails = 0;
            double sum = 0.0;
            for (int i = 0; i < NPTS; ++i) {
                int it;
                if (meth[m].halley)
                    kep_halley_naive(grid[i], ecc[j], meth[m].start, tol, cap, &it);
                else
                    kep_newton_naive(grid[i], ecc[j], meth[m].start, tol, cap, &it);
                if (it > cap) ++fails;
                if (it > worst) worst = it;
                sum += it;
            }
            if (fails) printf("  %4.1f/%2d!", sum / NPTS, fails);
            else       printf("  %5.2f/%2d ", sum / NPTS, worst);
        }
        printf("\n");
    }
    printf("   entries are mean/worst iterations; '!' marks mean/number of points that hit the cap\n");

    printf("   bracketed solver (accurate residual, Markley cubic starter):\n   %-20s", "");
    for (size_t j = 0; j < sizeof ecc / sizeof *ecc; ++j) {
        int worst = 0;
        double sum = 0.0;
        for (int i = 0; i < NPTS; ++i) {
            int it;
            kep_solve(grid[i], ecc[j], &it);
            if (it > worst) worst = it;
            sum += it;
        }
        printf("  %5.2f/%2d ", sum / NPTS, worst);
    }
    printf("\n\n");
}

static void section_accuracy(void)
{
    printf("3. Accuracy against the long double reference, max |E - Eref| / Eref over the grid\n");
    printf("   %-10s %13s %13s %13s %13s %10s\n", "1 - e", "naive Newton", "floor bound",
           "Markley", "bracketed", "ratio");
    for (int k = 1; k <= 13; k += (k < 3 ? 1 : 2)) {
        double e = 1.0 - pow(10.0, -k);
        double mx_naive = 0, mx_mark = 0, mx_solve = 0, mx_bound = 0, mx_ratio = 0;
        for (int i = 0; i < NPTS; ++i) {
            double M = grid[i];
            long double Er = kep_reference(M, e);
            int it;
            /* tol = 0 forces the iteration to run until the cap, so the
             * reported error is the residual noise floor, not the stopping rule. */
            double En = kep_newton_naive(M, e, kep_start_pi, 0.0, 60, &it);
            double Em = kep_markley(M, e);
            double Es = kep_solve(M, e, &it);
            double rn = rel_err(En, Er);
            /* Rounding in E - e sin E - M is about eps*(E + e sin E + M) <= 3 eps E;
             * dividing by f' gives the relative noise floor eps / f'. */
            double fp = (1.0 - e) + 2.0 * e * pow(sin(0.5 * (double)Er), 2);
            double bound = DBL_EPSILON / fp;
            if (rn > mx_naive) mx_naive = rn;
            if (bound > mx_bound) mx_bound = bound;
            if (rn / bound > mx_ratio) mx_ratio = rn / bound;
            double rm = rel_err(Em, Er), rs = rel_err(Es, Er);
            if (rm > mx_mark) mx_mark = rm;
            if (rs > mx_solve) mx_solve = rs;
        }
        printf("   1e-%-6d %13.2e %13.2e %13.2e %13.2e %10.2f\n",
               k, mx_naive, mx_bound, mx_mark, mx_solve, mx_ratio);
    }
    printf("   ratio = max over points of naive error / (eps / f'(E)); bracketed error is in units of\n"
           "   DBL_EPSILON = %.2e, i.e. the problem itself is well conditioned (cond <= 1)\n\n",
           DBL_EPSILON);
}

/* A sungrazing new comet from the Oort cloud: q = 0.0055 AU, e = 0.999999
 * (a = 5500 AU, P ~ 4e5 yr).
 * Position near perihelion from the three solvers, compared in metres. */
static void section_comet(void)
{
    const double GM = 1.32712440018e20;        /* m^3/s^2 */
    const double AU = 1.495978707e11;
    const double q = 0.0055 * AU, e = 0.999999;
    const double a = q / (1.0 - e);
    const double n = sqrt(GM / (a * a * a));
    const double b = a * sqrt((1.0 - e) * (1.0 + e));
    static const double hours[] = {0.25, 1.0, 3.0, 12.0, 48.0, 240.0};

    printf("4. Sungrazing comet, q = 0.0055 AU, e = 0.999999 (a = %.0f AU): position error vs reference\n", a / AU);
    printf("   %8s %14s %10s %13s %13s %13s\n", "t - Tp", "M (rad)", "r (AU)", "naive (m)",
           "Markley (m)", "bracketed (m)");
    for (size_t i = 0; i < sizeof hours / sizeof *hours; ++i) {
        double M = n * hours[i] * 3600.0;
        long double Er = kep_reference(M, e);
        double xr = (double)(a * (cosl(Er) - e)), yr = (double)(b * sinl(Er));
        double Es[3];
        int it;
        Es[0] = kep_newton_naive(M, e, kep_start_pi, 0.0, 60, &it);
        Es[1] = kep_markley(M, e);
        Es[2] = kep_solve(M, e, &it);
        double err[3];
        for (int k = 0; k < 3; ++k) {
            /* a (cos E - e) loses digits near perihelion; use the exact
             * perturbation a*(cos E - cos Er) = -2a sin((E+Er)/2) sin((E-Er)/2). */
            double dE = (double)((long double)Es[k] - Er);
            double sm = sin((double)Er + 0.5 * dE);
            double dx = -2.0 * a * sm * sin(0.5 * dE);
            double dy = 2.0 * b * cos((double)Er + 0.5 * dE) * sin(0.5 * dE);
            err[k] = hypot(dx, dy);
        }
        double r = hypot(xr, yr);
        printf("   %6.2f h %14.4e %10.5f %13.3e %13.3e %13.3e\n",
               hours[i], M, r / AU, err[0], err[1], err[2]);
    }
    printf("\n");
}

/* Two-body RK4 from perigee in units mu = a = 1, checked against Kepler. */
static void rk4_orbit(double e, double t_end, int steps, double *x, double *y)
{
    double s[4] = {1.0 - e, 0.0, 0.0, sqrt((1.0 + e) / (1.0 - e))};
    double h = t_end / steps;
    for (int i = 0; i < steps; ++i) {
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
    *x = s[0]; *y = s[1];
}

static void section_rk4(void)
{
    const double e = 0.7, t = 4.0;
    int it;
    double E = kep_solve(t, e, &it);
    double xk = cos(E) - e, yk = sqrt(1 - e * e) * sin(E);
    printf("5. RK4 cross-check, e = 0.7, t = 4.0 (period 2 pi), from perigee\n");
    double prev = 0.0;
    for (int steps = 2500; steps <= 20000; steps *= 2) {
        double x, y;
        rk4_orbit(e, t, steps, &x, &y);
        double err = hypot(x - xk, y - yk);
        printf("   %6d steps  |r_rk4 - r_kepler| = %.3e", steps, err);
        if (prev > 0.0) printf("   ratio %.2f", prev / err);
        printf("\n");
        prev = err;
    }
    printf("\n");
}

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void section_timing(void)
{
    enum { N = 200000 };
    static double Ms[N], es[N];
    unsigned long long x = 88172645463325252ULL;
    for (int i = 0; i < N; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        Ms[i] = PI * (double)(x >> 11) / 9007199254740992.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        es[i] = 0.99 * (double)(x >> 11) / 9007199254740992.0;
    }
    volatile double sink = 0.0;
    int it;
    double t0;

    printf("6. Cost per solve, M uniform on (0, pi), e uniform on [0, 0.99] (machine dependent)\n");
    t0 = now_ns();
    for (int i = 0; i < N; ++i) sink += kep_newton_naive(Ms[i], es[i], kep_start_danby, 1e-14, 50, &it);
    printf("   Newton, Danby start, tol 1e-14   %6.1f ns\n", (now_ns() - t0) / N);
    t0 = now_ns();
    for (int i = 0; i < N; ++i) sink += kep_markley(Ms[i], es[i]);
    printf("   Markley, non-iterative           %6.1f ns\n", (now_ns() - t0) / N);
    t0 = now_ns();
    for (int i = 0; i < N; ++i) sink += kep_solve(Ms[i], es[i], &it);
    printf("   bracketed, accurate residual     %6.1f ns\n", (now_ns() - t0) / N);
    (void)sink;
}

int main(void)
{
    build_grid();
    section_reference();
    section_starters();
    section_accuracy();
    section_comet();
    section_rk4();
    section_timing();
    return 0;
}
