/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Thermistor law, fits and divider design. The law is written as
 * 1/T = P(x), x = ln(R/Rref), P a cubic. Derivatives of x(T) follow from
 * implicit differentiation of P(x(T)) = 1/T:
 *     x'  = -1 / (T^2 P'(x))
 *     x'' = 2 / (T^3 P'(x)) - P''(x) x'^2 / P'(x)
 */
#include "ntc.h"
#include <math.h>

const ntc_model NTC_REF = {10000.0, 3.354016e-3, 2.569850e-4, 2.620131e-6, 6.383091e-8};

static double p(const ntc_model *m, double x) { return m->a + x * (m->b + x * (m->c + x * m->d)); }
static double dp(const ntc_model *m, double x) { return m->b + x * (2.0 * m->c + 3.0 * x * m->d); }
static double d2p(const ntc_model *m, double x) { return 2.0 * m->c + 6.0 * x * m->d; }

double ntc_inv_t(const ntc_model *m, double r) { return p(m, log(r / m->rref)); }
double ntc_t(const ntc_model *m, double r) { return 1.0 / ntc_inv_t(m, r); }

double ntc_r(const ntc_model *m, double t)
{
    double y = 1.0 / t, x = (y - m->a) / m->b;
    for (int i = 0; i < 50; i++) {
        double dx = (p(m, x) - y) / dp(m, x);
        x -= dx;
        if (fabs(dx) < 1e-15) break;
    }
    return m->rref * exp(x);
}

static double xp(const ntc_model *m, double t)
{
    return -1.0 / (t * t * dp(m, log(ntc_r(m, t) / m->rref)));
}

double ntc_alpha(const ntc_model *m, double t) { return xp(m, t); }

double ntc_beta_between(const ntc_model *m, double t1, double t2)
{
    return log(ntc_r(m, t1) / ntc_r(m, t2)) / (1.0 / t1 - 1.0 / t2);
}

/* Solve the 3x3 system A z = y by Gaussian elimination with partial pivoting. */
static void solve3(double A[3][3], double y[3], double z[3])
{
    for (int k = 0; k < 3; k++) {
        int piv = k;
        for (int i = k + 1; i < 3; i++)
            if (fabs(A[i][k]) > fabs(A[piv][k])) piv = i;
        for (int j = 0; j < 3; j++) { double s = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = s; }
        double s = y[k]; y[k] = y[piv]; y[piv] = s;
        for (int i = k + 1; i < 3; i++) {
            double f = A[i][k] / A[k][k];
            for (int j = k; j < 3; j++) A[i][j] -= f * A[k][j];
            y[i] -= f * y[k];
        }
    }
    for (int k = 2; k >= 0; k--) {
        double s = y[k];
        for (int j = k + 1; j < 3; j++) s -= A[k][j] * z[j];
        z[k] = s / A[k][k];
    }
}

ntc_model sh_fit3(double rref, const double t[3], const double r[3])
{
    double A[3][3], y[3], z[3];
    for (int i = 0; i < 3; i++) {
        double x = log(r[i] / rref);
        A[i][0] = 1.0; A[i][1] = x; A[i][2] = x * x;
        y[i] = 1.0 / t[i];
    }
    solve3(A, y, z);
    return (ntc_model){rref, z[0], z[1], z[2], 0.0};
}

ntc_model sh_fit_ls(double rref, const double *t, const double *r, int n)
{
    double A[3][3] = {{0}}, y[3] = {0}, z[3];
    for (int k = 0; k < n; k++) {
        double x = log(r[k] / rref), phi[3] = {1.0, x, x * x};
        for (int i = 0; i < 3; i++) {
            y[i] += phi[i] / t[k];
            for (int j = 0; j < 3; j++) A[i][j] += phi[i] * phi[j];
        }
    }
    solve3(A, y, z);
    return (ntc_model){rref, z[0], z[1], z[2], 0.0};
}

ntc_model beta_model(double r25, double beta)
{
    return (ntc_model){r25, 1.0 / (T0_K + 25.0), 1.0 / beta, 0.0, 0.0};
}

double div_ratio(const ntc_model *m, double rs, double t)
{
    double rt = ntc_r(m, t);
    return rt / (rs + rt);
}

double div_dratio_dt(const ntc_model *m, double rs, double t)
{
    double rt = ntc_r(m, t);
    return rs * rt * xp(m, t) / ((rs + rt) * (rs + rt));
}

double rs_max_slope(const ntc_model *m, double t) { return ntc_r(m, t); }

/* d/dT ln|ratio'| = x''/x' + x' (Rs - Rt)/(Rs + Rt) = 0.
 * With q = -x''/x'^2 this is (Rs - Rt)/(Rs + Rt) = q, Rs = Rt (1+q)/(1-q). */
double rs_inflection(const ntc_model *m, double t)
{
    double rt = ntc_r(m, t), x = log(rt / m->rref);
    double x1 = -1.0 / (t * t * dp(m, x));
    double x2 = 2.0 / (t * t * t * dp(m, x)) - d2p(m, x) * x1 * x1 / dp(m, x);
    double q = -x2 / (x1 * x1);
    return rt * (1.0 + q) / (1.0 - q);
}

double rs_inflection_beta(double r_at_t, double beta, double t)
{
    return r_at_t * (beta - 2.0 * t) / (beta + 2.0 * t);
}

/* u_i = R_i/(Rs+R_i); u1 + u3 = 2 u2 clears to a linear equation in Rs. */
double rs_linearising(double r1, double r2, double r3)
{
    return (r1 * r2 + r2 * r3 - 2.0 * r1 * r3) / (r1 + r3 - 2.0 * r2);
}

double rs_minimax(const ntc_model *m, double t_lo, double t_hi)
{
    /* At Rs = R(t_hi) the hot end is at its own optimum and beats the cold
     * end; at Rs = R(t_lo) the reverse. Bisect in log Rs between them. */
    double a = log(ntc_r(m, t_hi)), b = log(ntc_r(m, t_lo));
    for (int i = 0; i < 200 && b - a > 1e-13; i++) {
        double c = 0.5 * (a + b), rs = exp(c);
        double g = fabs(div_dratio_dt(m, rs, t_lo)) - fabs(div_dratio_dt(m, rs, t_hi));
        if (g < 0.0) a = c; else b = c;
    }
    return exp(0.5 * (a + b));
}

double e96_nearest(double r)
{
    double dec = pow(10.0, floor(log10(r))), best = 0.0, err = INFINITY;
    for (int i = 0; i <= 96; i++) {
        double v = round(100.0 * pow(10.0, i / 96.0)) / 100.0 * dec;
        double e = fabs(log(v / r));
        if (e < err) { err = e; best = v; }
    }
    return best;
}
