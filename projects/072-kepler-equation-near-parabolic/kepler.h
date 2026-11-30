/*
 * Astron Built this AP
 * Project 072 | Numerical methods / Orbital mechanics | Kepler's equation near the parabolic limit
 * Author: Aditya (aditya-astron)
 * Date: 2026-11-30 IST
 *
 * Solvers for the elliptic Kepler equation  M = E - e sin E  and the
 * hyperbolic one  M = e sinh F - F.  All elliptic routines take any real M and
 * return E on the same 2*pi branch as M.
 */
#ifndef KEPLER_H
#define KEPLER_H

/* M wrapped to [-pi, pi], plus the 2*pi*k that was removed. */
double kep_wrap(double M, double *base);

/* Starting guesses for M already in [0, pi]. */
double kep_start_M(double M, double e);
double kep_start_pi(double M, double e);
double kep_start_danby(double M, double e); /* M + 0.85 e */

/* Textbook Newton / Halley on f = E - e sin E - M.  Stops when |dE| <= tol or
 * after max_it steps; *iters gets the count (max_it+1 means it never met tol). */
double kep_newton_naive(double M, double e, double (*start)(double, double),
                        double tol, int max_it, int *iters);
double kep_halley_naive(double M, double e, double (*start)(double, double),
                        double tol, int max_it, int *iters);

/* Markley (1995) non-iterative solver: cubic starter + one 5th-order step. */
double kep_markley(double M, double e);

/* Bracketed Newton on the cancellation-free residual
 *   f = (1-e) E + e (E - sin E) - M,   f' = (1-e) + 2 e sin^2(E/2),
 * with E - sin E from its series when |E| < 1. */
double kep_solve(double M, double e, int *iters);

/* Same algorithm in long double; used as the reference solution. */
long double kep_reference(long double M, long double e);

/* E - sin E without cancellation (series for |E| < 1). */
double kep_e_minus_sin(double E);
long double kep_e_minus_sinl(long double E);

/* Hyperbolic Kepler equation, Newton from a log starter. */
double kep_hyperbolic(double Mh, double e, int *iters);

#endif
