/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Analog side of a spacecraft housekeeping thermistor channel: the R(T)
 * characteristic, curve fits, the divider resistor choice and the ADC
 * error budget. All temperatures in kelvin unless a name ends in _c.
 */
#ifndef NTC_H
#define NTC_H

#define T0_K 273.15

/* Extended Steinhart-Hart in the R/R25 form used by Vishay NTCLE parts:
 *   1/T = a + b x + c x^2 + d x^3,  x = ln(R / Rref).
 * With Rref = R25 the plain 3-term Steinhart-Hart is the same form with
 * d = 0 and a, b, c refitted. */
typedef struct {
    double rref, a, b, c, d;
} ntc_model;

/* Reference part: 10 kOhm, B25/85 = 3977 K (NTCLE100E3103 coefficients). */
extern const ntc_model NTC_REF;

double ntc_inv_t(const ntc_model *m, double r);          /* 1/T          */
double ntc_t(const ntc_model *m, double r);              /* T in K       */
double ntc_r(const ntc_model *m, double t);              /* R(T), Newton */
double ntc_alpha(const ntc_model *m, double t);          /* (1/R) dR/dT  */
double ntc_beta_between(const ntc_model *m, double t1, double t2);

/* 3-term Steinhart-Hart through three (T, R) points (d = 0 result). */
ntc_model sh_fit3(double rref, const double t[3], const double r[3]);
/* Beta model through (25 C, R25) with the given B: 1/T = 1/T25 + ln(R/R25)/B */
ntc_model beta_model(double r25, double beta);
/* Least-squares 3-term Steinhart-Hart in 1/T over n points. */
ntc_model sh_fit_ls(double rref, const double *t, const double *r, int n);

/* Divider: Vref - Rs - node - Rt - GND, ratio = Rt / (Rs + Rt). */
double div_ratio(const ntc_model *m, double rs, double t);
double div_dratio_dt(const ntc_model *m, double rs, double t);
/* Rs maximising |d ratio/dT| at a fixed t. Since d ratio/dT = Rs Rt' / (Rs+Rt)^2
 * and Rt' does not depend on Rs, the optimum is Rs = R(t) for any R(T) law. */
double rs_max_slope(const ntc_model *m, double t);
/* Rs placing the inflection (steepest, locally most linear point) of
 * ratio(T) at t: numerical root of d2 ratio/dT2 = 0 on the true curve. */
double rs_inflection(const ntc_model *m, double t);
/* Same for a pure Beta part, closed form: Rs = R(T) (B - 2T) / (B + 2T). */
double rs_inflection_beta(double r_at_t, double beta, double t);
/* Rs making ratio(T1)-ratio(T2) = ratio(T2)-ratio(T3) (three-point linearising). */
double rs_linearising(double r1, double r2, double r3);
/* Rs equalising |d ratio/dT| at t_lo and t_hi (bisection). Since |S(T)| is
 * unimodal in T, this minimises the worst-case degC/LSB over [t_lo, t_hi]. */
double rs_minimax(const ntc_model *m, double t_lo, double t_hi);
/* Nearest E96 value. */
double e96_nearest(double r);

#endif
