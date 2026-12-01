/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Design study for one housekeeping temperature channel: 10 kOhm NTC on the
 * low side of a divider from the ADC reference, 12-bit ratiometric SAR ADC,
 * operating range -40..+85 C, table range -40..+125 C.
 */
#include <math.h>
#include <stdio.h>
#include "lut.h"
#include "ntc.h"

#define C2K(c) ((c) + T0_K)

static const double OP_LO = -40.0, OP_HI = 85.0, OP_MID = 22.5;
static const double TB_LO = -40.0, TB_HI = 125.0;

/* Error-budget assumptions (per channel, worst case over life). */
static const double TOL_R25 = 0.01;   /* thermistor R25 interchangeability */
static const double TOL_B = 0.005;    /* B-value tolerance                */
static const double TOL_RS = 0.001;   /* 0.1 % thin-film series resistor  */
static const double INL_LSB = 2.0;    /* ADC INL                          */
static const double VREF = 3.3;       /* continuous excitation            */
static const double DISS = 1.5e-3;    /* dissipation constant, W/K        */

static double max_fit_err(const ntc_model *fit, double lo_c, double hi_c)
{
    double e = 0.0;
    for (double c = lo_c; c <= hi_c + 1e-9; c += 0.25) {
        double r = ntc_r(&NTC_REF, C2K(c));
        double d = fabs(ntc_t(fit, r) - C2K(c));
        if (d > e) e = d;
    }
    return e;
}

static double degc_per_lsb(double rs, double c)
{
    return 1.0 / (fabs(div_dratio_dt(&NTC_REF, rs, C2K(c))) * ADC_CODES);
}

static double worst_lsb(double rs, double lo_c, double hi_c, double *at)
{
    double w = 0.0;
    for (double c = lo_c; c <= hi_c + 1e-9; c += 0.5) {
        double v = degc_per_lsb(rs, c);
        if (v > w) { w = v; *at = c; }
    }
    return w;
}

static double lut_max_err(const lut_table *L, double rs, int *at)
{
    double e = 0.0;
    for (int c = L->code_lo; c <= L->code_hi; c++) {
        int16_t v;
        lut_convert(L, (uint16_t)c, &v);
        double d = fabs(v / 100.0 - (code_to_t_exact(&NTC_REF, rs, c) - T0_K));
        if (d > e) { e = d; *at = c; }
    }
    return e;
}

int main(void)
{
    printf("== Reference thermistor (extended Steinhart-Hart, R25 = 10 kOhm) ==\n");
    printf("B25/85 from the coefficients: %.2f K  (datasheet 3977 K)\n",
           ntc_beta_between(&NTC_REF, C2K(25), C2K(85)));
    printf("alpha(25 C) = %.3f %%/K\n\n", 100.0 * ntc_alpha(&NTC_REF, C2K(25)));

    printf("== Curve models vs the reference law, max |dT| ==\n");
    ntc_model beta = beta_model(10000.0, ntc_beta_between(&NTC_REF, C2K(25), C2K(85)));
    double t3[3] = {C2K(-40), C2K(25), C2K(125)}, r3[3];
    for (int i = 0; i < 3; i++) r3[i] = ntc_r(&NTC_REF, t3[i]);
    ntc_model sh3 = sh_fit3(10000.0, t3, r3);
    double tl[166], rl[166];
    int n = 0;
    for (int c = -40; c <= 125; c++, n++) { tl[n] = C2K(c); rl[n] = ntc_r(&NTC_REF, tl[n]); }
    ntc_model shl = sh_fit_ls(10000.0, tl, rl, n);
    printf("%-34s %10s %10s\n", "model", "-40..85 C", "-40..125 C");
    printf("%-34s %8.1f mK %7.1f mK\n", "Beta, B25/85", 1e3 * max_fit_err(&beta, -40, 85), 1e3 * max_fit_err(&beta, -40, 125));
    printf("%-34s %8.1f mK %7.1f mK\n", "Steinhart-Hart, -40/25/125 C", 1e3 * max_fit_err(&sh3, -40, 85), 1e3 * max_fit_err(&sh3, -40, 125));
    printf("%-34s %8.1f mK %7.1f mK\n", "Steinhart-Hart, least squares 1/T", 1e3 * max_fit_err(&shl, -40, 85), 1e3 * max_fit_err(&shl, -40, 125));
    printf("\n");

    printf("== Series resistor for -40..+85 C (mid %.1f C) ==\n", OP_MID);
    double bmid = ntc_beta_between(&NTC_REF, C2K(OP_LO), C2K(OP_HI));
    double opts[5] = {
        rs_max_slope(&NTC_REF, C2K(OP_MID)),
        rs_inflection(&NTC_REF, C2K(OP_MID)),
        rs_inflection_beta(ntc_r(&NTC_REF, C2K(OP_MID)), bmid, C2K(OP_MID)),
        rs_linearising(ntc_r(&NTC_REF, C2K(OP_LO)), ntc_r(&NTC_REF, C2K(OP_MID)), ntc_r(&NTC_REF, C2K(OP_HI))),
        rs_minimax(&NTC_REF, C2K(OP_LO), C2K(OP_HI))};
    const char *names[5] = {"max slope at mid, Rs = R(Tm)", "inflection at mid (exact law)",
                            "inflection at mid (Beta formula)", "3-point linearising", "minimax degC/LSB over range"};
    printf("%-33s %9s %8s %11s %11s %14s %6s\n", "criterion", "Rs exact", "E96", "C/LSB -40", "C/LSB +85",
           "worst C/LSB", "codes");
    for (int i = 0; i < 5; i++) {
        double rs = e96_nearest(opts[i]), at = 0.0;
        double w = worst_lsb(rs, OP_LO, OP_HI, &at);
        int span = t_to_code(&NTC_REF, rs, C2K(OP_LO)) - t_to_code(&NTC_REF, rs, C2K(OP_HI));
        printf("%-33s %9.0f %8.0f %11.4f %11.4f %8.4f @%4.0f %6d\n", names[i], opts[i], rs,
               degc_per_lsb(rs, OP_LO), degc_per_lsb(rs, OP_HI), w, at, span);
    }
    double RS = e96_nearest(opts[4]);
    printf("Selected: Rs = %.0f Ohm (minimax, E96)\n\n", RS);

    printf("== Error budget, Rs = %.0f Ohm, worst case per term (degC) ==\n", RS);
    lut_table L;
    lut_build(&L, &NTC_REF, RS, 4, C2K(TB_LO), C2K(TB_HI));
    printf("%6s %7s %7s %7s %7s %7s %7s %7s %8s | %7s %7s\n", "T [C]", "C/LSB", "quant", "INL",
           "Rs", "R25", "B", "LUT", "selfheat", "sum", "RSS");
    const double temps[] = {-40, -20, 0, 25, 50, 85, 125};
    for (int i = 0; i < 7; i++) {
        double c = temps[i], t = C2K(c);
        double a = fabs(ntc_alpha(&NTC_REF, t));
        double lsb = degc_per_lsb(RS, c);
        double e_q = 0.5 * lsb, e_inl = INL_LSB * lsb;
        double e_rs = TOL_RS / a, e_r25 = TOL_R25 / a;
        /* B error: 1/T = 1/T25 + ln(R/R25)/B, so dT = T^2 |1/T - 1/T25| dB/B */
        double e_b = t * t * fabs(1.0 / t - 1.0 / C2K(25)) * TOL_B;
        int code = t_to_code(&NTC_REF, RS, t);
        double e_lut = 0.0;
        for (int dc = -16; dc <= 16; dc++) {
            int cc = code + dc;
            if (cc < L.code_lo || cc > L.code_hi) continue;
            int16_t v;
            lut_convert(&L, (uint16_t)cc, &v);
            double d = fabs(v / 100.0 - (code_to_t_exact(&NTC_REF, RS, cc) - T0_K));
            if (d > e_lut) e_lut = d;
        }
        double rt = ntc_r(&NTC_REF, t);
        double e_sh = VREF * VREF * rt / ((RS + rt) * (RS + rt)) / DISS;
        double sum = e_q + e_inl + e_rs + e_r25 + e_b + e_lut + e_sh;
        double rss = sqrt(e_q * e_q + e_inl * e_inl + e_rs * e_rs + e_r25 * e_r25 + e_b * e_b + e_lut * e_lut) + e_sh;
        printf("%6.0f %7.4f %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %8.3f | %7.3f %7.3f\n", c, lsb, e_q, e_inl,
               e_rs, e_r25, e_b, e_lut, e_sh, sum, rss);
    }
    printf("(RSS column adds self-heating linearly: it is a bias, not a random term)\n");
    double psh = VREF * VREF / (4.0 * RS);
    printf("Peak thermistor power at Rt = Rs: %.3f mW -> %.3f K; 10 %% duty excitation -> %.3f K\n\n",
           1e3 * psh, psh / DISS, 0.1 * psh / DISS);

    printf("== Firmware table size trade, -40..+125 C, exhaustive over in-range codes ==\n");
    printf("%6s %6s %7s %13s %12s\n", "h", "nodes", "bytes", "max err [C]", "at T [C]");
    for (unsigned s = 2; s <= 7; s++) {
        if (lut_build(&L, &NTC_REF, RS, s, C2K(TB_LO), C2K(TB_HI)) != 0) { printf("%6u  > %d nodes\n", 1u << s, LUT_MAX_NODES); continue; }
        int at = 0;
        double e = lut_max_err(&L, RS, &at);
        printf("%6u %6u %7u %13.3f %12.1f\n", 1u << s, L.n, 2u * L.n, e, code_to_t_exact(&NTC_REF, RS, at) - T0_K);
    }
    lut_build(&L, &NTC_REF, RS, 4, C2K(TB_LO), C2K(TB_HI));
    printf("Flight table: h = 16, codes %u..%u, base %u, %u nodes\n", L.code_lo, L.code_hi, L.base, L.n);
    return 0;
}
