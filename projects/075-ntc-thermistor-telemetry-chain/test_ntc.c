/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Checks against the datasheet B value, closed forms, finite differences and
 * an exhaustive sweep of every ADC code through the flight conversion.
 */
#include <math.h>
#include <stdio.h>
#include "lut.h"
#include "ntc.h"

static int fails = 0, checks = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define C2K(c) ((c) + T0_K)

static double rel(double a, double b) { return fabs(a - b) / fabs(b); }

static void test_reference_law(void)
{
    double b = ntc_beta_between(&NTC_REF, C2K(25), C2K(85));
    CHECK(fabs(b - 3977.0) < 1.0, "B25/85 = %.3f, datasheet 3977", b);
    CHECK(fabs(ntc_r(&NTC_REF, C2K(25)) - 10000.0) < 0.05, "R25 = %.4f", ntc_r(&NTC_REF, C2K(25)));
    for (double c = -55; c <= 150; c += 5) {
        double r = ntc_r(&NTC_REF, C2K(c));
        CHECK(fabs(ntc_t(&NTC_REF, r) - C2K(c)) < 1e-9, "round trip at %.0f C", c);
        double h = 1e-3, fd = (log(ntc_r(&NTC_REF, C2K(c) + h)) - log(ntc_r(&NTC_REF, C2K(c) - h))) / (2 * h);
        CHECK(rel(ntc_alpha(&NTC_REF, C2K(c)), fd) < 1e-7, "alpha at %.0f C", c);
    }
}

static void test_fits(void)
{
    double t[3] = {C2K(-40), C2K(25), C2K(125)}, r[3];
    for (int i = 0; i < 3; i++) r[i] = ntc_r(&NTC_REF, t[i]);
    ntc_model f = sh_fit3(10000.0, t, r);
    for (int i = 0; i < 3; i++)
        CHECK(fabs(ntc_t(&f, r[i]) - t[i]) < 1e-9, "3-point fit misses node %d", i);

    /* Data generated from a pure 3-term law must be recovered exactly. */
    ntc_model truth = {10000.0, 3.354016e-3, 2.569850e-4, 2.620131e-6, 0.0};
    double tl[50], rl[50];
    for (int i = 0; i < 50; i++) { tl[i] = C2K(-50 + 3.5 * i); rl[i] = ntc_r(&truth, tl[i]); }
    ntc_model g = sh_fit_ls(10000.0, tl, rl, 50);
    CHECK(rel(g.a, truth.a) < 1e-9 && rel(g.b, truth.b) < 1e-8 && rel(g.c, truth.c) < 1e-6,
          "LS fit coefficients %.9e %.9e %.9e", g.a, g.b, g.c);
    double t3[3] = {tl[0], tl[20], tl[49]}, r3[3] = {rl[0], rl[20], rl[49]};
    ntc_model h = sh_fit3(10000.0, t3, r3);
    CHECK(rel(h.c, truth.c) < 1e-6, "3-point fit c = %.9e", h.c);
}

static void test_divider(void)
{
    double rs = 12400.0;
    for (double c = -40; c <= 125; c += 15) {
        double hh = 1e-3;
        double fd = (div_ratio(&NTC_REF, rs, C2K(c) + hh) - div_ratio(&NTC_REF, rs, C2K(c) - hh)) / (2 * hh);
        CHECK(rel(div_dratio_dt(&NTC_REF, rs, C2K(c)), fd) < 1e-6, "slope at %.0f C", c);
    }

    double tm = C2K(22.5), r0 = rs_max_slope(&NTC_REF, tm);
    double s0 = fabs(div_dratio_dt(&NTC_REF, r0, tm));
    CHECK(s0 > fabs(div_dratio_dt(&NTC_REF, r0 * 1.01, tm)) && s0 > fabs(div_dratio_dt(&NTC_REF, r0 * 0.99, tm)),
          "Rs = R(Tm) is not a slope maximum");

    /* Inflection: second derivative of ratio(T) vanishes at Tm. */
    double ri = rs_inflection(&NTC_REF, tm), hh = 0.05;
    double d2 = (div_ratio(&NTC_REF, ri, tm + hh) - 2 * div_ratio(&NTC_REF, ri, tm) + div_ratio(&NTC_REF, ri, tm - hh)) / (hh * hh);
    double d2off = (div_ratio(&NTC_REF, ri * 1.1, tm + hh) - 2 * div_ratio(&NTC_REF, ri * 1.1, tm) + div_ratio(&NTC_REF, ri * 1.1, tm - hh)) / (hh * hh);
    CHECK(fabs(d2) < 1e-4 * fabs(d2off), "ratio'' at inflection %.3e vs %.3e off-design", d2, d2off);
    ntc_model bm = beta_model(10000.0, 3977.0);
    CHECK(rel(rs_inflection(&bm, tm), rs_inflection_beta(ntc_r(&bm, tm), 3977.0, tm)) < 1e-12,
          "general inflection formula disagrees with the Beta closed form");

    double r1 = ntc_r(&NTC_REF, C2K(-40)), r2 = ntc_r(&NTC_REF, tm), r3 = ntc_r(&NTC_REF, C2K(85));
    double rl = rs_linearising(r1, r2, r3);
    double u1 = r1 / (rl + r1), u2 = r2 / (rl + r2), u3 = r3 / (rl + r3);
    CHECK(fabs((u1 - u2) - (u2 - u3)) < 1e-12, "linearising Rs leaves unequal steps");

    double rm = rs_minimax(&NTC_REF, C2K(-40), C2K(85));
    CHECK(rel(fabs(div_dratio_dt(&NTC_REF, rm, C2K(-40))), fabs(div_dratio_dt(&NTC_REF, rm, C2K(85)))) < 1e-10,
          "minimax ends not balanced");
    /* Worst sensitivity over the range is at an end and is beaten by no nearby Rs. */
    double worst[3], scale[3] = {0.97, 1.0, 1.03};
    for (int k = 0; k < 3; k++) {
        worst[k] = INFINITY;
        for (double c = -40; c <= 85; c += 0.5) {
            double s = fabs(div_dratio_dt(&NTC_REF, rm * scale[k], C2K(c)));
            if (s < worst[k]) worst[k] = s;
        }
    }
    CHECK(worst[1] > worst[0] && worst[1] > worst[2], "minimax Rs is not optimal");

    /* First-order tolerance model: 1 % on R25 -> ln(1.01)/|alpha| degC. */
    ntc_model hot = NTC_REF;
    hot.rref *= 1.01;
    double t25 = C2K(25), u = div_ratio(&hot, rs, t25);
    double tread = ntc_t(&NTC_REF, rs * u / (1 - u));
    CHECK(rel(fabs(tread - t25), log(1.01) / fabs(ntc_alpha(&NTC_REF, t25))) < 0.01,
          "R25 tolerance error %.4f K", tread - t25);
}

static void test_e96(void)
{
    CHECK(e96_nearest(9681.0) == 9760.0, "E96(9681) = %g", e96_nearest(9681.0));
    CHECK(e96_nearest(12452.0) == 12400.0, "E96(12452) = %g", e96_nearest(12452.0));
    CHECK(e96_nearest(10000.0) == 10000.0, "E96(10000)");
    CHECK(fabs(e96_nearest(4990.0) - 4990.0) < 1e-6 && fabs(e96_nearest(147.0) - 147.0) < 1e-9, "E96 4.99 / 1.47");
}

static void test_lut(void)
{
    const double rs = 12400.0;
    lut_table L;
    for (unsigned s = 3; s <= 7; s++) {
        CHECK(lut_build(&L, &NTC_REF, rs, s, C2K(-40), C2K(125)) == 0, "build h = %u", 1u << s);
        unsigned h = 1u << s;
        CHECK(L.base + (L.n - 1u) * h == L.code_hi, "grid not anchored on cold limit");
        int16_t prev = 32767;
        int worst_margin_bad = 0;
        for (int c = L.code_lo; c <= L.code_hi; c++) {
            int16_t v;
            CHECK(lut_convert(&L, (uint16_t)c, &v) == LUT_OK, "in-range code %d flagged", c);
            CHECK(v <= prev, "table output not monotone at code %d", c);
            prev = v;
            /* Linear interpolation bound h^2/8 max|T''| on the segment, plus
             * node and output rounding (0.005 C each). */
            unsigned k = ((unsigned)c - L.base) >> s;
            double d2 = 0.0;
            for (unsigned j = L.base + k * h; j <= L.base + (k + 1) * h && j <= L.code_hi; j++) {
                double cc = j, e = fabs(code_to_t_exact(&NTC_REF, rs, cc + 1) - 2 * code_to_t_exact(&NTC_REF, rs, cc)
                                        + code_to_t_exact(&NTC_REF, rs, cc - 1));
                if (e > d2) d2 = e;
            }
            double bound = (double)h * h / 8.0 * d2 * 1.02 + 0.0101;
            double err = fabs(v / 100.0 - (code_to_t_exact(&NTC_REF, rs, c) - T0_K));
            if (err > bound) worst_margin_bad++;
        }
        CHECK(worst_margin_bad == 0, "h = %u: %d codes exceed the interpolation bound", h, worst_margin_bad);
        for (unsigned k = 0; k < L.n; k++) {
            int16_t v;
            if (L.base + k * h < L.code_lo) continue; /* node 0 may sit past the hot limit */
            lut_convert(&L, (uint16_t)(L.base + k * h), &v);
            CHECK(v == L.node[k], "node %u not reproduced", k);
        }
    }

    lut_build(&L, &NTC_REF, rs, 4, C2K(-40), C2K(125));
    int16_t v;
    CHECK(lut_convert(&L, 0, &v) == LUT_HOT, "shorted sensor not flagged");
    CHECK(fabs(v / 100.0 - 125.0) < 0.2, "hot clamp value %d", v);
    CHECK(lut_convert(&L, ADC_CODES - 1, &v) == LUT_COLD, "open sensor not flagged");
    CHECK(fabs(v / 100.0 + 40.0) < 0.2, "cold clamp value %d", v);
    CHECK(code_to_t_exact(&NTC_REF, rs, L.code_lo) <= C2K(125) && code_to_t_exact(&NTC_REF, rs, L.code_lo - 1) > C2K(125),
          "hot limit code off by one");
    CHECK(code_to_t_exact(&NTC_REF, rs, L.code_hi) >= C2K(-40) && code_to_t_exact(&NTC_REF, rs, L.code_hi + 1) < C2K(-40),
          "cold limit code off by one");
}

int main(void)
{
    test_reference_law();
    test_fits();
    test_divider();
    test_e96();
    test_lut();
    printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
