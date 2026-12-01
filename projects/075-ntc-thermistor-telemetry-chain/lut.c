/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Interpolation between nodes T_k and T_{k+1} at fractional position f/h:
 *     T = T_k + round((T_{k+1} - T_k) * f / h)
 * h is a power of two, so the division is a shift. Rounding is done on the
 * magnitude so that it is symmetric and avoids right-shifting a negative
 * value (implementation-defined in C).
 */
#include "lut.h"
#include <math.h>

double code_to_t_exact(const ntc_model *m, double rs, double code)
{
    double u = (code + 0.5) / ADC_CODES;
    return ntc_t(m, rs * u / (1.0 - u));
}

int t_to_code(const ntc_model *m, double rs, double t)
{
    int c = (int)floor(div_ratio(m, rs, t) * ADC_CODES);
    return c < 0 ? 0 : (c > ADC_CODES - 1 ? ADC_CODES - 1 : c);
}

int lut_build(lut_table *L, const ntc_model *m, double rs, unsigned shift,
              double t_min, double t_max)
{
    /* Ratio falls with temperature: hot limit = low codes. Include a code
     * only if its bin centre is inside [t_min, t_max]. */
    int lo = t_to_code(m, rs, t_max), hi = t_to_code(m, rs, t_min);
    while (code_to_t_exact(m, rs, lo) > t_max) lo++;
    while (code_to_t_exact(m, rs, hi) < t_min) hi--;
    unsigned h = 1u << shift;
    unsigned segs = ((unsigned)(hi - lo) + h - 1u) >> shift;
    if (segs + 1u > LUT_MAX_NODES || (unsigned)hi < segs * h) return -1;
    L->shift = shift;
    L->code_lo = (uint16_t)lo;
    L->code_hi = (uint16_t)hi;
    L->base = (uint16_t)((unsigned)hi - segs * h);
    L->n = (uint16_t)(segs + 1u);
    for (unsigned k = 0; k <= segs; k++) {
        double tc = (code_to_t_exact(m, rs, (double)(L->base + k * h)) - T0_K) * 100.0;
        if (fabs(tc) > 32767.0) return -1;
        L->node[k] = (int16_t)lround(tc);
    }
    return 0;
}

lut_status lut_convert(const lut_table *L, uint16_t code, int16_t *centi_c)
{
    lut_status st = LUT_OK;
    if (code < L->code_lo) { code = L->code_lo; st = LUT_HOT; }
    if (code > L->code_hi) { code = L->code_hi; st = LUT_COLD; }
    unsigned off = (unsigned)code - L->base;
    unsigned k = off >> L->shift;
    int32_t f = (int32_t)(off & ((1u << L->shift) - 1u));
    if (k == L->n - 1u) { *centi_c = L->node[k]; return st; }
    int32_t t0 = L->node[k], d = (int32_t)L->node[k + 1] - t0;
    int32_t num = d * f, half = (int32_t)1 << (L->shift - 1);
    int32_t mag = num < 0 ? -num : num;
    int32_t q = (mag + half) >> L->shift;
    *centi_c = (int16_t)(t0 + (num < 0 ? -q : q));
    return st;
}
