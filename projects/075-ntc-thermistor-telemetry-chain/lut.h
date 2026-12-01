/*
 * Astron Built this AP
 * Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-01 IST
 *
 * Flight-side conversion: 12-bit ratiometric ADC code -> centi-degC with an
 * int16 node table on a uniform code grid of 2^shift codes and integer-only
 * linear interpolation. The grid is anchored on the
 * cold-limit code so the last node is a real code even when that limit sits
 * within one node spacing of full scale. The table is built on the ground from the fitted
 * curve (lut_build) and linked into the image as const data.
 */
#ifndef LUT_H
#define LUT_H

#include <stdint.h>
#include "ntc.h"

#define ADC_BITS 12
#define ADC_CODES (1 << ADC_BITS)
#define LUT_MAX_NODES 512

typedef enum { LUT_OK = 0, LUT_HOT = 1, LUT_COLD = 2 } lut_status;

typedef struct {
    unsigned shift;          /* node spacing h = 2^shift codes            */
    uint16_t code_lo;        /* first in-range code (hot limit)           */
    uint16_t code_hi;        /* last in-range code (cold limit)           */
    uint16_t base;           /* code of node 0; node k sits at base + k*h */
    uint16_t n;              /* number of stored nodes                    */
    int16_t node[LUT_MAX_NODES];
} lut_table;

/* Ideal reconstruction: centre of the code bin, ratio = (code + 0.5) / 2^12. */
double code_to_t_exact(const ntc_model *m, double rs, double code);
/* Code an ideal ADC returns at temperature t. */
int t_to_code(const ntc_model *m, double rs, double t);

/* Ground tool: nodes cover every code whose ideal temperature lies in
 * [t_min, t_max]; returns 0 on success, -1 if it does not fit. */
int lut_build(lut_table *L, const ntc_model *m, double rs, unsigned shift,
              double t_min, double t_max);

/* Flight code: integer only, no division. */
lut_status lut_convert(const lut_table *L, uint16_t code, int16_t *centi_c);

#endif
