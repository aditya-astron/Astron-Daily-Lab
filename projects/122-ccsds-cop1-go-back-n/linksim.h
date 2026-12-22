/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 */
#ifndef LINKSIM_H
#define LINKSIM_H

#include <stdint.h>

/*
 * Slotted link: one slot is one TC frame time on the uplink.
 *   slot t, FARM side: frame sent in slot t-d arrives (lost with prob p),
 *                      then a CLCW snapshot is taken if t % Tc == 0.
 *   slot t, FOP side:  CLCW snapped in slot t-d arrives (lost with prob q),
 *                      timer is checked, one frame may be sent.
 */
typedef struct {
    double p;       /* TC frame error rate */
    double q;       /* CLCW (TM frame) loss rate */
    int d;          /* one-way delay in slots, >= 1 */
    int Tc;         /* CLCW reporting period in slots */
    int K, W;       /* FOP and FARM window widths */
    long T1;        /* FOP timer, slots */
    long holdoff;   /* go-back holdoff, slots (2d is one round trip) */
    int naive;
    int tx_limit;
    long nslots, warmup;
    uint64_t seed;
} sim_cfg_t;

typedef struct {
    long delivered;        /* frames accepted in order after warm-up */
    long sent, retx;
    long gobacks_clcw, gobacks_timer;
    long neg_discards, pos_discards;
    double throughput;     /* delivered / slots */
    double stderr_tp;      /* batch-means standard error */
    int alert;             /* FOP alert at end of run */
    int order_errors;      /* payload ids out of order or duplicated */
    int lockout;
} sim_res_t;

void sim_run(const sim_cfg_t *c, sim_res_t *r);
sim_cfg_t sim_default(void);

/*
 * Finite command bursts of B frames from an idle link. Completion is the slot
 * at which the FOP holds a CLCW acknowledging the last frame, counted from
 * the first transmission. Every trial starts at a random CLCW phase.
 */
typedef struct {
    double mean_slots, p95_slots;
    double mean_frames;    /* uplink frames spent per burst */
    double mean_timer_gobacks;
    long failures;         /* trials ending in a FOP alert or lockout */
} burst_res_t;

void sim_burst(const sim_cfg_t *c, int B, int ntrials, burst_res_t *r);

/* Exact throughput of the large-window, long-timer protocol (Markov chain). */
double cop1_exact_throughput(double p, double q, int d, int Tc);
/* Same, but assuming every lost frame lands at a uniformly random CLCW phase. */
double cop1_uniform_phase_throughput(double p, double q, int d, int Tc);

#endif
