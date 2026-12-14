/*
 * Astron Built this AP
 * Project 103 | Embedded firmware | CAN bit timing and oscillator tolerance
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-14 IST
 *
 * Classic CAN bit timing: configuration rules, oscillator tolerance and a
 * time-quantum level simulator of the ISO 11898-1 synchronisation logic.
 */
#ifndef CAN_BT_H
#define CAN_BT_H

#include <stdint.h>

#define REC 1
#define DOM 0

typedef struct {
    int brp;           /* clock prescaler: tq = brp / f_clk                  */
    int nbt;           /* time quanta per bit = 1 + prop + ps1 + ps2          */
    int prop, ps1, ps2;
    int sjw;           /* synchronisation jump width                          */
    double tq_ns;
} can_cfg;

typedef struct {
    double f_clk_hz;
    double bitrate;
    double loop_ns;    /* one-way node-to-node delay t_tx + t_bus + t_rx      */
} can_bus;

/* Tolerance conditions (Hartwich and Bassemir, 6th iCC 1999). df is the
 * fractional tolerance of each node's oscillator, so two nodes can differ by
 * 2 df.
 *   cond 1: 2 df (13 nbt - ps2) <= min(ps1, ps2)   edge-free 13 bits
 *   cond 2: 2 df (10 nbt)       <= sjw             stuffed 10-bit edge gap */
double can_df_cond1(const can_cfg *c);
double can_df_cond2(const can_cfg *c);
double can_df_max(const can_cfg *c);   /* min of both, capped at 1.58 %     */

/* The same two conditions without linearising the clock ratio. With one
 * clock at (1 - df) and the other at (1 + df) the slip over X quanta is
 * X (1+df)/(1-df) - X or X - X (1-df)/(1+df), depending on whose quanta X
 * counts, so each bound m/(2X) becomes m/(2X + m) or m/(2X - m). These use
 * the smaller one. */
double can_df_cond1_exact(const can_cfg *c);
double can_df_cond2_exact(const can_cfg *c);
double can_df_max_exact(const can_cfg *c);

/* Minimum Prop_Seg in tq: twice the one-way delay, rounded up. */
int can_prop_min(const can_bus *b, double tq_ns);

/* Bosch recipe for one (brp, nbt): smallest prop, the rest split equally
 * between the phase segments (odd remainder goes to prop), sjw = min(4, ps1).
 * Returns 0 if infeasible. */
int can_cfg_recipe(const can_bus *b, int brp, int nbt, can_cfg *out);

/* Exhaustive search over every legal (brp, nbt, prop, ps1, ps2) for the
 * largest df_max; ties go to the larger nbt. Returns the number of legal
 * configurations found. */
int can_cfg_search(const can_bus *b, can_cfg *best, int use_recipe_only);

/* ---- frame construction ------------------------------------------------ */
uint16_t can_crc15(const uint8_t *bits, int n);
/* Base-format data frame SOF..CRC delimiter..EOF, bit stuffed. Returns the
 * number of bus bits written; *arb_end receives the index of the RTR bit
 * (end of arbitration) in the stuffed stream. */
int can_build_frame(uint16_t id, const uint8_t *data, int dlc,
                    uint8_t *out, int max, int *arb_end);
int can_stuff(const uint8_t *in, int n, uint8_t *out, int max);

/* ---- tq-level network simulator ---------------------------------------- */
#define SIM_MAXN 4
#define SIM_MAXB 4096
#define SIM_MAXH 8192

typedef struct {
    double tq;          /* this node's quantum, ns                           */
    double phi;         /* time of first clock tick, ns                      */
    int tx_at_start;    /* starts transmitting SOF at its first tick          */
    int tx_on_sync;     /* has a frame pending: joins on hard sync            */
    const uint8_t *bits;
    int nbits, arb_end;
} sim_node_cfg;

typedef struct {
    uint8_t dec[SIM_MAXB];
    int ndec;
    int lost_at;        /* bit where arbitration was lost, -1 if never       */
    int bit_error_at;   /* first bit error as transmitter, -1 if none         */
} sim_result;

/* d[i][j]: delay from node j's transmitter to node i's receiver, ns. */
void can_sim(const can_cfg *c, int n, const sim_node_cfg *nodes,
             double d[SIM_MAXN][SIM_MAXN], double t_end, sim_result *res);

/* Two-node link: node 0 transmits bits with quantum tq (1 + e_tx), node 1
 * receives with tq (1 + e_rx) and first tick at frac * its quantum; one-way
 * delay d_ns. Returns 1 if the receiver decoded every bit. */
int can_link_ok(const can_cfg *c, const uint8_t *bits, int nbits,
                double e_tx, double e_rx, double frac, double d_ns);

/* 1 if node rx decoded bits[0..nbits) exactly. */
int sim_decoded_ok(const sim_result *r, const uint8_t *bits, int nbits);

#endif
