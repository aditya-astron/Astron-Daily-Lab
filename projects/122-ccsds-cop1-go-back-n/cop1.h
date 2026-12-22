/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 *
 * Type-AD (sequence-controlled) core of the CCSDS COP-1 protocol:
 * FOP-1 on the ground, FARM-1 on board, CLCW as the only feedback.
 * Sequence numbers are 8-bit, all comparisons are modulo 256.
 */
#ifndef COP1_H
#define COP1_H

#include <stdint.h>

typedef struct {
    uint8_t nr;         /* N(R) = V(R) at snapshot time */
    uint8_t retransmit; /* set while a gap in N(S) is outstanding */
    uint8_t lockout;
} clcw_t;

enum { FARM_ACCEPT, FARM_DISCARD_POS, FARM_DISCARD_NEG, FARM_LOCKOUT, FARM_LOCKED };

typedef struct {
    uint8_t vr;
    int W;          /* FARM sliding window width, even, 2..254 */
    int lockout;
    int retransmit;
} farm_t;

void farm_init(farm_t *f, int W);
int  farm_rx_ad(farm_t *f, uint8_t ns);
void farm_unlock(farm_t *f);
void farm_set_vr(farm_t *f, uint8_t vr);
clcw_t farm_clcw(const farm_t *f);

enum { FOP_OK = 0, FOP_ALERT_LOCKOUT, FOP_ALERT_NR, FOP_ALERT_LIMIT };

typedef struct {
    uint8_t vs;          /* next new sequence number */
    uint8_t nnr;         /* oldest unacknowledged N(S) */
    uint8_t next;        /* next N(S) to put on the link */
    int K;               /* FOP sliding window width */
    long T1;             /* retransmission timer, slots */
    long holdoff;        /* min slots between go-backs on an unchanged N(R) */
    int naive;           /* 1: go back on every CLCW with the flag set */
    int tx_limit;
    int tx_count;
    long timer_start;
    int timer_running;
    long last_goback;
    int alert;
    uint32_t data[256];  /* payload id carried by each N(S) slot */
    uint32_t next_data;  /* payload id of the next new frame */
    long backlog;        /* new frames waiting; < 0 means unlimited */
    long gobacks_clcw, gobacks_timer;
} fop_t;

void fop_init(fop_t *f, int K, long T1, long holdoff, int naive, int tx_limit);
int  fop_outstanding(const fop_t *f);
void fop_on_clcw(fop_t *f, clcw_t c, long t);
void fop_check_timer(fop_t *f, long t);
/* Returns 1 and fills ns/data if a frame goes out in this slot. */
int  fop_transmit(fop_t *f, long t, uint8_t *ns, uint32_t *data, int *is_retx);

#endif
