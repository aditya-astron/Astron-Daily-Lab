/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 */
#include "cop1.h"
#include <string.h>

#define MOD8(x) ((uint8_t)((x) & 0xFF))

void farm_init(farm_t *f, int W)
{
    memset(f, 0, sizeof *f);
    f->W = W;
}

/*
 * FARM-1 window test on a correctly decoded AD frame, d = N(S) - V(R) mod 256:
 *   d == 0                 accept, V(R)++, clear retransmit
 *   0 < d <= PW - 1        positive window: frame(s) lost ahead, discard, flag
 *   -NW <= d < 0           negative window: duplicate, discard silently
 *   otherwise              lockout until an Unlock directive
 * with PW = NW = W/2.
 */
int farm_rx_ad(farm_t *f, uint8_t ns)
{
    if (f->lockout) return FARM_LOCKED;
    int pw = f->W / 2, nw = f->W / 2;
    int d = MOD8(ns - f->vr);
    if (d == 0) {
        f->vr = MOD8(f->vr + 1);
        f->retransmit = 0;
        return FARM_ACCEPT;
    }
    if (d <= pw - 1) {
        f->retransmit = 1;
        return FARM_DISCARD_POS;
    }
    if (d >= 256 - nw) return FARM_DISCARD_NEG;
    f->lockout = 1;
    return FARM_LOCKOUT;
}

void farm_unlock(farm_t *f)
{
    f->lockout = 0;
    f->retransmit = 0;
}

void farm_set_vr(farm_t *f, uint8_t vr)
{
    if (f->lockout) return;
    f->vr = vr;
    f->retransmit = 0;
}

clcw_t farm_clcw(const farm_t *f)
{
    clcw_t c = { f->vr, (uint8_t)f->retransmit, (uint8_t)f->lockout };
    return c;
}

void fop_init(fop_t *f, int K, long T1, long holdoff, int naive, int tx_limit)
{
    memset(f, 0, sizeof *f);
    f->K = K;
    f->T1 = T1;
    f->holdoff = holdoff;
    f->naive = naive;
    f->tx_limit = tx_limit;
    f->tx_count = 1;
    f->last_goback = -(1L << 40);
    f->backlog = -1;
}

int fop_outstanding(const fop_t *f) { return MOD8(f->vs - f->nnr); }

static void go_back(fop_t *f, long t)
{
    f->next = f->nnr;
    f->last_goback = t;
    f->timer_start = t;
    f->timer_running = 1;
    if (++f->tx_count > f->tx_limit) f->alert = FOP_ALERT_LIMIT;
}

void fop_on_clcw(fop_t *f, clcw_t c, long t)
{
    if (f->alert) return;
    if (c.lockout) { f->alert = FOP_ALERT_LOCKOUT; return; }

    int out = fop_outstanding(f);
    int acked = MOD8(c.nr - f->nnr);
    if (acked > out) { f->alert = FOP_ALERT_NR; return; }

    if (acked > 0) {
        f->nnr = c.nr;
        f->tx_count = 1;
        /* next may now point at an acknowledged frame; never resend those */
        if (MOD8(f->next - f->nnr) > fop_outstanding(f)) f->next = f->nnr;
        if (fop_outstanding(f) == 0) f->timer_running = 0;
        else { f->timer_start = t; f->timer_running = 1; }
    }

    if (c.retransmit && fop_outstanding(f) > 0) {
        /*
         * A CLCW only reflects frames that reached the FARM before its
         * snapshot. Until one round trip has passed since the last go-back,
         * a report with an unchanged N(R) cannot yet show the outcome of
         * the resent frame, so acting on it would restart the window again.
         */
        if (acked > 0 || f->naive || t - f->last_goback >= f->holdoff) {
            f->gobacks_clcw++;
            go_back(f, t);
        }
    }
}

void fop_check_timer(fop_t *f, long t)
{
    if (f->alert || !f->timer_running || fop_outstanding(f) == 0) return;
    if (t - f->timer_start >= f->T1) {
        f->gobacks_timer++;
        go_back(f, t);
    }
}

int fop_transmit(fop_t *f, long t, uint8_t *ns, uint32_t *data, int *is_retx)
{
    if (f->alert) return 0;
    if (f->next != f->vs) {                  /* resending after a go-back */
        *ns = f->next;
        *data = f->data[f->next];
        *is_retx = 1;
        f->next = MOD8(f->next + 1);
    } else if (f->backlog != 0 && fop_outstanding(f) < f->K) {  /* new frame */
        if (f->backlog > 0) f->backlog--;
        *ns = f->vs;
        f->data[f->vs] = f->next_data++;
        *data = f->data[f->vs];
        *is_retx = 0;
        f->vs = MOD8(f->vs + 1);
        f->next = f->vs;
    } else {
        return 0;
    }
    f->timer_start = t;
    f->timer_running = 1;
    return 1;
}
