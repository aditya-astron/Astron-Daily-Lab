/*
 * Astron Built this AP
 * Project 103 | Embedded firmware | CAN bit timing and oscillator tolerance
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-14 IST
 *
 * Bit layout in time quanta:  | sync 1 | prop | ps1 | ps2 |
 * The sample point sits at the end of ps1, sp = 1 + prop + ps1 tq into the
 * bit. A recessive-to-dominant edge observed in quantum q of the current bit
 * gives phase error e = q (before the sample point, lengthen ps1) or
 * e = q - nbt (after it, shorten ps2); the correction is clipped to sjw.
 */
#include "can_bt.h"

#include <math.h>
#include <string.h>

#define DF_SPEC_MAX 0.0158   /* ISO 11898-1 ceiling for classic CAN */

double can_df_cond1(const can_cfg *c)
{
    int m = c->ps1 < c->ps2 ? c->ps1 : c->ps2;
    return m / (2.0 * (13.0 * c->nbt - c->ps2));
}

double can_df_cond2(const can_cfg *c)
{
    return c->sjw / (20.0 * c->nbt);
}

double can_df_max(const can_cfg *c)
{
    double a = can_df_cond1(c), b = can_df_cond2(c);
    double m = a < b ? a : b;
    return m < DF_SPEC_MAX ? m : DF_SPEC_MAX;
}

double can_df_cond1_exact(const can_cfg *c)
{
    int m = c->ps1 < c->ps2 ? c->ps1 : c->ps2;
    return m / (2.0 * (13.0 * c->nbt - c->ps2) + m);
}

double can_df_cond2_exact(const can_cfg *c)
{
    return c->sjw / (20.0 * c->nbt + c->sjw);
}

double can_df_max_exact(const can_cfg *c)
{
    double a = can_df_cond1_exact(c), b = can_df_cond2_exact(c);
    double m = a < b ? a : b;
    return m < DF_SPEC_MAX ? m : DF_SPEC_MAX;
}

int can_prop_min(const can_bus *b, double tq_ns)
{
    /* small epsilon so an exact multiple does not round up */
    return (int)ceil(2.0 * b->loop_ns / tq_ns - 1e-9);
}

static int legal(const can_cfg *c)
{
    /* controller register limits: TSEG1 = prop + ps1 <= 16, TSEG2 = ps2 in
     * 2..8 (ps2 >= the 2 tq information processing time), sjw <= 4 */
    return c->prop >= 1 && c->ps1 >= 1 && c->prop + c->ps1 <= 16 &&
           c->ps2 >= 2 && c->ps2 <= 8 && c->sjw >= 1 && c->sjw <= 4 &&
           c->sjw <= c->ps1 && c->sjw <= c->ps2 &&
           c->nbt == 1 + c->prop + c->ps1 + c->ps2 &&
           c->nbt >= 8 && c->nbt <= 25;
}

int can_cfg_recipe(const can_bus *b, int brp, int nbt, can_cfg *out)
{
    can_cfg c = {0};
    c.brp = brp;
    c.nbt = nbt;
    c.tq_ns = 1e9 * brp / b->f_clk_hz;
    c.prop = can_prop_min(b, c.tq_ns);
    if (c.prop < 1) c.prop = 1;
    int rem = nbt - 1 - c.prop;
    if (rem < 3) return 0;
    if (rem == 3) {
        c.ps1 = 1;
        c.ps2 = 2;
    } else {
        if (rem % 2) { c.prop++; rem--; }
        c.ps1 = c.ps2 = rem / 2;
    }
    c.sjw = c.ps1 < 4 ? c.ps1 : 4;
    if (!legal(&c)) return 0;
    *out = c;
    return 1;
}

static int better(const can_cfg *a, const can_cfg *b)
{
    double da = can_df_max(a), db = can_df_max(b);
    if (da > db + 1e-15) return 1;
    if (da < db - 1e-15) return 0;
    return a->nbt > b->nbt;
}

int can_cfg_search(const can_bus *b, can_cfg *best, int use_recipe_only)
{
    int count = 0;
    can_cfg top = {0};
    double bit_clocks = b->f_clk_hz / b->bitrate;
    for (int brp = 1; brp <= 64; brp++) {
        for (int nbt = 8; nbt <= 25; nbt++) {
            if (fabs(brp * nbt - bit_clocks) > 1e-9) continue;
            double tq = 1e9 * brp / b->f_clk_hz;
            if (use_recipe_only) {
                can_cfg c;
                if (!can_cfg_recipe(b, brp, nbt, &c)) continue;
                count++;
                if (count == 1 || better(&c, &top)) top = c;
                continue;
            }
            int pmin = can_prop_min(b, tq);
            if (pmin < 1) pmin = 1;
            for (int prop = pmin; prop <= 15; prop++)
                for (int ps1 = 1; ps1 <= 16 - prop; ps1++) {
                    int ps2 = nbt - 1 - prop - ps1;
                    int sj = ps1 < ps2 ? ps1 : ps2;
                    if (sj > 4) sj = 4;
                    can_cfg c = {brp, nbt, prop, ps1, ps2, sj, tq};
                    if (sj < 1 || !legal(&c)) continue;
                    count++;
                    if (count == 1 || better(&c, &top)) top = c;
                }
        }
    }
    if (count) *best = top;
    return count;
}

/* ---- frames ------------------------------------------------------------ */

uint16_t can_crc15(const uint8_t *bits, int n)
{
    uint16_t crc = 0;
    for (int i = 0; i < n; i++) {
        int nxt = bits[i] ^ ((crc >> 14) & 1);
        crc = (uint16_t)((crc << 1) & 0x7FFF);
        if (nxt) crc ^= 0x4599;
    }
    return crc;
}

/* Stuffing: after five equal bits insert their complement. map[i] gets the
 * output index of input bit i when non-null. */
static int stuff_map(const uint8_t *in, int n, uint8_t *out, int max, int *map)
{
    int k = 0, run = 0;
    uint8_t last = 2;
    for (int i = 0; i < n; i++) {
        if (k >= max) return -1;
        if (map) map[i] = k;
        out[k++] = in[i];
        run = (in[i] == last) ? run + 1 : 1;
        last = in[i];
        if (run == 5) {
            if (k >= max) return -1;
            out[k++] = (uint8_t)!last;
            last = (uint8_t)!last;
            run = 1;
        }
    }
    return k;
}

int can_stuff(const uint8_t *in, int n, uint8_t *out, int max)
{
    return stuff_map(in, n, out, max, NULL);
}

int can_build_frame(uint16_t id, const uint8_t *data, int dlc,
                    uint8_t *out, int max, int *arb_end)
{
    uint8_t raw[128];
    int map[128];
    int n = 0;
    raw[n++] = DOM;                                       /* SOF */
    for (int i = 10; i >= 0; i--) raw[n++] = (id >> i) & 1;
    raw[n++] = DOM;                                       /* RTR: data frame */
    raw[n++] = DOM;                                       /* IDE */
    raw[n++] = DOM;                                       /* r0  */
    for (int i = 3; i >= 0; i--) raw[n++] = (uint8_t)((dlc >> i) & 1);
    for (int b = 0; b < dlc; b++)
        for (int i = 7; i >= 0; i--) raw[n++] = (data[b] >> i) & 1;
    uint16_t crc = can_crc15(raw, n);
    for (int i = 14; i >= 0; i--) raw[n++] = (crc >> i) & 1;
    int k = stuff_map(raw, n, out, max, map);
    if (k < 0 || k + 10 > max) return -1;
    if (arb_end) *arb_end = map[12];
    /* CRC delimiter, ACK slot (nobody acknowledges here), ACK delimiter, EOF */
    for (int i = 0; i < 10; i++) out[k++] = REC;
    return k;
}

/* ---- simulator --------------------------------------------------------- */

typedef struct {
    sim_node_cfg cfg;
    long k;
    int active, tx, out;
    int pos, len, sp, bitidx;
    int resynced, prev_read, prev_sample;
    double ht[SIM_MAXH];
    uint8_t hv[SIM_MAXH];
    int nh;
} node_t;

static void set_out(node_t *n, int v, double t)
{
    if (v == n->out) return;
    n->out = v;
    if (n->nh < SIM_MAXH) {
        n->ht[n->nh] = t;
        n->hv[n->nh] = (uint8_t)v;
        n->nh++;
    }
}

static int out_at(const node_t *n, double t)
{
    for (int i = n->nh - 1; i >= 0; i--)
        if (n->ht[i] <= t) return n->hv[i];
    return REC;
}

static int tx_bit(const node_t *n, int idx)
{
    return idx < n->cfg.nbits ? n->cfg.bits[idx] : REC;
}

static void start_bit(node_t *n, const can_cfg *c, double t)
{
    n->len = c->nbt;
    n->sp = 1 + c->prop + c->ps1;
    if (n->tx) set_out(n, tx_bit(n, n->bitidx), t);
}

static void sample(node_t *n, sim_result *r, int v, double t)
{
    if (r->ndec < SIM_MAXB) r->dec[r->ndec++] = (uint8_t)v;
    n->prev_sample = v;
    n->resynced = 0;
    if (!n->tx) return;
    int sent = tx_bit(n, n->bitidx);
    if (sent == REC && v == DOM && n->bitidx <= n->cfg.arb_end) {
        r->lost_at = n->bitidx;
        n->tx = 0;
        set_out(n, REC, t);
    } else if (sent != v && r->bit_error_at < 0) {
        r->bit_error_at = n->bitidx;
    }
}

static void tick(node_t *n, const can_cfg *c, int v, double t, sim_result *r)
{
    if (!n->active) {
        if (n->prev_read == REC && v == DOM) {
            /* hard sync: the edge fell in the previous quantum, which becomes
             * sync_seg of SOF; this tick starts quantum 1 */
            n->active = 1;
            n->bitidx = 0;
            n->len = c->nbt;
            n->sp = 1 + c->prop + c->ps1;
            n->pos = 1;
            n->resynced = 1;
            n->prev_sample = REC;
            if (n->cfg.tx_on_sync) {
                n->tx = 1;
                set_out(n, DOM, t);
            }
        }
        n->prev_read = v;
        if (n->active) n->pos++;
        return;
    }

    if (n->pos == 0) start_bit(n, c, t);

    int edge = n->prev_read == REC && v == DOM;
    int resync = edge && !n->resynced && n->prev_sample == REC &&
                 !(n->tx && n->out == DOM);
    int q = n->pos - 1;               /* quantum that contained the edge */
    int late = 0;

    if (resync) {
        if (q == 0) {
            n->resynced = 1;
        } else if (q > 0 && q < n->sp) {
            int adj = q < c->sjw ? q : c->sjw;
            n->len += adj;
            n->sp += adj;
            n->resynced = 1;
        } else {
            late = 1;
        }
    }

    if (n->pos == n->sp) sample(n, r, v, t);

    if (late) {
        int e = q < 0 ? -1 : q - n->len;
        if (-e <= c->sjw) {
            /* acts as a hard sync: quantum q was sync_seg of the next bit */
            if (q >= 0) {
                n->bitidx++;
                start_bit(n, c, t);
            }
            n->pos = 1;
            n->resynced = 1;
            n->prev_read = v;
            n->pos++;
            return;
        }
        n->len -= c->sjw;
        n->resynced = 1;
    }

    n->prev_read = v;
    n->pos++;
    if (n->pos >= n->len) {
        n->pos = 0;
        n->bitidx++;
    }
}

void can_sim(const can_cfg *c, int nn, const sim_node_cfg *cfgs,
             double d[SIM_MAXN][SIM_MAXN], double t_end, sim_result *res)
{
    static node_t nodes[SIM_MAXN];
    for (int i = 0; i < nn; i++) {
        node_t *n = &nodes[i];
        memset(n, 0, sizeof *n);
        n->cfg = cfgs[i];
        n->out = REC;
        n->prev_read = REC;
        n->prev_sample = REC;
        memset(&res[i], 0, sizeof res[i]);
        res[i].lost_at = -1;
        res[i].bit_error_at = -1;
        if (n->cfg.tx_at_start) {
            n->active = 1;
            n->tx = 1;
            n->pos = 0;
            n->len = c->nbt;
            n->sp = 1 + c->prop + c->ps1;
            n->resynced = 1;
        }
    }
    for (;;) {
        int who = -1;
        double tmin = 0;
        for (int i = 0; i < nn; i++) {
            double t = nodes[i].cfg.phi + (double)nodes[i].k * nodes[i].cfg.tq;
            if (who < 0 || t < tmin) { who = i; tmin = t; }
        }
        if (tmin > t_end) break;
        int v = REC;
        for (int j = 0; j < nn; j++)
            if (out_at(&nodes[j], tmin - d[who][j]) == DOM) v = DOM;
        tick(&nodes[who], c, v, tmin, &res[who]);
        nodes[who].k++;
    }
}

int sim_decoded_ok(const sim_result *r, const uint8_t *bits, int nbits)
{
    if (r->ndec < nbits) return 0;
    for (int i = 0; i < nbits; i++)
        if (r->dec[i] != bits[i]) return 0;
    return 1;
}

int can_link_ok(const can_cfg *c, const uint8_t *bits, int nbits,
                double e_tx, double e_rx, double frac, double d_ns)
{
    static sim_result r[2];
    sim_node_cfg nd[2];
    memset(nd, 0, sizeof nd);
    nd[0].tq = c->tq_ns * (1.0 + e_tx);
    nd[0].tx_at_start = 1;
    nd[0].bits = bits;
    nd[0].nbits = nbits;
    nd[0].arb_end = -1;
    nd[1].tq = c->tq_ns * (1.0 + e_rx);
    nd[1].phi = frac * nd[1].tq;
    double d[SIM_MAXN][SIM_MAXN] = {{0}};
    d[0][1] = d[1][0] = d_ns;
    double t_end = (nbits + 4.0) * c->nbt * c->tq_ns * 1.1;
    can_sim(c, 2, nd, d, t_end, r);
    return sim_decoded_ok(&r[1], bits, nbits);
}
