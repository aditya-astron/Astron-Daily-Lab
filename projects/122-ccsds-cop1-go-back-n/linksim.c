/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 */
#include "linksim.h"
#include "cop1.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double urand(uint64_t *s) { return (splitmix(s) >> 11) * 0x1.0p-53; }

sim_cfg_t sim_default(void)
{
    sim_cfg_t c;
    memset(&c, 0, sizeof c);
    c.p = 0.02; c.q = 0.0;
    c.d = 6; c.Tc = 4;
    c.K = 120; c.W = 254;
    c.T1 = 1L << 40;
    c.holdoff = 2 * c.d;
    c.tx_limit = 1 << 30;
    c.nslots = 2000000; c.warmup = 10000;
    c.seed = 1;
    return c;
}

typedef struct { int valid; uint8_t ns; uint32_t data; } frame_slot_t;
typedef struct { int valid; clcw_t c; } clcw_slot_t;

#define NBATCH 50

void sim_run(const sim_cfg_t *c, sim_res_t *r)
{
    memset(r, 0, sizeof *r);
    int L = c->d + 1;
    frame_slot_t *fq = calloc(L, sizeof *fq);
    clcw_slot_t *cq = calloc(L, sizeof *cq);
    uint64_t rng = c->seed;

    farm_t farm;
    fop_t fop;
    farm_init(&farm, c->W);
    fop_init(&fop, c->K, c->T1, c->holdoff, c->naive, c->tx_limit);

    uint32_t expect = 0;
    long batch_len = (c->nslots - c->warmup) / NBATCH;
    long batch_count[NBATCH] = {0};

    for (long t = 0; t < c->nslots; t++) {
        int counting = t >= c->warmup;
        int b = counting ? (int)((t - c->warmup) / batch_len) : -1;
        if (b >= NBATCH) b = -1;

        /* spacecraft side */
        frame_slot_t *in = &fq[t % L];
        if (in->valid) {
            in->valid = 0;
            if (urand(&rng) >= c->p) {
                int res = farm_rx_ad(&farm, in->ns);
                if (res == FARM_ACCEPT) {
                    if (in->data != expect) r->order_errors++;
                    expect = in->data + 1;
                    if (counting) { r->delivered++; if (b >= 0) batch_count[b]++; }
                } else if (res == FARM_DISCARD_NEG) {
                    if (counting) r->neg_discards++;
                } else if (res == FARM_DISCARD_POS) {
                    if (counting) r->pos_discards++;
                } else if (res == FARM_LOCKOUT) {
                    r->lockout = 1;
                }
            }
        }
        if (t % c->Tc == 0) {
            clcw_slot_t *o = &cq[(t + c->d) % L];
            o->valid = urand(&rng) >= c->q;
            o->c = farm_clcw(&farm);
        }

        /* ground side */
        clcw_slot_t *ci = &cq[t % L];
        if (ci->valid) {
            ci->valid = 0;
            fop_on_clcw(&fop, ci->c, t);
        }
        fop_check_timer(&fop, t);
        uint8_t ns; uint32_t data; int retx;
        if (fop_transmit(&fop, t, &ns, &data, &retx)) {
            frame_slot_t *o = &fq[(t + c->d) % L];
            o->valid = 1; o->ns = ns; o->data = data;
            if (counting) { r->sent++; r->retx += retx; }
        }
        if (fop.alert) break;
    }

    long slots = c->nslots - c->warmup;
    r->throughput = (double)r->delivered / slots;
    double m = 0, s2 = 0;
    for (int i = 0; i < NBATCH; i++) m += (double)batch_count[i] / batch_len;
    m /= NBATCH;
    for (int i = 0; i < NBATCH; i++) {
        double x = (double)batch_count[i] / batch_len - m;
        s2 += x * x;
    }
    r->stderr_tp = sqrt(s2 / (NBATCH - 1) / NBATCH);
    r->gobacks_clcw = fop.gobacks_clcw;
    r->gobacks_timer = fop.gobacks_timer;
    r->alert = fop.alert;
    free(fq);
    free(cq);
}

static int posmod(int a, int m) { return ((a % m) + m) % m; }

/*
 * Renewal chain on the head-of-line frame. State (phi, r): the frame that
 * must be delivered next goes out in a slot with phase phi = t mod Tc, either
 * as part of the normal stream (r = 0) or as the first frame after a go-back
 * (r = 1). On success the next frame follows in slot t+1 as a stream frame.
 * On loss the FOP resends it K slots later:
 *   r = 0: the FARM cannot see a corrupted frame, only the gap it leaves, so
 *          the flag goes up when the next good frame t+J lands at t+J+d,
 *          J ~ Geometric(1-p). The next snapshot m = ceil_Tc(t+J+d) reaches
 *          the FOP at m+d:
 *          K0(J) = 2d + J + ((-(phi+J+d)) mod Tc)
 *   r = 1: the flag is already up; the first snapshot after the resent frame
 *          would have landed is ceil_Tc(t+d):
 *          K1 = 2d + ((-(phi+d)) mod Tc)
 * Each lost CLCW adds Tc without changing the phase, so CLCW loss only adds
 * Tc q/(1-q) to the expected cost.
 */
double cop1_exact_throughput(double p, double q, int d, int Tc)
{
    int n = 2 * Tc;
    double *P = calloc((size_t)n * n, sizeof *P);
    double *cost = calloc(n, sizeof *cost);
    double extra = Tc * q / (1.0 - q);

    for (int r = 0; r < 2; r++)
        for (int phi = 0; phi < Tc; phi++) {
            int s = r * Tc + phi;
            P[s * n + (phi + 1) % Tc] += 1.0 - p;
            cost[s] = 1.0 - p;
            if (r == 1) {
                int K = 2 * d + posmod(-(phi + d), Tc);
                P[s * n + Tc + (phi + K) % Tc] += p;
                cost[s] += p * (K + extra);
            } else {
                double w = p * (1.0 - p);      /* P(loss, J = 1) */
                for (int j = 1; w > 1e-300 && j < 100000; j++, w *= p) {
                    int K = 2 * d + j + posmod(-(phi + j + d), Tc);
                    P[s * n + Tc + (phi + K) % Tc] += w;
                    cost[s] += w * (K + extra);
                }
            }
        }

    /* stationary pi: solve (P^T - I) pi = 0 with one row replaced by sum = 1 */
    double *A = calloc((size_t)n * (n + 1), sizeof *A);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) A[i * (n + 1) + j] = P[j * n + i] - (i == j);
        A[i * (n + 1) + n] = 0.0;
    }
    for (int j = 0; j < n; j++) A[(n - 1) * (n + 1) + j] = 1.0;
    A[(n - 1) * (n + 1) + n] = 1.0;
    for (int k = 0; k < n; k++) {
        int piv = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(A[i * (n + 1) + k]) > fabs(A[piv * (n + 1) + k])) piv = i;
        for (int j = 0; j <= n; j++) {
            double tmp = A[k * (n + 1) + j];
            A[k * (n + 1) + j] = A[piv * (n + 1) + j];
            A[piv * (n + 1) + j] = tmp;
        }
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double f = A[i * (n + 1) + k] / A[k * (n + 1) + k];
            for (int j = k; j <= n; j++) A[i * (n + 1) + j] -= f * A[k * (n + 1) + j];
        }
    }
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) {
        double pi = A[i * (n + 1) + n] / A[i * (n + 1) + i];
        num += pi * (1.0 - p);
        den += pi * cost[i];
    }
    free(P); free(cost); free(A);
    return num / den;
}

/*
 * Textbook go-back-N estimate: every loss costs the mean round-trip
 * 2d + 1 + (Tc-1)/2 slots, ignoring the phase lock after a go-back and the
 * extra delay when the frames after a loss are lost too.
 */
double cop1_uniform_phase_throughput(double p, double q, int d, int Tc)
{
    double EK = 2.0 * d + 1.0 + (Tc - 1) / 2.0 + Tc * q / (1.0 - q);
    return (1.0 - p) / (1.0 - p + p * EK);
}

static int cmp_long(const void *a, const void *b)
{
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

void sim_burst(const sim_cfg_t *c, int B, int ntrials, burst_res_t *r)
{
    memset(r, 0, sizeof *r);
    int L = c->d + 1;
    frame_slot_t *fq = calloc(L, sizeof *fq);
    clcw_slot_t *cq = calloc(L, sizeof *cq);
    long *times = calloc(ntrials, sizeof *times);
    uint64_t rng = c->seed;
    long nok = 0;
    double frames = 0, tgb = 0;

    for (int k = 0; k < ntrials; k++) {
        farm_t farm;
        fop_t fop;
        farm_init(&farm, c->W);
        fop_init(&fop, c->K, c->T1, c->holdoff, c->naive, c->tx_limit);
        fop.backlog = B;
        memset(fq, 0, L * sizeof *fq);
        memset(cq, 0, L * sizeof *cq);
        long t0 = (long)(splitmix(&rng) % (uint64_t)c->Tc);
        long sent = 0, done = -1;
        int bad = 0;

        for (long t = t0; t < t0 + c->nslots; t++) {
            frame_slot_t *in = &fq[t % L];
            if (in->valid) {
                in->valid = 0;
                if (urand(&rng) >= c->p && farm_rx_ad(&farm, in->ns) == FARM_LOCKOUT)
                    bad = 1;
            }
            if (t % c->Tc == 0) {
                clcw_slot_t *o = &cq[(t + c->d) % L];
                o->valid = urand(&rng) >= c->q;
                o->c = farm_clcw(&farm);
            }
            clcw_slot_t *ci = &cq[t % L];
            if (ci->valid) {
                ci->valid = 0;
                fop_on_clcw(&fop, ci->c, t);
            }
            if (fop.backlog == 0 && fop_outstanding(&fop) == 0) { done = t - t0; break; }
            fop_check_timer(&fop, t);
            uint8_t ns; uint32_t data; int retx;
            if (fop_transmit(&fop, t, &ns, &data, &retx)) {
                frame_slot_t *o = &fq[(t + c->d) % L];
                o->valid = 1; o->ns = ns; o->data = data;
                sent++;
            }
            if (fop.alert || bad) break;
        }
        if (done < 0 || fop.alert || bad) { r->failures++; continue; }
        times[nok++] = done;
        frames += sent;
        tgb += fop.gobacks_timer;
    }
    if (nok > 0) {
        double s = 0;
        for (long i = 0; i < nok; i++) s += times[i];
        qsort(times, nok, sizeof *times, cmp_long);
        r->mean_slots = s / nok;
        r->p95_slots = times[(long)(0.95 * (nok - 1))];
        r->mean_frames = frames / nok;
        r->mean_timer_gobacks = tgb / nok;
    }
    free(fq); free(cq); free(times);
}
