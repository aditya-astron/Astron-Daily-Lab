/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 *
 * Lunar telecommand scenario:
 *   8 kbit/s uplink, 2000-bit CLTU per TC frame -> one slot = 0.25 s
 *   1.28 s light time + 0.22 s station and decoder latency -> d = 6 slots
 *   CLCW in every TM frame, one TM frame per second -> Tc = 4 slots
 *   FARM window W = 254 (PW = NW = 127)
 */
#include "cop1.h"
#include "linksim.h"
#include <stdio.h>

#define SLOT_S 0.25
#define D 6
#define TC 4

static sim_cfg_t lunar(void)
{
    sim_cfg_t c = sim_default();
    c.d = D; c.Tc = TC; c.K = 120; c.W = 254; c.holdoff = 2 * D;
    c.nslots = 10000000;
    return c;
}

int main(void)
{
    printf("Lunar TC link: slot %.2f s, d = %d slots (%.2f s), Tc = %d slots, RTT window 2d+Tc-1 = %d\n\n",
           SLOT_S, D, D * SLOT_S, TC, 2 * D + TC - 1);

    printf("1) Throughput (delivered frames per slot), large window, no timer recoveries\n");
    printf("   p      q     exact    textbook  Monte Carlo        z\n");
    double ps[] = {0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3};
    double qs[] = {0.0, 0.2};
    for (int iq = 0; iq < 2; iq++)
        for (int i = 0; i < 7; i++) {
            sim_cfg_t c = lunar();
            c.p = ps[i]; c.q = qs[iq]; c.seed = 10 + i + 7 * iq;
            sim_res_t r;
            sim_run(&c, &r);
            double ex = cop1_exact_throughput(c.p, c.q, D, TC);
            double un = cop1_uniform_phase_throughput(c.p, c.q, D, TC);
            printf("  %5.3f  %.1f  %.5f  %.5f   %.5f+-%.5f  %+5.2f\n", c.p, c.q, ex, un,
                   r.throughput, r.stderr_tp, (r.throughput - ex) / r.stderr_tp);
        }

    printf("\n   largest exact/textbook gap, Tc in 1..12, d = %d:\n", D);
    double pmax[] = {0.1, 0.5};
    for (int k = 0; k < 2; k++) {
        double worst = 0, wp = 0;
        int wTc = 0;
        for (int Tc = 1; Tc <= 12; Tc++)
            for (int ip = 1; ip <= (int)(pmax[k] * 1000 + 0.5); ip++) {
                double p = ip / 1000.0;
                double g = cop1_exact_throughput(p, 0, D, Tc) /
                           cop1_uniform_phase_throughput(p, 0, D, Tc) - 1;
                if (g < 0) g = -g;
                if (g > worst) { worst = g; wTc = Tc; wp = p; }
            }
        printf("   p <= %.1f: %.2f %% (Tc = %d, p = %.3f)\n", pmax[k], 100 * worst, wTc, wp);
    }

    printf("\n2) FOP window K, error-free and at p = 0.02 (exact large-window value %.4f)\n",
           cop1_exact_throughput(0.02, 0, D, TC));
    printf("    K   p=0      p=0.02\n");
    int Ks[] = {4, 8, 12, 14, 15, 16, 20, 30, 60, 120};
    for (int i = 0; i < 10; i++) {
        sim_cfg_t c = lunar();
        c.K = Ks[i]; c.p = 0; c.nslots = 200000;
        sim_res_t a, b;
        sim_run(&c, &a);
        c.p = 0.02; c.nslots = 4000000;
        sim_run(&c, &b);
        printf("  %3d  %.4f   %.4f\n", c.K, a.throughput, b.throughput);
    }

    printf("\n3) Go-back policy on repeated retransmit flags\n");
    printf("   p      holdoff tp  frames/deliv   naive tp  frames/deliv   go-backs (hold/naive)\n");
    double pp[] = {0.01, 0.05, 0.1, 0.14, 0.2, 0.3};
    for (int i = 0; i < 6; i++) {
        sim_cfg_t c = lunar();
        c.p = pp[i]; c.nslots = 4000000;
        sim_res_t a, b;
        sim_run(&c, &a);
        c.naive = 1;
        sim_run(&c, &b);
        printf("  %4.2f    %.4f      %.3f        %.4f      %.3f         %ld / %ld\n", c.p,
               a.throughput, (double)a.sent / a.delivered, b.throughput,
               (double)b.sent / b.delivered, a.gobacks_clcw, b.gobacks_clcw);
    }

    printf("\n4) 20-frame command burst, K = 15, p = 0.05: time to verified completion vs T1\n");
    {
        sim_cfg_t c = lunar();
        c.K = 15; c.p = 0; c.q = 0; c.nslots = 20000;
        burst_res_t r;
        sim_burst(&c, 20, 10000, &r);
        printf("   error-free: %.2f s mean, %.2f s worst phase\n", r.mean_slots * SLOT_S,
               r.p95_slots * SLOT_S);
    }
    long T1s[] = {2, 4, 8, 12, 15, 19, 23, 27, 40, 80};
    double qq[] = {0.1, 0.3};
    for (int iq = 0; iq < 2; iq++) {
        printf("   q = %.1f\n   T1 [s]  mean [s]  p95 [s]  frames  timer go-backs\n", qq[iq]);
        for (int i = 0; i < 10; i++) {
            sim_cfg_t c = lunar();
            c.K = 15; c.p = 0.05; c.q = qq[iq]; c.T1 = T1s[i]; c.nslots = 20000; c.seed = 77;
            burst_res_t r;
            sim_burst(&c, 20, 100000, &r);
            printf("   %5.2f   %6.2f    %6.2f   %5.2f   %.3f\n", T1s[i] * SLOT_S,
                   r.mean_slots * SLOT_S, r.p95_slots * SLOT_S, r.mean_frames,
                   r.mean_timer_gobacks);
        }
    }

    printf("\n5) Lockout vs FOP window, W = 10, p = 0.1, q = 0.5, T1 = 3 slots, 200 runs each\n");
    for (int K = 3; K <= 7; K++) {
        int locked = 0;
        for (int s = 0; s < 200; s++) {
            sim_cfg_t c = lunar();
            c.W = 10; c.K = K; c.T1 = 3; c.p = 0.1; c.q = 0.5;
            c.nslots = 20000; c.warmup = 0; c.seed = 1000 + s;
            sim_res_t r;
            sim_run(&c, &r);
            locked += r.lockout || r.alert == FOP_ALERT_LOCKOUT;
        }
        printf("   K = %d: %3d / 200 runs locked out\n", K, locked);
    }
    return 0;
}
