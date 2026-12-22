/*
 * Astron Built this AP
 * Project 122 | Telemetry and error correction | CCSDS COP-1 go-back-N telecommand over a lunar link
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-22 IST
 */
#include "cop1.h"
#include "linksim.h"
#include <math.h>
#include <stdio.h>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_farm_windows(void)
{
    farm_t f;
    farm_init(&f, 10);                     /* PW = NW = 5 */
    farm_set_vr(&f, 250);                  /* exercise the 255 -> 0 wrap */
    CHECK(farm_rx_ad(&f, 250) == FARM_ACCEPT && f.vr == 251, "accept");
    CHECK(farm_rx_ad(&f, 255) == FARM_DISCARD_POS && f.retransmit, "pos edge d=4");
    CHECK(farm_rx_ad(&f, 250) == FARM_DISCARD_NEG && f.retransmit, "neg d=-1 keeps flag");
    CHECK(farm_rx_ad(&f, 246) == FARM_DISCARD_NEG, "neg edge d=-5");
    CHECK(farm_rx_ad(&f, 251) == FARM_ACCEPT && !f.retransmit, "accept clears flag");
    for (int s = 252; s <= 256 + 3; s++) farm_rx_ad(&f, (uint8_t)s);
    CHECK(f.vr == 4, "wrapped V(R) = %d", f.vr);
    CHECK(farm_rx_ad(&f, 9) == FARM_LOCKOUT && f.lockout, "d=5 outside PW-1 locks");
    CHECK(farm_rx_ad(&f, 4) == FARM_LOCKED, "locked FARM rejects in-sequence frame");
    CHECK(farm_clcw(&f).lockout == 1, "lockout in CLCW");
    farm_unlock(&f);
    CHECK(farm_rx_ad(&f, 4) == FARM_ACCEPT, "accepts after unlock");
    farm_init(&f, 10);
    farm_set_vr(&f, 10);
    CHECK(farm_rx_ad(&f, 4) == FARM_LOCKOUT, "d=-6 outside NW locks");
}

/*
 * All frames of a full window arrive, every CLCW is lost, the timer fires
 * and the oldest frame is resent. It lands at N(S) - V(R) = -K, which is a
 * harmless duplicate only if K <= NW = W/2.
 */
static int lost_clcw_replay_locks(int W, int K)
{
    farm_t farm;
    fop_t fop;
    farm_init(&farm, W);
    fop_init(&fop, K, 5, 2, 0, 100);
    uint8_t ns; uint32_t data; int retx; long t = 0;
    while (fop_transmit(&fop, t, &ns, &data, &retx)) { farm_rx_ad(&farm, ns); t++; }
    CHECK(fop_outstanding(&fop) == K, "window filled");
    fop_check_timer(&fop, t + 10);
    CHECK(fop_transmit(&fop, t + 10, &ns, &data, &retx) && retx && ns == 0, "timer resend");
    farm_rx_ad(&farm, ns);
    return farm.lockout;
}

static void test_lockout_bound(void)
{
    for (int W = 2; W <= 254; W += 2) {
        CHECK(!lost_clcw_replay_locks(W, W / 2), "W=%d K=W/2 must not lock", W);
        if (W < 254) CHECK(lost_clcw_replay_locks(W, W / 2 + 1), "W=%d K=W/2+1 must lock", W);
    }
}

static void test_fop_nr_guard(void)
{
    fop_t fop;
    fop_init(&fop, 10, 100, 4, 0, 100);
    uint8_t ns; uint32_t data; int retx;
    for (int i = 0; i < 3; i++) fop_transmit(&fop, i, &ns, &data, &retx);
    clcw_t c = { 2, 0, 0 };
    fop_on_clcw(&fop, c, 3);
    CHECK(fop.nnr == 2 && fop_outstanding(&fop) == 1 && !fop.alert, "partial ack");
    c.nr = 5;
    fop_on_clcw(&fop, c, 4);
    CHECK(fop.alert == FOP_ALERT_NR, "N(R) beyond V(S) flagged");
}

/* Error-free link: full rate exactly when K >= 2d + Tc - 1. */
static void test_window_threshold(void)
{
    for (int d = 1; d <= 12; d++)
        for (int Tc = 1; Tc <= 12; Tc++)
            for (int K = 2 * d + Tc - 2; K <= 2 * d + Tc - 1; K++) {
                if (K < 1) continue;
                sim_cfg_t c = sim_default();
                c.p = 0; c.d = d; c.Tc = Tc; c.K = K; c.holdoff = 2 * d;
                c.warmup = 1000; c.nslots = c.warmup + 50L * Tc * 200;
                sim_res_t r;
                sim_run(&c, &r);
                int full = r.delivered == c.nslots - c.warmup;
                CHECK(full == (K == 2 * d + Tc - 1), "d=%d Tc=%d K=%d tp=%.5f", d, Tc, K,
                      r.throughput);
            }
}

static void test_exact_vs_sim(void)
{
    struct { double p, q; int d, Tc; } cases[] = {
        {0.02, 0.0, 6, 4}, {0.10, 0.0, 6, 4}, {0.20, 0.0, 6, 8},
        {0.05, 0.2, 6, 4}, {0.30, 0.3, 3, 5}, {0.10, 0.0, 1, 3},
        {0.15, 0.1, 10, 7}, {0.40, 0.0, 2, 2},
    };
    double worst = 0;
    for (unsigned i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        sim_cfg_t c = sim_default();
        c.p = cases[i].p; c.q = cases[i].q; c.d = cases[i].d; c.Tc = cases[i].Tc;
        c.holdoff = 2 * c.d; c.nslots = 8000000; c.seed = 100 + i;
        sim_res_t r;
        sim_run(&c, &r);
        double ex = cop1_exact_throughput(c.p, c.q, c.d, c.Tc);
        double z = (r.throughput - ex) / r.stderr_tp;
        if (fabs(z) > worst) worst = fabs(z);
        CHECK(fabs(z) < 4.0 && r.order_errors == 0 && r.gobacks_timer == 0,
              "case %u sim %.5f exact %.5f z %.2f", i, r.throughput, ex, z);
    }
    printf("exact chain vs Monte Carlo: worst |z| = %.2f over 8 cases\n", worst);
}

/* With Tc = 1 the phase is irrelevant and the chain reduces to (1-p)/(1+2dp). */
static void test_tc1_closed_form(void)
{
    for (int d = 1; d <= 20; d++)
        for (double p = 0.01; p < 0.9; p += 0.07) {
            double ex = cop1_exact_throughput(p, 0, d, 1);
            double cf = (1 - p) / (1 + 2 * d * p);
            CHECK(fabs(ex - cf) < 1e-12, "d=%d p=%.2f %.15f vs %.15f", d, p, ex, cf);
        }
}

/* Random links, short timers, heavy CLCW loss: K <= W/2 never locks out. */
static void test_random_stress(void)
{
    uint64_t s = 12345;
    long runs = 0, delivered = 0;
    for (int k = 0; k < 400; k++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        sim_cfg_t c = sim_default();
        c.d = 1 + (int)((s >> 33) % 12);
        c.Tc = 1 + (int)((s >> 41) % 10);
        c.W = 2 * (1 + (int)((s >> 20) % 127));
        c.K = 1 + (int)((s >> 10) % (c.W / 2));
        c.p = ((s >> 50) % 1000) / 2000.0;
        c.q = ((s >> 5) % 1000) / 1500.0;
        c.T1 = 1 + (long)((s >> 15) % 40);
        c.holdoff = (s >> 27) & 1 ? 2 * c.d : 0;
        c.naive = (s >> 29) & 1;
        c.nslots = 40000; c.warmup = 0; c.seed = s;
        sim_res_t r;
        sim_run(&c, &r);
        runs++;
        delivered += r.delivered;
        CHECK(!r.lockout && r.alert == FOP_OK && r.order_errors == 0,
              "run %d W=%d K=%d d=%d Tc=%d T1=%ld lock=%d alert=%d oe=%d", k, c.W, c.K, c.d,
              c.Tc, c.T1, r.lockout, r.alert, r.order_errors);
    }
    CHECK(delivered > 0, "something delivered");
    printf("stress: %ld random runs, %ld frames delivered in order, no lockout\n", runs,
           delivered);
}

static void test_dead_link_alert(void)
{
    sim_cfg_t c = sim_default();
    c.p = 1.0; c.T1 = 20; c.tx_limit = 5; c.nslots = 100000; c.warmup = 0;
    sim_res_t r;
    sim_run(&c, &r);
    CHECK(r.alert == FOP_ALERT_LIMIT && r.gobacks_timer == 5, "transmission limit alert");
}

int main(void)
{
    test_farm_windows();
    test_lockout_bound();
    test_fop_nr_guard();
    test_window_threshold();
    test_tc1_closed_form();
    test_exact_vs_sim();
    test_random_stress();
    test_dead_link_alert();
    if (fails) { printf("%d check(s) failed\n", fails); return 1; }
    printf("all tests passed\n");
    return 0;
}
