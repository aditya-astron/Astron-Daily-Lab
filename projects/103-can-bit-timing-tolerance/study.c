/*
 * Astron Built this AP
 * Project 103 | Embedded firmware | CAN bit timing and oscillator tolerance
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-14 IST
 *
 * Bit timing for a spacecraft CAN bus and a check of the tolerance rules
 * against the tq-level synchroniser:
 *   1. best legal configuration per clock, bit rate and transceiver class,
 *      and the longest harness that still tolerates a 0.5 % resonator
 *   2. condition 2 (10-bit stuffed edge gap) vs stream length
 *   3. condition 1 (13-bit edge-free window), late and early sides
 *   4. propagation segment: arbitration margin vs one-way delay, and the
 *      corner with design-limit delay and clock error together
 */
#include "can_bt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NS_PER_M 5.0          /* twisted pair, ~0.67 c */

static uint8_t bits[SIM_MAXB];

static int worst_stream(int len)
{
    /* SOF plus four dominant, then 5 recessive / 5 dominant: stuffing makes
     * this legal, and it is the longest gap between recessive-to-dominant
     * edges a valid frame can have. */
    int n = 0;
    for (int i = 0; i < 5; i++) bits[n++] = DOM;
    while (n + 10 <= len) {
        for (int i = 0; i < 5; i++) bits[n++] = REC;
        for (int i = 0; i < 5; i++) bits[n++] = DOM;
    }
    bits[n++] = REC;
    return n;
}

static int run13_stream(void)
{
    int n = 0;
    bits[n++] = DOM;                         /* SOF, hard sync    */
    bits[n++] = REC;
    for (int i = 0; i < 13; i++) bits[n++] = DOM;   /* resync edge, then 13 */
    bits[n++] = REC;
    bits[n++] = REC;
    return n;
}

/* smallest df that breaks reception, scanning upward from lo in steps; the
 * failure set is not monotone in df at a fixed phase (the edge quantum wraps)
 * so bisection can step over it */
static double first_fail(const can_cfg *c, int nb, int rx_fast, double frac,
                         double lo, double hi, double step)
{
    for (double df = lo; df <= hi; df += step) {
        double etx = rx_fast ? df : -df, erx = -etx;
        if (!can_link_ok(c, bits, nb, etx, erx, frac, 0.0)) return df;
    }
    return INFINITY;
}

static double bisect_fail(const can_cfg *c, int nb, int rx_fast, double frac,
                          double lo, double hi)
{
    for (int it = 0; it < 32; it++) {
        double m = 0.5 * (lo + hi), etx = rx_fast ? m : -m;
        if (can_link_ok(c, bits, nb, etx, -etx, frac, 0.0)) lo = m;
        else hi = m;
    }
    return hi;
}

static void section_configs(void)
{
    printf("1. Best configuration per case, 20 m harness (5 ns/m)\n");
    printf("   loop = transceiver t_tx + t_rx; df Bosch / exact in %%\n\n");
    printf("   f_clk  rate    loop  brp nbt prop ps1 ps2 sjw  SP%%   df_B    df_x   "
           "Lmax(0.5%%)\n");
    const double fclk[] = {16e6, 40e6};
    const double rate[] = {1e6, 500e3, 250e3};
    const double loop[] = {150.0, 300.0};
    for (int a = 0; a < 2; a++)
        for (int r = 0; r < 3; r++)
            for (int l = 0; l < 2; l++) {
                can_bus b = {fclk[a], rate[r], loop[l] + 20.0 * NS_PER_M};
                can_cfg c;
                int n = can_cfg_search(&b, &c, 0);
                printf("   %2.0f MHz %4.0fk %5.0f ", fclk[a] / 1e6, rate[r] / 1e3,
                       loop[l]);
                if (!n) {
                    printf("  no legal configuration\n");
                    continue;
                }
                /* longest harness with df_exact >= 0.5 % */
                double lmax = 0.0;
                for (double L = 0.0; L <= 2000.0; L += 1.0) {
                    can_bus bl = {fclk[a], rate[r], loop[l] + L * NS_PER_M};
                    can_cfg cl;
                    if (!can_cfg_search(&bl, &cl, 0)) break;
                    if (can_df_max_exact(&cl) < 0.005) break;
                    lmax = L;
                }
                printf("%3d %3d %4d %3d %3d %3d %5.1f %6.3f %7.3f %7.0f m\n", c.brp,
                       c.nbt, c.prop, c.ps1, c.ps2, c.sjw,
                       100.0 * (1 + c.prop + c.ps1) / c.nbt, 100 * can_df_max(&c),
                       100 * can_df_max_exact(&c), lmax);
            }

    /* exhaustive search against the recipe */
    int worse = 0, total = 0;
    double gain_max = 0.0;
    for (int a = 0; a < 2; a++)
        for (int r = 0; r < 3; r++)
            for (double L = 0; L <= 300; L += 5)
                for (int l = 0; l < 2; l++) {
                    can_bus b = {fclk[a], rate[r], loop[l] + L * NS_PER_M};
                    can_cfg ce, cr;
                    int ne = can_cfg_search(&b, &ce, 0);
                    int nr = can_cfg_search(&b, &cr, 1);
                    if (!ne) continue;
                    total++;
                    double de = can_df_max(&ce), dr = nr ? can_df_max(&cr) : 0.0;
                    if (de > dr + 1e-12) {
                        worse++;
                        if (de - dr > gain_max) gain_max = de - dr;
                    }
                }
    printf("\n   exhaustive vs Bosch recipe over %d cases: recipe short in %d, "
           "by up to %.3f %% df\n\n", total, worse, 100 * gain_max);
}

static void section_cond2(void)
{
    printf("2. Condition 2: worst-case stuffed stream, 10-bit edge gap\n");
    printf("   nbt 16, prop 3, ps1 = ps2 = 6; min over 64 receiver phases\n\n");
    printf("   sjw   bits   rx fast   rx slow   | Bosch     exact fast  exact slow\n");
    for (int sjw = 1; sjw <= 4; sjw += 3) {
        can_cfg c = {2, 16, 3, 6, 6, sjw, 125.0};
        double bosch = can_df_cond2(&c);
        double xf = sjw / (20.0 * c.nbt + sjw), xs = sjw / (20.0 * c.nbt - sjw);
        for (int len = 100; len <= 3200; len *= 4) {
            int nb = worst_stream(len);
            double wf = 1, ws = 1;
            for (int p = 0; p < 64; p++) {
                double f = bisect_fail(&c, nb, 1, p / 64.0, 0.5 * bosch, 3 * bosch);
                double s = bisect_fail(&c, nb, 0, p / 64.0, 0.5 * bosch, 3 * bosch);
                if (f < wf) wf = f;
                if (s < ws) ws = s;
            }
            printf("   %3d %6d  %.6f  %.6f  | %.6f  %.6f    %.6f\n", sjw, nb, wf, ws,
                   bosch, xf, xs);
        }
    }
    printf("\n");
}

static void section_cond1(void)
{
    printf("3. Condition 1: one resync edge, then 13 dominant bits\n");
    printf("   first failing df, scanned in 1e-6 steps over 256 phases\n\n");
    printf("   ps1 ps2  slow rx   PS2/(26n-PS2)  Bosch c1  | fast rx  "
           "(prop+ps1)/(26n+prop+ps1)\n");
    const int segs[][3] = {{3, 6, 6}, {3, 4, 4}, {5, 5, 5}, {7, 3, 5}};
    for (int k = 0; k < 4; k++) {
        can_cfg c = {2, 1 + segs[k][0] + segs[k][1] + segs[k][2], segs[k][0],
                     segs[k][1], segs[k][2], 4, 125.0};
        if (c.sjw > c.ps1) c.sjw = c.ps1;
        int nb = run13_stream();
        double late = c.ps2 / (26.0 * c.nbt - c.ps2);
        int e = c.prop + c.ps1;
        double early = e / (26.0 * c.nbt + e);
        double ws = 1, wf = 1;
        for (int p = 0; p < 256; p++) {
            double s = first_fail(&c, nb, 0, p / 256.0, 0.98 * late, 1.2 * late, 1e-6);
            double f = first_fail(&c, nb, 1, p / 256.0, 0.98 * early, 1.2 * early, 1e-6);
            if (s < ws) ws = s;
            if (f < wf) wf = f;
        }
        printf("   %3d %3d  %.6f  %.6f       %.6f  | %.6f %.6f\n", c.ps1, c.ps2, ws,
               late, can_df_cond1(&c), wf, early);
    }
    printf("\n");
}

/* A (id 0x65B) starts the frame; B (id 0x65A) has a frame pending and joins
 * on hard sync, so B's bits trail A's by the one-way delay. B wins on the
 * last identifier bit, which A must sample dominant. */
typedef struct {
    uint8_t a[256], b[256];
    int na, nb, arb_a, arb_b, lose_bit;
} arb_case;

static void arb_setup(arb_case *k, unsigned seed)
{
    uint8_t da[8], db[8];
    srand(seed);
    for (int i = 0; i < 8; i++) {
        da[i] = (uint8_t)(rand() & 0xFF);
        db[i] = (uint8_t)(rand() & 0xFF);
    }
    k->na = can_build_frame(0x65B, da, 8, k->a, 256, &k->arb_a);
    k->nb = can_build_frame(0x65A, db, 8, k->b, 256, &k->arb_b);
    k->lose_bit = -1;
    for (int i = 0; i < k->na && i < k->nb; i++)
        if (k->a[i] != k->b[i]) { k->lose_bit = i; break; }
}

static int arb_ok(const can_cfg *c, const arb_case *k, double ea, double eb,
                  double frac, double d_ns)
{
    static sim_result r[2];
    sim_node_cfg nd[2];
    memset(nd, 0, sizeof nd);
    nd[0].tq = c->tq_ns * (1 + ea);
    nd[0].tx_at_start = 1;
    nd[0].bits = k->a;
    nd[0].nbits = k->na;
    nd[0].arb_end = k->arb_a;
    nd[1].tq = c->tq_ns * (1 + eb);
    nd[1].phi = frac * nd[1].tq;
    nd[1].tx_on_sync = 1;
    nd[1].bits = k->b;
    nd[1].nbits = k->nb;
    nd[1].arb_end = k->arb_b;
    double d[SIM_MAXN][SIM_MAXN] = {{0}};
    d[0][1] = d[1][0] = d_ns;
    can_sim(c, 2, nd, d, (k->nb + 6.0) * c->nbt * c->tq_ns * 1.1, r);
    return r[0].lost_at == k->lose_bit && r[1].lost_at < 0 &&
           r[1].bit_error_at < 0 && sim_decoded_ok(&r[0], k->b, k->nb) &&
           sim_decoded_ok(&r[1], k->b, k->nb);
}

/* largest one-way delay that still arbitrates, min over phases */
static double arb_dmax(const can_cfg *c, const arb_case *k, double ea, double eb,
                       int nphase)
{
    double worst = INFINITY;
    for (int p = 0; p < nphase; p++) {
        double step = c->tq_ns / 64.0, d = 0.0;
        if (!arb_ok(c, k, ea, eb, (p + 0.5) / nphase, 0.0)) return 0.0;
        while (d < c->nbt * c->tq_ns && arb_ok(c, k, ea, eb, (p + 0.5) / nphase, d + step))
            d += step;
        if (d < worst) worst = d;
    }
    return worst;
}

static void section_arbitration(void)
{
    printf("4. Propagation segment: largest one-way delay that arbitrates\n");
    printf("   (A loses on the last ID bit and both nodes decode B's frame),\n");
    printf("   min over 32 phases, 1/64 tq steps, in tq\n\n");
    printf("   case                     prop ps1 ps2 sjw | d bus   sim df=0"
           "  sp/2  | df_x %%   A fast   B fast\n");
    arb_case k;
    arb_setup(&k, 7);
    const struct { double f, r, loop, L; } cs[] = {
        {16e6, 500e3, 300.0, 20.0}, {16e6, 500e3, 150.0, 20.0},
        {40e6, 1e6, 150.0, 20.0},   {16e6, 250e3, 300.0, 100.0}};
    for (int i = 0; i < 4; i++) {
        can_bus b = {cs[i].f, cs[i].r, cs[i].loop + cs[i].L * NS_PER_M};
        can_cfg c;
        can_cfg_search(&b, &c, 0);
        double dfx = can_df_max_exact(&c);
        double d0 = arb_dmax(&c, &k, 0, 0, 32) / c.tq_ns;
        double dA = arb_dmax(&c, &k, -dfx, dfx, 32) / c.tq_ns;
        double dB = arb_dmax(&c, &k, dfx, -dfx, 32) / c.tq_ns;
        printf("   %2.0f MHz %4.0fk %3.0f ns %3.0f m %3d %3d %3d %3d | %6.2f  %7.2f  %6.2f"
               " | %5.3f %7.2f %7.2f\n", cs[i].f / 1e6, cs[i].r / 1e3, cs[i].loop, cs[i].L,
               c.prop, c.ps1, c.ps2, c.sjw, b.loop_ns / c.tq_ns, d0,
               0.5 * (1 + c.prop + c.ps1), 100 * dfx, dA, dB);
    }

    /* corner: real bus delay and the exact tolerance at once, both signs,
     * random payloads and phases */
    int runs = 0, pass = 0;
    for (int i = 0; i < 4; i++) {
        can_bus b = {cs[i].f, cs[i].r, cs[i].loop + cs[i].L * NS_PER_M};
        can_cfg c;
        can_cfg_search(&b, &c, 0);
        double dfx = can_df_max_exact(&c);
        double dmax = 0.5 * c.prop * c.tq_ns;   /* the most prop allows */
        for (unsigned seed = 1; seed <= 40; seed++) {
            arb_setup(&k, seed);
            for (int p = 0; p < 8; p++)
                for (int s = -1; s <= 1; s += 2) {
                    runs++;
                    pass += arb_ok(&c, &k, s * dfx, -s * dfx, (p + 0.37) / 8, dmax);
                }
        }
    }
    printf("\n   corner check at d = prop/2 and df = df_x: %d / %d arbitrations pass\n\n",
           pass, runs);
}

int main(void)
{
    section_configs();
    section_cond2();
    section_cond1();
    section_arbitration();
    return 0;
}
