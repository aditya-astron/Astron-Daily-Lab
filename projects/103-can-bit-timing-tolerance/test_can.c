/*
 * Astron Built this AP
 * Project 103 | Embedded firmware | CAN bit timing and oscillator tolerance
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-14 IST
 *
 * Checks: CRC-15 catalogue value, stuffing rules, a hand-worked bit timing,
 * search vs recipe, and the simulator against the closed-form limits.
 */
#include "can_bt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;

#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            fails++;                             \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                 \
            printf("\n");                        \
        }                                        \
    } while (0)

static void test_crc_and_stuffing(void)
{
    /* CRC-15/CAN check value for ASCII "123456789" is 0x059E */
    const char *s = "123456789";
    uint8_t b[72];
    for (int i = 0; i < 9; i++)
        for (int k = 0; k < 8; k++) b[8 * i + k] = (s[i] >> (7 - k)) & 1;
    CHECK(can_crc15(b, 72) == 0x059E, "crc15 = 0x%04X", can_crc15(b, 72));

    /* a frame with its CRC appended leaves a zero remainder */
    uint8_t raw[64];
    for (int i = 0; i < 40; i++) raw[i] = (uint8_t)((i * 7 + 3) % 5 == 0);
    uint16_t crc = can_crc15(raw, 40);
    for (int i = 0; i < 15; i++) raw[40 + i] = (crc >> (14 - i)) & 1;
    CHECK(can_crc15(raw, 55) == 0, "residue %04X", can_crc15(raw, 55));

    /* stuffed region never has six equal bits; unstuffing restores input */
    srand(3);
    for (int t = 0; t < 2000; t++) {
        uint8_t in[100], out[200], back[100];
        int n = 1 + rand() % 100;
        int bias = rand() % 8;
        for (int i = 0; i < n; i++) in[i] = (uint8_t)(rand() % 8 < bias);
        int k = can_stuff(in, n, out, 200);
        int run = 1, bad = 0, m = 0, r2 = 0;
        for (int i = 1; i < k; i++) {
            run = out[i] == out[i - 1] ? run + 1 : 1;
            if (run > 5) bad = 1;
        }
        uint8_t last = 2;
        for (int i = 0; i < k; i++) {
            if (r2 == 5) {         /* stuff bit: drop it, it starts a new run */
                r2 = 1;
                last = out[i];
                continue;
            }
            back[m++] = out[i];
            r2 = out[i] == last ? r2 + 1 : 1;
            last = out[i];
        }
        CHECK(!bad && m == n && memcmp(in, back, (size_t)n) == 0, "stuffing trial %d", t);
    }
}

static void test_hand_timing(void)
{
    /* 16 MHz, 500 kbit/s, 300 ns transceiver loop + 20 m at 5 ns/m:
     * 32 clocks per bit; brp 2 gives tq = 125 ns and nbt = 16.
     * prop >= 2 * 400 / 125 = 6.4 -> 7 tq; 16 - 1 - 7 = 8 -> ps1 = ps2 = 4.
     * cond1 = 4 / (2 (208 - 4)) = 0.98039 %, cond2 = 4 / 320 = 1.25 %. */
    can_bus b = {16e6, 500e3, 400.0};
    can_cfg c;
    CHECK(can_cfg_recipe(&b, 2, 16, &c), "recipe infeasible");
    CHECK(c.prop == 7 && c.ps1 == 4 && c.ps2 == 4 && c.sjw == 4,
          "got %d %d %d %d", c.prop, c.ps1, c.ps2, c.sjw);
    CHECK(fabs(can_df_cond1(&c) - 4.0 / 408.0) < 1e-15, "cond1");
    CHECK(fabs(can_df_cond2(&c) - 0.0125) < 1e-15, "cond2");
    CHECK(fabs(can_df_max_exact(&c) - 4.0 / 412.0) < 1e-15, "exact");

    can_cfg best;
    CHECK(can_cfg_search(&b, &best, 0) > 0, "search empty");
    CHECK(fabs(can_df_max(&best) - 4.0 / 408.0) < 1e-12, "search df %g",
          can_df_max(&best));
}

static void test_search_vs_recipe(void)
{
    const double fclk[] = {8e6, 16e6, 24e6, 40e6};
    const double rate[] = {1e6, 500e3, 250e3, 125e3};
    for (int a = 0; a < 4; a++)
        for (int r = 0; r < 4; r++)
            for (double loop = 100; loop <= 1500; loop += 50) {
                can_bus b = {fclk[a], rate[r], loop};
                can_cfg ce, cr;
                int nr = can_cfg_search(&b, &cr, 1);
                int ne = can_cfg_search(&b, &ce, 0);
                if (nr) {
                    CHECK(ne && can_df_max(&ce) >= can_df_max(&cr) - 1e-15,
                          "search below recipe");
                    CHECK(cr.prop * cr.tq_ns >= 2 * loop - 1e-9, "prop too short");
                }
                if (ne) {
                    CHECK(ce.prop * ce.tq_ns >= 2 * loop - 1e-9, "prop too short");
                    CHECK(fabs(ce.brp * ce.nbt * rate[r] - fclk[a]) < 1e-6, "rate");
                }
            }
}

static uint8_t bits[SIM_MAXB];

static void test_nominal_link(void)
{
    can_cfg c = {2, 16, 7, 4, 4, 4, 125.0};
    for (unsigned seed = 1; seed <= 20; seed++) {
        uint8_t data[8];
        srand(seed);
        for (int i = 0; i < 8; i++) data[i] = (uint8_t)rand();
        int arb;
        int n = can_build_frame((uint16_t)(rand() & 0x7FF), data, 8, bits, SIM_MAXB, &arb);
        for (int p = 0; p < 16; p++)
            CHECK(can_link_ok(&c, bits, n, 0, 0, p / 16.0, 300.0),
                  "nominal link seed %u phase %d", seed, p);
    }
}

static void test_cond1_limit(void)
{
    /* resync edge after SOF + one recessive bit, then 13 dominant bits; a
     * slow receiver must place its 13th sample before the run ends */
    can_cfg c = {2, 16, 3, 6, 6, 4, 125.0};
    int n = 0;
    bits[n++] = DOM;
    bits[n++] = REC;
    for (int i = 0; i < 13; i++) bits[n++] = DOM;
    bits[n++] = REC;
    bits[n++] = REC;
    double late = c.ps2 / (26.0 * c.nbt - c.ps2);

    int ok_all = 1;
    for (int p = 0; p < 256; p++)
        ok_all &= can_link_ok(&c, bits, n, -0.999 * late, 0.999 * late, p / 256.0, 0);
    CHECK(ok_all, "fails below the exact limit");

    /* place a receiver tick just before the edge: the worst phase */
    double dfs[2] = {1.002 * late, can_df_cond1(&c)};
    for (int k = 0; k < 2; k++) {
        double df = dfs[k];
        double tqr = c.tq_ns * (1 + df), edge = 2 * c.nbt * c.tq_ns * (1 - df);
        double frac = fmod(edge - 1e-4 * tqr, tqr) / tqr;
        CHECK(!can_link_ok(&c, bits, n, -df, df, frac, 0),
              "should fail at df = %.6f", df);
    }
    CHECK(can_df_cond1(&c) > late * 1.01, "Bosch form not above exact");
}

static void test_cond2_limit(void)
{
    can_cfg c = {2, 16, 3, 6, 6, 4, 125.0};
    int n = 0;
    for (int i = 0; i < 5; i++) bits[n++] = DOM;
    while (n + 10 <= 1600) {
        for (int i = 0; i < 5; i++) bits[n++] = REC;
        for (int i = 0; i < 5; i++) bits[n++] = DOM;
    }
    bits[n++] = REC;
    double xf = c.sjw / (20.0 * c.nbt + c.sjw);
    int ok_all = 1, bosch_fails = 0;
    for (int p = 0; p < 32; p++) {
        ok_all &= can_link_ok(&c, bits, n, 0.98 * xf, -0.98 * xf, p / 32.0, 0);
        ok_all &= can_link_ok(&c, bits, n, -0.98 * xf, 0.98 * xf, p / 32.0, 0);
        double db = can_df_cond2(&c);
        bosch_fails += !can_link_ok(&c, bits, n, db, -db, p / 32.0, 0);
    }
    CHECK(ok_all, "10-bit stream fails at 0.98 of the exact limit");
    CHECK(bosch_fails > 0, "Bosch cond2 never fails on 1600 bits");
}

static void test_arbitration_window(void)
{
    can_cfg c = {2, 16, 7, 4, 4, 4, 125.0};
    uint8_t a[256], b[256], da[8] = {1, 2, 3, 4, 5, 6, 7, 8}, db[8] = {9, 8, 7, 6, 5, 4, 3, 2};
    int arb_a, arb_b;
    int na = can_build_frame(0x65B, da, 8, a, 256, &arb_a);
    int nb = can_build_frame(0x65A, db, 8, b, 256, &arb_b);
    int lose = -1;
    for (int i = 0; i < na; i++)
        if (a[i] != b[i]) { lose = i; break; }
    CHECK(lose == arb_a - 1, "IDs diverge at %d, arbitration ends %d", lose, arb_a);

    double sp = 1 + c.prop + c.ps1;
    double dl[2] = {0.5 * (sp - 0.05) * c.tq_ns, 0.5 * (sp + 1.05) * c.tq_ns};
    for (int k = 0; k < 2; k++) {
        int good = 0;
        for (int p = 0; p < 32; p++) {
            static sim_result r[2];
            sim_node_cfg nd[2];
            memset(nd, 0, sizeof nd);
            nd[0] = (sim_node_cfg){c.tq_ns, 0, 1, 0, a, na, arb_a};
            nd[1] = (sim_node_cfg){c.tq_ns, (p + 0.5) / 32 * c.tq_ns, 0, 1, b, nb, arb_b};
            double d[SIM_MAXN][SIM_MAXN] = {{0}};
            d[0][1] = d[1][0] = dl[k];
            can_sim(&c, 2, nd, d, (nb + 6.0) * c.nbt * c.tq_ns * 1.1, r);
            good += r[0].lost_at == lose && sim_decoded_ok(&r[0], b, nb) &&
                    sim_decoded_ok(&r[1], b, nb) && r[1].bit_error_at < 0;
        }
        if (k == 0) CHECK(good == 32, "below sp/2: %d / 32", good);
        else CHECK(good == 0, "beyond (sp+1)/2: %d / 32", good);
    }
}

int main(void)
{
    test_crc_and_stuffing();
    test_hand_timing();
    test_search_vs_recipe();
    test_nominal_link();
    test_cond1_limit();
    test_cond2_limit();
    test_arbitration_window();
    if (fails) {
        printf("%d check(s) failed\n", fails);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
