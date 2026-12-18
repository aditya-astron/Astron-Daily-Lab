/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 *
 * Write amplification and endurance of the FIFO-compacted ring.
 *
 * Model (uniform updates over L keys, C' = record slots per sector, K
 * sectors, two kept blank): a sector is compacted when it is the oldest of
 * K-1 used sectors, i.e. after K-3 more sectors have filled and one record
 * has gone into the newly opened head. A record at slot j survives the U_j
 * user writes that follow it with probability (1 - 1/L)^U_j, so the expected
 * number of copies per compaction m solves
 *
 *     m = sum_j (1 - 1/L)^U_j(m),
 *
 * where the sector layout is [trigger write, m copies, META, user writes].
 * Write amplification is C' / (C' - m - 1).
 */
#include "nvstore.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t st = 99;
static uint64_t rnd(void)
{
    uint64_t z = (st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Expected copies for an integer layout with m copies. */
static double copies_for_layout(int K, int Cp, int L, int m)
{
    double q = 1.0 - 1.0 / L, sum = 0.0;
    int per_sector_user = Cp - m - 1;
    if (per_sector_user <= 0)
        return Cp;
    for (int j = 1; j <= Cp; j++) {
        if (j == m + 2)
            continue;                       /* META slot holds no key */
        int after = 0;
        for (int i = j + 1; i <= Cp; i++)
            after += i == 1 || i >= m + 3;  /* user slots after j */
        double U = after + (double)(K - 3) * per_sector_user + 1;
        sum += pow(q, U);
    }
    return sum;
}

static double model_wa(int K, int Cp, int L)
{
    /* g(x) = c(x) - x with c linearly interpolated between integer layouts;
     * c falls as x rises (fewer user writes per sector), so the root is unique */
    double lo = 0, hi = Cp - 1.0001;
    for (int it = 0; it < 60; it++) {
        double x = 0.5 * (lo + hi);
        int m0 = (int)floor(x);
        double t = x - m0;
        double c = (1 - t) * copies_for_layout(K, Cp, L, m0) + t * copies_for_layout(K, Cp, L, m0 + 1);
        if (c > x)
            lo = x;
        else
            hi = x;
    }
    double m = 0.5 * (lo + hi);
    return Cp / (Cp - m - 1);
}

/* Simulated write amplification; hot = fraction of keys taking 80 % of writes
 * (0 for uniform). */
static double sim_wa(int K, int slots, int L, double hot, double *spread)
{
    flash_t f;
    flash_init(&f, K, slots * NV_SLOT_WORDS, 7);
    nvstore_t s;
    nv_mount(&s, &f);
    for (int k = 0; k < L; k++)
        nv_put(&s, k, (uint64_t)k);
    int nhot = hot > 0 ? (int)(hot * L) : L;
    long warm = 40L * K * slots, meas = 400L * K * slots;
    uint64_t u0 = 0, w0 = 0, e0[64];
    for (long i = 0; i < warm + meas; i++) {
        if (i == warm) {
            u0 = s.user_writes;
            w0 = s.user_writes + s.copy_writes + s.meta_writes;
            for (int k = 0; k < K; k++)
                e0[k] = f.erase_count[k];
        }
        int key;
        if (hot > 0 && rnd() % 100 < 80)
            key = (int)(rnd() % (uint64_t)nhot);
        else if (hot > 0)
            key = nhot + (int)(rnd() % (uint64_t)(L - nhot));
        else
            key = (int)(rnd() % (uint64_t)L);
        if (nv_put(&s, key, rnd()) != NV_OK) {
            printf("put failed\n");
            exit(1);
        }
    }
    double wa = (double)(s.user_writes + s.copy_writes + s.meta_writes - w0) /
                (double)(s.user_writes - u0);
    uint64_t emin = ~0ull, emax = 0;
    for (int k = 0; k < K; k++) {
        uint64_t e = f.erase_count[k] - e0[k];
        emin = e < emin ? e : emin;
        emax = e > emax ? e : emax;
    }
    *spread = (double)(emax - emin);
    flash_free(&f);
    return wa;
}

int main(void)
{
    /* 1 KiB sectors so the key table can reach high fill */
    int slots = 64;
    int Cp = slots - 1;
    printf("Write amplification, 1 KiB sectors (%d record slots each)\n", Cp);
    printf("%3s %5s %6s %8s %8s %7s %8s %7s\n", "K", "keys", "fill", "model", "sim",
           "err %", "80/20", "spread");
    int Ks[] = { 4, 4, 6, 8, 8, 8, 8, 8, 12, 16 };
    double fills[] = { 0.5, 0.95, 0.5, 0.25, 0.5, 0.75, 0.9, 1.0, 0.5, 0.5 };
    double worst = 0;
    for (int i = 0; i < 10; i++) {
        int K = Ks[i];
        int L = (int)(fills[i] * (K - 3) * Cp);
        if (L > NV_MAX_KEYS)
            L = NV_MAX_KEYS;
        double fill = (double)L / ((K - 3) * Cp);
        double sp, sp2;
        double m = model_wa(K, Cp, L);
        double w = sim_wa(K, slots, L, 0, &sp);
        double h = sim_wa(K, slots, L, 0.2, &sp2);
        double err = 100 * (m - w) / w;
        worst = fabs(err) > worst ? fabs(err) : worst;
        printf("%3d %5d %6.2f %8.3f %8.3f %+7.2f %8.3f %7.0f\n", K, L, fill, m, w, err, h,
               sp > sp2 ? sp : sp2);
    }
    printf("worst model error %.2f %%\n\n", worst);

    /* Endurance: 120 parameters, one update every 5 s on average (attitude
     * tuning, counters, last-known-good states), 100k-cycle NOR. */
    slots = 256;                            /* 4 KiB sectors */
    Cp = slots - 1;
    const int L = 120;
    const double rate = 1.0 / 5.0, cycles = 1e5, year = 365.25 * 86400;
    printf("Endurance, 4 KiB sectors, %d keys at %.1f writes/s, %.0e cycles\n", L, rate, cycles);
    printf("%3s %8s %14s %10s\n", "K", "WA", "erases/sec/yr", "life yr");
    for (int K = 4; K <= 12; K += 2) {
        double sp;
        double wa = sim_wa(K, slots, L, 0, &sp);
        double per_sector = rate * wa / Cp / K * year;
        printf("%3d %8.3f %14.1f %10.1f\n", K, wa, per_sector, cycles / per_sector);
    }
    return worst < 3.0 ? 0 : 1;
}
