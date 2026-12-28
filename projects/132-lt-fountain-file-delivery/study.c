/*
 * Astron Built this AP
 * Project 132 | Telemetry and error correction | LT fountain codes vs deferred-NAK ARQ for deep-space file delivery
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-28 IST
 *
 * Study: robust soliton tuning, the and-or threshold, peeling vs ML
 * decoding, a payload round trip, and when an LT-coded file beats
 * deferred-NAK ARQ on completion time as the light time grows.
 */
#include "lt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/* Received symbols needed for the peeling decoder to finish. */
static uint32_t symbols_to_decode(const degdist_t *dd, uint64_t seed, uint32_t *nb, uint8_t *mark)
{
    peel_t p;
    peel_init(&p, dd->k, 0);
    uint32_t esi = 0;
    for (;;) {
        uint32_t d = lt_neighbors(dd, seed, esi++, nb, mark);
        if (peel_add(&p, nb, d, NULL) == dd->k) break;
    }
    peel_free(&p);
    return esi;
}

typedef struct { double mean, p99, max, at_beta; } ovh_t;

static ovh_t overhead_stats(const degdist_t *dd, int trials, uint64_t seed0)
{
    uint32_t k = dd->k;
    uint32_t *nb = malloc(k * 4), *need = malloc(trials * 4);
    uint8_t *mark = calloc(k, 1);
    double sum = 0;
    int ok = 0;
    for (int t = 0; t < trials; t++) {
        need[t] = symbols_to_decode(dd, seed0 + t, nb, mark);
        sum += need[t];
        ok += need[t] <= k * dd->beta;
    }
    qsort(need, trials, 4, cmp_u32);
    ovh_t o;
    o.mean = sum / trials / k - 1;
    o.p99 = (double)need[(int)ceil(0.99 * trials) - 1] / k - 1;
    o.max = (double)need[trials - 1] / k - 1;
    o.at_beta = (double)ok / trials;
    free(nb); free(need); free(mark);
    return o;
}

int main(void)
{
    clock_t t0 = clock();

    /* ------------------------------------------------------------------ */
    printf("== 1. Robust soliton tuning: reception overhead of the peeling decoder ==\n");
    printf("   overhead = received/k - 1. 'tree' = and-or threshold: smallest eps whose fixed\n");
    printf("   point leaves under half an input missing. 'P(<=k beta)' = fraction of runs decoded\n");
    printf("   within Luby's k beta, to compare with his 1 - delta.\n\n");
    printf("%6s %5s %5s %7s %5s %6s %6s | %7s %7s %7s %7s | %10s %6s\n",
           "k", "c", "delta", "R", "spike", "beta", "Om'(1)", "tree", "mean", "p99", "max",
           "P(<=kbeta)", "1-dlt");
    const uint32_t ks[3] = {1024, 16384, 65536};
    const int trials[3] = {1000, 200, 100};
    const double cd[5][2] = {{0.01, 0.5}, {0.03, 0.5}, {0.1, 0.5}, {0.1, 0.05}, {0.3, 0.05}};
    double link_mean = 0, link_p99 = 0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 5; b++) {
            degdist_t dd;
            degdist_robust_soliton(&dd, ks[a], cd[b][0], cd[b][1]);
            ovh_t o = overhead_stats(&dd, trials[a], 1000u * (a + 1) + 100u * b);
            double th = andor_threshold(&dd, 0.5 / ks[a]);
            printf("%6u %5.2f %5.2f %7.1f %5u %6.4f %6.2f | %6.2f%% %6.2f%% %6.2f%% %6.2f%% | %10.3f %6.2f\n",
                   ks[a], cd[b][0], cd[b][1], dd.R, dd.spike, dd.beta, degdist_mean(&dd),
                   100 * th, 100 * o.mean, 100 * o.p99, 100 * o.max, o.at_beta, 1 - cd[b][1]);
            if (a == 2 && b == 1) { link_mean = o.mean; link_p99 = o.p99; }
            degdist_free(&dd);
        }
        printf("\n");
    }

    /* ------------------------------------------------------------------ */
    printf("== 2. And-or tree vs decoder, k = 65536, c = 0.03, delta = 0.5 ==\n");
    {
        const uint32_t k = 65536;
        degdist_t dd;
        degdist_robust_soliton(&dd, k, 0.03, 0.5);
        uint32_t *nb = malloc(k * 4);
        uint8_t *mark = calloc(k, 1);
        printf("   threshold %.4f; fraction of inputs still unknown after (1+eps)k symbols\n", andor_threshold(&dd, 0.5 / k));
        printf("%7s %10s %10s %14s\n", "eps", "tree", "MC mean", "runs complete");
        const double eps[6] = {-0.05, 0.0, 0.01, 0.015, 0.02, 0.03};
        for (int e = 0; e < 6; e++) {
            const int T = 20;
            double s = 0;
            int full = 0;
            uint32_t n = (uint32_t)lround(k * (1 + eps[e]));
            for (int t = 0; t < T; t++) {
                peel_t p;
                peel_init(&p, k, 0);
                uint32_t kn = 0;
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t d = lt_neighbors(&dd, 50000 + t, i, nb, mark);
                    kn = peel_add(&p, nb, d, NULL);
                }
                s += 1.0 - (double)kn / k;
                full += kn == k;
                peel_free(&p);
            }
            printf("%+7.3f %10.5f %10.5f %11d/%d\n", eps[e], andor_unrecovered(&dd, eps[e]), s / T, full, T);
        }
        free(nb); free(mark);
        degdist_free(&dd);
    }

    /* ------------------------------------------------------------------ */
    printf("\n== 3. Peeling vs GF(2) maximum-likelihood decoding, k = 1024 ==\n");
    {
        const uint32_t k = 1024;
        const int T = 200;
        degdist_t dd;
        degdist_robust_soliton(&dd, k, 0.03, 0.5);
        uint32_t *nb = malloc(k * 4);
        uint8_t *mark = calloc(k, 1);
        double sp = 0, sm = 0, sr = 0;
        rng_t r;
        rng_seed(&r, 99);
        for (int t = 0; t < T; t++) {
            peel_t p;
            gf2_t g, gr;
            peel_init(&p, k, 0);
            gf2_init(&g, k, 0);
            gf2_init(&gr, k, 0);
            uint32_t esi = 0, np = 0, nm = 0;
            while (!np) {
                uint32_t d = lt_neighbors(&dd, 7000 + t, esi++, nb, mark);
                if (peel_add(&p, nb, d, NULL) == k) np = esi;
                if (!nm && gf2_add(&g, nb, d, NULL) == k) nm = esi;
            }
            uint64_t row[16];
            uint32_t nr = 0;
            while (gr.rank < k) {
                for (int w = 0; w < 16; w++) row[w] = rng_next(&r);
                gf2_add_row(&gr, row, NULL);
                nr++;
            }
            sp += np - (double)k; sm += nm - (double)k; sr += nr - (double)k;
            peel_free(&p); gf2_free(&g); gf2_free(&gr);
        }
        double er = 0;
        for (uint32_t m = 0; m < 80; m++) er += 1 - random_fountain_success(k, k + m);
        printf("   mean extra symbols beyond k (%d runs)\n", T);
        printf("   LT, peeling                 %8.1f  (%.2f %%)\n", sp / T, 100 * sp / T / k);
        printf("   LT, ML elimination          %8.2f\n", sm / T);
        printf("   dense random code, ML       %8.3f  (theory sum_m 1 - P(k, k+m) = %.4f)\n", sr / T, er);
        printf("   LT symbols carry %.1f inputs on average, a dense one %u\n", degdist_mean(&dd), k / 2);
        free(nb); free(mark);
        degdist_free(&dd);
    }

    /* ------------------------------------------------------------------ */
    printf("\n== 4. Payload round trip: 4 MiB file, 1024-byte symbols, 20 %% erasures ==\n");
    {
        const uint32_t k = 4096;
        const size_t L = 1024;
        degdist_t dd;
        degdist_robust_soliton(&dd, k, 0.03, 0.5);
        uint8_t *src = malloc(k * L), *sym = malloc(L), *mark = calloc(k, 1);
        uint32_t *nb = malloc(k * 4);
        rng_t r;
        rng_seed(&r, 2026);
        for (size_t i = 0; i < k * L; i++) src[i] = (uint8_t)rng_next(&r);
        for (int t = 0; t < 3; t++) {
            peel_t p;
            peel_init(&p, k, L);
            uint32_t sent = 0, rx = 0;
            clock_t c0 = clock();
            while (p.n_known < k) {
                uint32_t d = lt_neighbors(&dd, 4242 + t, sent, nb, mark);
                lt_encode_symbol(src, L, nb, d, sym);
                sent++;
                if (rng_unit(&r) < 0.2) continue;
                rx++;
                peel_add(&p, nb, d, sym);
            }
            double ms = 1e3 * (clock() - c0) / CLOCKS_PER_SEC;
            printf("   run %d: sent %u, received %u (overhead %.2f %%), bytes match: %s, "
                   "%.1f XORs per input, %.0f ms encode+decode\n",
                   t, sent, rx, 100.0 * rx / k - 100, memcmp(p.data, src, k * L) ? "NO" : "yes",
                   (double)p.xor_ops / k, ms);
            peel_free(&p);
        }
        free(src); free(sym); free(mark); free(nb);
        degdist_free(&dd);
    }

    /* ------------------------------------------------------------------ */
    printf("\n== 5. File delivery: deferred-NAK ARQ vs LT with a stop message ==\n");
    {
        const double N = 65536, seg_bits = 1024 * 8, rate = 2e6;
        const double Ts = seg_bits / rate, first_pass = N * Ts;
        printf("   64 MiB file, N = %.0f segments of 1024 B, %.0f Mb/s, one pass %.1f s\n", N, rate / 1e6, first_pass);
        printf("   LT block: k = N, c = 0.03, delta = 0.5: mean overhead %.2f %%, p99 %.2f %% (section 1)\n",
               100 * link_mean, 100 * link_p99);
        printf("   ARQ:  T = Ts N/(1-p) + (2 E[R] - 1) tau      LT:  T = Ts k (1+eps)/(1-p) + tau\n\n");
        const double ps[3] = {0.01, 0.05, 0.2};
        const char *names[6] = {"LEO", "GEO", "Moon", "Sun-Earth L2", "Mars, closest", "Mars, farthest"};
        const double taus[6] = {0.01, 0.125, 1.28, 5.0, 182.0, 1338.0};
        for (int i = 0; i < 3; i++) {
            double p = ps[i], ER = arq_expected_rounds(N, p);
            double extra_lt = Ts * N * link_mean / (1 - p);
            double tau_x = extra_lt / (2 * (ER - 1));
            printf("   p = %.2f: E[R] = %.3f rounds, P(R <= %d) = %.3f, LT costs %.1f s more airtime;"
                   " LT wins beyond tau = %.2f s\n",
                   p, ER, (int)ceil(ER), arq_rounds_cdf(N, p, (int)ceil(ER)), extra_lt, tau_x);
            printf("   %16s %9s %12s %12s %8s\n", "link", "tau s", "ARQ s", "LT s", "ARQ/LT");
            for (int j = 0; j < 6; j++) {
                double tau = taus[j];
                double Ta = Ts * N / (1 - p) + (2 * ER - 1) * tau;
                double Tl = Ts * N * (1 + link_mean) / (1 - p) + tau;
                printf("   %16s %9.2f %12.1f %12.1f %8.2f\n", names[j], tau, Ta, Tl, Ta / Tl);
            }
            printf("\n");
        }
    }

    printf("study time %.1f s\n", (double)(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}
