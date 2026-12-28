/*
 * Astron Built this AP
 * Project 132 | Telemetry and error correction | LT fountain codes vs deferred-NAK ARQ for deep-space file delivery
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-28 IST
 *
 * Verification. Run: make test
 */
#include "lt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0, checks = 0;

#define CHECK(cond, ...) do {                                   \
    checks++;                                                   \
    if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); }         \
} while (0)

static double harmonic(uint32_t n)
{
    double h = 0.0;
    for (uint32_t i = 1; i <= n; i++) h += 1.0 / i;
    return h;
}

/* --- degree distributions ------------------------------------------------ */
static void test_distributions(void)
{
    degdist_t dd;
    /* Ideal soliton telescopes to exactly 1: 1/k + (1 - 1/k). */
    degdist_ideal_soliton(&dd, 5000);
    double s = 0.0;
    for (uint32_t d = 1; d <= 5000; d++) s += dd.pmf[d];
    CHECK(fabs(s - 1.0) < 1e-12, "ideal soliton sum %.15f", s);
    /* Mean of ideal soliton = 1/k + H_{k-1} */
    double m = degdist_mean(&dd), mref = 1.0 / 5000 + harmonic(4999);
    CHECK(fabs(m - mref) < 1e-10, "ideal mean %.12f vs %.12f", m, mref);
    degdist_free(&dd);

    /* Robust soliton, hand calculation for k = 10000, c = 0.2, delta = 0.05:
     * R = 0.2 ln(200000) 100 = 244.13, k/R = 40.96 -> spike 40,
     * beta = 1 + 0.024413 (H_39 + ln(4882.6)) = 1 + 0.024413 (4.2535 + 8.4934) = 1.3112 */
    degdist_robust_soliton(&dd, 10000, 0.2, 0.05);
    double R = 0.2 * log(10000 / 0.05) * 100.0;
    CHECK(fabs(dd.R - R) < 1e-9 && fabs(dd.R - 244.13) < 0.01, "R = %.4f", dd.R);
    CHECK(dd.spike == 40, "spike %u (k/R = %.2f)", dd.spike, 10000 / dd.R);
    /* beta = 1 + (R/k)(H_{s-1} + ln(R/delta)) in closed form */
    double bref = 1.0 + R / 10000 * (harmonic(dd.spike - 1) + log(R / 0.05));
    CHECK(fabs(dd.beta - bref) < 1e-12, "beta %.14f vs %.14f", dd.beta, bref);
    CHECK(fabs(dd.beta - 1.3112) < 1e-4, "beta %.4f vs hand 1.3112", dd.beta);
    s = 0.0;
    for (uint32_t d = 1; d <= dd.k; d++) s += dd.pmf[d];
    CHECK(fabs(s - 1.0) < 1e-12, "robust sum %.15f", s);
    /* Omega'(1) is the mean degree */
    CHECK(fabs(degdist_dpoly(&dd, 1.0) - degdist_mean(&dd)) < 1e-10, "Omega'(1)");

    /* Sampler: chi-square over degrees 1..10 plus a lumped tail, and mean. */
    rng_t r;
    rng_seed(&r, 42);
    const int T = 400000;
    double cnt[12] = {0}, sum = 0, sum2 = 0;
    for (int t = 0; t < T; t++) {
        uint32_t d = degdist_sample(&dd, &r);
        cnt[d <= 10 ? d : 11] += 1;
        sum += d; sum2 += (double)d * d;
    }
    double chi = 0.0, tail = 1.0;
    for (int d = 1; d <= 10; d++) {
        double e = T * dd.pmf[d];
        chi += (cnt[d] - e) * (cnt[d] - e) / e;
        tail -= dd.pmf[d];
    }
    chi += (cnt[11] - T * tail) * (cnt[11] - T * tail) / (T * tail);
    CHECK(chi < 31.3, "chi-square %.2f on 10 dof (p = 0.0005 point 31.3)", chi);
    double mu = degdist_mean(&dd), var = sum2 / T - (sum / T) * (sum / T);
    CHECK(fabs(sum / T - mu) < 5 * sqrt(var / T), "sample mean %.4f vs %.4f", sum / T, mu);
    degdist_free(&dd);
}

/* --- encoder ------------------------------------------------------------- */
static void test_neighbors(void)
{
    degdist_t dd;
    degdist_robust_soliton(&dd, 2000, 0.1, 0.5);
    uint32_t *a = malloc(2000 * 4), *b = malloc(2000 * 4);
    uint8_t *mark = calloc(2000, 1), *seen = calloc(2000, 1);
    int bad = 0, nondet = 0, dirty = 0;
    for (uint32_t esi = 0; esi < 20000; esi++) {
        uint32_t da = lt_neighbors(&dd, 7, esi, a, mark);
        uint32_t db = lt_neighbors(&dd, 7, esi, b, mark);
        if (da != db || memcmp(a, b, da * 4)) nondet++;
        for (uint32_t i = 0; i < da; i++) {
            if (a[i] >= 2000 || seen[a[i]]) bad++;
            seen[a[i]] = 1;
        }
        for (uint32_t i = 0; i < da; i++) seen[a[i]] = 0;
    }
    for (int i = 0; i < 2000; i++) dirty += mark[i];
    CHECK(!bad, "%d out-of-range or repeated neighbours", bad);
    CHECK(!nondet, "%d symbols not reproducible from (seed, ESI)", nondet);
    CHECK(!dirty, "scratch marks not cleared");
    /* Uniform selection: each input appears with probability mean/k. */
    uint32_t hits[2000] = {0};
    double tot = 0;
    for (uint32_t esi = 0; esi < 50000; esi++) {
        uint32_t d = lt_neighbors(&dd, 9, esi, a, mark);
        for (uint32_t i = 0; i < d; i++) hits[a[i]]++;
        tot += d;
    }
    double e = tot / 2000, chi = 0;
    for (int i = 0; i < 2000; i++) chi += (hits[i] - e) * (hits[i] - e) / e;
    /* 1999 dof: mean 1999, sd 63; allow 5 sd. Degrees are not Poisson-
     * independent across inputs, so this is a loose uniformity check. */
    CHECK(fabs(chi - 1999) < 5 * 63.2, "input usage chi-square %.0f", chi);
    free(a); free(b); free(mark); free(seen);
    degdist_free(&dd);
}

/* --- end-to-end decode with payloads ------------------------------------- */
static void test_roundtrip(void)
{
    const uint32_t k = 500;
    const size_t L = 64;
    degdist_t dd;
    degdist_robust_soliton(&dd, k, 0.1, 0.5);
    uint8_t *src = malloc(k * L), *sym = malloc(L), *out = malloc(k * L), *mark = calloc(k, 1);
    uint32_t *nb = malloc(k * 4);
    rng_t r;
    rng_seed(&r, 1);
    for (size_t i = 0; i < k * L; i++) src[i] = (uint8_t)rng_next(&r);

    for (int trial = 0; trial < 20; trial++) {
        peel_t p;
        gf2_t g;
        peel_init(&p, k, L);
        gf2_init(&g, k, L);
        uint32_t esi = 0, got_p = 0, got_g = 0, rx = 0;
        while (!(got_p && got_g)) {
            uint32_t d = lt_neighbors(&dd, 100 + trial, esi, nb, mark);
            lt_encode_symbol(src, L, nb, d, sym);
            esi++;
            if (rng_unit(&r) < 0.3) continue;          /* channel erasure */
            rx++;
            if (!got_p && peel_add(&p, nb, d, sym) == k) got_p = rx;
            if (!got_g && gf2_add(&g, nb, d, sym) == k) got_g = rx;
            /* ML can never need more symbols than peeling */
            if (got_p && !got_g) { CHECK(0, "peeling finished before ML at %u", rx); break; }
        }
        CHECK(memcmp(p.data, src, k * L) == 0, "peeling payload mismatch, trial %d", trial);
        gf2_solve(&g, out);
        CHECK(memcmp(out, src, k * L) == 0, "ML payload mismatch, trial %d", trial);
        CHECK(got_g <= got_p, "ML %u > peel %u", got_g, got_p);
        peel_free(&p);
        gf2_free(&g);
    }
    free(src); free(sym); free(out); free(mark); free(nb);
    degdist_free(&dd);
}

/* Peeling stops at the largest stopping set of the received graph, which
 * does not depend on the order symbols arrive in. */
static void test_order_invariance(void)
{
    const uint32_t k = 3000, n = 3060;
    degdist_t dd;
    degdist_robust_soliton(&dd, k, 0.03, 0.5);
    uint32_t *nb = malloc(k * 4), *perm = malloc(n * 4);
    uint8_t *mark = calloc(k, 1);
    rng_t r;
    rng_seed(&r, 5);
    int mism = 0, partial = 0;
    for (int trial = 0; trial < 30; trial++) {
        uint32_t ref = 0;
        uint8_t *kref = malloc(k);
        for (int pass = 0; pass < 4; pass++) {
            for (uint32_t i = 0; i < n; i++) perm[i] = i;
            if (pass)
                for (uint32_t i = n - 1; i > 0; i--) {
                    uint32_t j = rng_below(&r, i + 1), t = perm[i];
                    perm[i] = perm[j]; perm[j] = t;
                }
            peel_t p;
            peel_init(&p, k, 0);
            uint32_t kn = 0;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t d = lt_neighbors(&dd, 900 + trial, perm[i], nb, mark);
                kn = peel_add(&p, nb, d, NULL);
            }
            if (pass == 0) { ref = kn; memcpy(kref, p.known, k); if (kn < k) partial++; }
            else if (kn != ref || memcmp(kref, p.known, k)) mism++;
            peel_free(&p);
        }
        free(kref);
    }
    CHECK(!mism, "%d permutations changed the recovered set", mism);
    CHECK(partial > 0, "no partial decodes, test is vacuous");
    free(nb); free(perm); free(mark);
    degdist_free(&dd);
}

/* --- random linear fountain rank ----------------------------------------- */
static void test_random_fountain(void)
{
    const uint32_t k = 32;
    const int T = 40000;
    rng_t r;
    rng_seed(&r, 11);
    int hist[40] = {0};                          /* extra symbols needed */
    for (int t = 0; t < T; t++) {
        gf2_t g;
        gf2_init(&g, k, 0);
        uint32_t n = 0;
        uint64_t row[1];
        while (g.rank < k) {
            row[0] = rng_next(&r) & 0xFFFFFFFFULL;
            gf2_add_row(&g, row, NULL);
            n++;
        }
        int m = (int)(n - k);
        hist[m < 39 ? m : 39]++;
        gf2_free(&g);
    }
    double cum = 0;
    for (int m = 0; m <= 8; m++) {
        cum += hist[m];
        double pe = cum / T, pt = random_fountain_success(k, k + m);
        double sd = sqrt(pt * (1 - pt) / T);
        CHECK(fabs(pe - pt) < 4 * sd + 1e-12, "P(success, k+%d) MC %.5f theory %.5f", m, pe, pt);
        CHECK(1 - pt <= ldexp(1.0, -m) + 1e-15, "2^-m bound at m = %d", m);
    }
    /* k -> inf limit of P(full rank at n = k): prod (1 - 2^-j) = 0.288788 */
    CHECK(fabs(random_fountain_success(2000, 2000) - 0.2887880950866) < 1e-12,
          "Euler limit %.13f", random_fountain_success(2000, 2000));
}

/* --- and-or tree --------------------------------------------------------- */
static void test_andor(void)
{
    /* Degree-1 only: inputs never hit by any of n = (1+eps)k symbols, so
     * y = exp(-(1+eps)) exactly (coupon collector). */
    degdist_t dd;
    {
        dd.k = 1;
        double pmf[2] = {0, 1}, cdf[2] = {0, 1};
        dd.pmf = pmf; dd.cdf = cdf;
        CHECK(fabs(andor_unrecovered(&dd, 0.0) - exp(-1.0)) < 1e-14, "degree-1, eps 0");
        CHECK(fabs(andor_unrecovered(&dd, 0.5) - exp(-1.5)) < 1e-14, "degree-1, eps 0.5");
    }
    /* A fixed short distribution, 0.1 x + 0.5 x^2 + 0.15 x^3 + 0.25 x^4,
     * at k = 1e5: the tree is exact as k -> inf, so the decoded fraction
     * at any overhead should match it to Monte Carlo noise. */
    const uint32_t k = 100000;
    double w[5] = {0, 0.1, 0.5, 0.15, 0.25};
    degdist_custom(&dd, k, w, 4);
    uint32_t *nb = malloc(k * 4);
    uint8_t *mark = calloc(k, 1);
    double eps_list[3] = {0.0, 0.3, 0.6};
    for (int e = 0; e < 3; e++) {
        double eps = eps_list[e], s = 0;
        uint32_t n = (uint32_t)lround(k * (1 + eps));
        for (int t = 0; t < 3; t++) {
            peel_t p;
            peel_init(&p, k, 0);
            uint32_t kn = 0;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t d = lt_neighbors(&dd, 300 + t, i, nb, mark);
                kn = peel_add(&p, nb, d, NULL);
            }
            s += 1.0 - (double)kn / k;
            peel_free(&p);
        }
        double y = andor_unrecovered(&dd, eps);
        CHECK(fabs(s / 3 - y) < 0.002, "eps %.1f: MC %.5f tree %.5f", eps, s / 3, y);
    }
    /* Root finder agrees with plain fixed-point iteration away from threshold */
    double y = 1.0;
    for (int it = 0; it < 5000; it++) y = exp(-1.3 * degdist_dpoly(&dd, 1.0 - y));
    CHECK(fabs(y - andor_unrecovered(&dd, 0.3)) < 1e-12, "iteration %.15f vs root %.15f",
          y, andor_unrecovered(&dd, 0.3));
    degdist_free(&dd);
    free(nb); free(mark);

    /* Robust soliton: a sharp threshold, below the finite-k overhead. */
    degdist_robust_soliton(&dd, 65536, 0.03, 0.5);
    double th = andor_threshold(&dd, 1e-6);
    CHECK(th > 0.0 && th < 0.02, "threshold %.5f", th);
    CHECK(andor_unrecovered(&dd, th - 0.002) > 0.5, "below threshold stalls early");
    CHECK(andor_unrecovered(&dd, th + 0.002) < 1e-6, "above threshold completes");
    degdist_free(&dd);
}

/* --- ARQ rounds ---------------------------------------------------------- */
static void test_arq(void)
{
    /* One segment: geometric, E[R] = 1/(1-p) */
    CHECK(fabs(arq_expected_rounds(1, 0.3) - 1 / 0.7) < 1e-12, "N = 1");
    /* Two segments: E[max of two geometrics] = 2/(1-p) - 1/(1-p^2) */
    double p = 0.4;
    CHECK(fabs(arq_expected_rounds(2, p) - (2 / (1 - p) - 1 / (1 - p * p))) < 1e-12, "N = 2");

    const int N = 1000, T = 20000;
    p = 0.1;
    rng_t r;
    rng_seed(&r, 3);
    double sum = 0, sum2 = 0, segs = 0;
    int le3 = 0;
    for (int t = 0; t < T; t++) {
        int left = N, rounds = 0;
        while (left > 0) {
            rounds++;
            segs += left;
            int lost = 0;
            for (int i = 0; i < left; i++) lost += rng_unit(&r) < p;
            left = lost;
        }
        sum += rounds; sum2 += (double)rounds * rounds;
        le3 += rounds <= 3;
    }
    double m = sum / T, sd = sqrt((sum2 / T - m * m) / T);
    double er = arq_expected_rounds(N, p);
    CHECK(fabs(m - er) < 4 * sd, "E[R] MC %.4f theory %.4f", m, er);
    double c3 = arq_rounds_cdf(N, p, 3);
    CHECK(fabs((double)le3 / T - c3) < 4 * sqrt(c3 * (1 - c3) / T), "P(R<=3) %.4f vs %.4f",
          (double)le3 / T, c3);
    /* Total transmissions: each segment geometric, mean N/(1-p) */
    CHECK(fabs(segs / T - N / (1 - p)) < 0.5, "transmissions %.2f vs %.2f", segs / T, N / (1 - p));
}

int main(void)
{
    test_distributions();
    test_neighbors();
    test_roundtrip();
    test_order_invariance();
    test_random_fountain();
    test_andor();
    test_arq();
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
