/*
 * Astron Built this AP
 * Project 132 | Telemetry and error correction | LT fountain codes vs deferred-NAK ARQ for deep-space file delivery
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-28 IST
 */
#include "lt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ======================================================================== */
/* PRNG                                                                     */
/* ======================================================================== */

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void rng_seed(rng_t *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

uint64_t rng_next(rng_t *r)
{
    uint64_t *s = r->s;
    uint64_t out = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;    s[3] = rotl(s[3], 45);
    return out;
}

double rng_unit(rng_t *r) { return (double)(rng_next(r) >> 11) * 0x1.0p-53; }

/* Lemire's multiply-shift on the top 32 bits: bias below n / 2^32, which
 * is under 2e-5 for the block sizes used here and far below MC noise. */
uint32_t rng_below(rng_t *r, uint32_t n)
{
    return (uint32_t)(((rng_next(r) >> 32) * (uint64_t)n) >> 32);
}

/* ======================================================================== */
/* Degree distributions                                                     */
/* ======================================================================== */

static int degdist_alloc(degdist_t *dd, uint32_t k)
{
    memset(dd, 0, sizeof *dd);
    dd->k = k;
    dd->pmf = calloc(k + 1, sizeof(double));
    dd->cdf = calloc(k + 1, sizeof(double));
    return (dd->pmf && dd->cdf) ? 0 : -1;
}

static void degdist_finish(degdist_t *dd)
{
    double s = 0.0;
    for (uint32_t d = 0; d <= dd->k; d++) { s += dd->pmf[d]; dd->cdf[d] = s; }
    dd->cdf[dd->k] = 1.0;   /* absorb rounding so sampling always terminates */
}

/* Arbitrary short distribution w[1..maxd] (normalised here). */
int degdist_custom(degdist_t *dd, uint32_t k, const double *w, uint32_t maxd)
{
    if (maxd < 1 || maxd > k || degdist_alloc(dd, k)) return -1;
    double s = 0.0;
    for (uint32_t d = 1; d <= maxd; d++) s += w[d];
    for (uint32_t d = 1; d <= maxd; d++) dd->pmf[d] = w[d] / s;
    dd->beta = 1.0;
    degdist_finish(dd);
    return 0;
}

/* Ideal soliton rho(1) = 1/k, rho(d) = 1/(d(d-1)) for 2 <= d <= k. */
int degdist_ideal_soliton(degdist_t *dd, uint32_t k)
{
    if (k < 1 || degdist_alloc(dd, k)) return -1;
    dd->pmf[1] = 1.0 / k;
    for (uint32_t d = 2; d <= k; d++) dd->pmf[d] = 1.0 / ((double)d * (d - 1));
    dd->beta = 1.0;
    degdist_finish(dd);
    return 0;
}

/* Robust soliton (Luby 2002): mu = (rho + tau) / beta with
 *   R = c ln(k/delta) sqrt(k),  spike s = floor(k/R)
 *   tau(d) = R/(d k) for d < s,  tau(s) = R ln(R/delta)/k,  0 above.
 * The tau terms keep the expected ripple near R through the whole decode. */
int degdist_robust_soliton(degdist_t *dd, uint32_t k, double c, double delta)
{
    if (k < 2 || c <= 0 || delta <= 0 || delta >= 1) return -1;
    double R = c * log(k / delta) * sqrt((double)k);
    uint32_t s = (uint32_t)floor(k / R);
    if (s < 1) s = 1;
    if (s > k) s = k;
    if (degdist_alloc(dd, k)) return -1;
    dd->R = R;
    dd->spike = s;
    dd->pmf[1] = 1.0 / k;
    for (uint32_t d = 2; d <= k; d++) dd->pmf[d] = 1.0 / ((double)d * (d - 1));
    for (uint32_t d = 1; d < s; d++) dd->pmf[d] += R / ((double)d * k);
    dd->pmf[s] += R * log(R / delta) / k;
    double beta = 0.0;
    for (uint32_t d = 1; d <= k; d++) beta += dd->pmf[d];
    for (uint32_t d = 1; d <= k; d++) dd->pmf[d] /= beta;
    dd->beta = beta;
    degdist_finish(dd);
    return 0;
}

void degdist_free(degdist_t *dd)
{
    free(dd->pmf); free(dd->cdf);
    dd->pmf = dd->cdf = NULL;
}

double degdist_mean(const degdist_t *dd)
{
    double m = 0.0;
    for (uint32_t d = 1; d <= dd->k; d++) m += d * dd->pmf[d];
    return m;
}

double degdist_dpoly(const degdist_t *dd, double x)
{
    /* sum_{d>=1} d p_d x^(d-1). The tail past D is below x^D Omega'(1),
     * so stop once x^D is negligible; for x = 1 this sums every term. */
    double acc = 0.0, pw = 1.0;
    for (uint32_t d = 1; d <= dd->k; d++) {
        acc += d * dd->pmf[d] * pw;
        pw *= x;
        if (pw < 1e-18 * acc / dd->k) break;
    }
    return acc;
}

uint32_t degdist_sample(const degdist_t *dd, rng_t *r)
{
    double u = rng_unit(r);
    uint32_t lo = 1, hi = dd->k;           /* smallest d with cdf[d] > u */
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (dd->cdf[mid] > u) hi = mid; else lo = mid + 1;
    }
    return lo;
}

/* ======================================================================== */
/* Encoder                                                                  */
/* ======================================================================== */

uint32_t lt_neighbors(const degdist_t *dd, uint64_t block_seed, uint32_t esi,
                      uint32_t *out, uint8_t *mark)
{
    rng_t r;
    rng_seed(&r, block_seed ^ (0xD1B54A32D192ED03ULL * ((uint64_t)esi + 1)));
    uint32_t k = dd->k;
    uint32_t d = degdist_sample(dd, &r);
    /* Floyd's sampling: d distinct indices in O(d) without a shuffle. */
    uint32_t n = 0;
    for (uint32_t j = k - d; j < k; j++) {
        uint32_t t = rng_below(&r, j + 1);
        if (mark[t]) t = j;
        mark[t] = 1;
        out[n++] = t;
    }
    for (uint32_t i = 0; i < n; i++) mark[out[i]] = 0;
    return n;
}

static inline void xor_bytes(uint8_t *dst, const uint8_t *src, size_t len)
{
    for (size_t i = 0; i < len; i++) dst[i] ^= src[i];
}

void lt_encode_symbol(const uint8_t *src, size_t len, const uint32_t *nb,
                      uint32_t deg, uint8_t *dst)
{
    memset(dst, 0, len);
    for (uint32_t i = 0; i < deg; i++) xor_bytes(dst, src + (size_t)nb[i] * len, len);
}

/* ======================================================================== */
/* Peeling decoder                                                          */
/* ======================================================================== */

static int grow(void **ptr, uint32_t *cap, uint32_t need, size_t elem)
{
    if (need <= *cap) return 0;
    uint32_t nc = *cap ? *cap : 64;
    while (nc < need) nc *= 2;
    void *q = realloc(*ptr, (size_t)nc * elem);
    if (!q) return -1;
    *ptr = q;
    *cap = nc;
    return 0;
}

int peel_init(peel_t *p, uint32_t k, size_t len)
{
    memset(p, 0, sizeof *p);
    p->k = k;
    p->len = len;
    p->known = calloc(k, 1);
    p->head = malloc((size_t)k * sizeof(uint32_t));
    p->data = len ? calloc((size_t)k, len) : NULL;
    if (!p->known || !p->head || (len && !p->data)) return -1;
    for (uint32_t i = 0; i < k; i++) p->head[i] = UINT32_MAX;
    return 0;
}

void peel_free(peel_t *p)
{
    free(p->known); free(p->data); free(p->deg); free(p->idxor); free(p->pay);
    free(p->head); free(p->e_sym); free(p->e_next); free(p->ripple);
    memset(p, 0, sizeof *p);
}

static void ripple_push(peel_t *p, uint32_t s)
{
    if (grow((void **)&p->ripple, &p->cap_rip, p->n_rip + 1, sizeof(uint32_t))) abort();
    p->ripple[p->n_rip++] = s;
}

/* Recover input i from symbol s, then subtract it from every held symbol
 * that contains it. Symbols that drop to degree 1 join the ripple. */
static void recover(peel_t *p, uint32_t i, uint32_t s)
{
    p->known[i] = 1;
    p->n_known++;
    if (p->len) {
        memcpy(p->data + (size_t)i * p->len, p->pay + (size_t)s * p->len, p->len);
    }
    for (uint32_t e = p->head[i]; e != UINT32_MAX; e = p->e_next[e]) {
        uint32_t t = p->e_sym[e];
        if (t == s || p->deg[t] == 0) continue;
        p->deg[t]--;
        p->idxor[t] ^= i;
        if (p->len)
            xor_bytes(p->pay + (size_t)t * p->len, p->data + (size_t)i * p->len, p->len);
        p->xor_ops++;
        if (p->deg[t] == 1) ripple_push(p, t);
    }
    p->deg[s] = 0;
    p->head[i] = UINT32_MAX;
}

uint32_t peel_add(peel_t *p, const uint32_t *nb, uint32_t deg, const uint8_t *payload)
{
    if (p->n_known == p->k) return p->k;
    uint32_t s = p->n_sym;
    if (s + 1 > p->cap_sym) {
        uint32_t cap = p->cap_sym;
        if (grow((void **)&p->deg, &cap, s + 1, sizeof(uint32_t))) abort();
        void *q = realloc(p->idxor, (size_t)cap * sizeof(uint32_t));
        if (!q) abort();
        p->idxor = q;
        if (p->len) {
            if (!(q = realloc(p->pay, (size_t)cap * p->len))) abort();
            p->pay = q;
        }
        p->cap_sym = cap;
    }
    if (p->len) memcpy(p->pay + (size_t)s * p->len, payload, p->len);
    p->n_sym++;

    uint32_t dleft = 0, x = 0;
    for (uint32_t j = 0; j < deg; j++) {
        uint32_t i = nb[j];
        if (p->known[i]) {
            if (p->len)
                xor_bytes(p->pay + (size_t)s * p->len, p->data + (size_t)i * p->len, p->len);
            p->xor_ops++;
        } else {
            dleft++;
            x ^= i;
        }
    }
    p->deg[s] = dleft;
    p->idxor[s] = x;
    if (dleft == 0) return p->n_known;          /* redundant symbol */
    if (dleft == 1) {
        ripple_push(p, s);
    } else {
        if (p->n_edge + dleft > p->cap_edge) {
            uint32_t cap = p->cap_edge;
            if (grow((void **)&p->e_sym, &cap, p->n_edge + dleft, sizeof(uint32_t))) abort();
            void *q = realloc(p->e_next, (size_t)cap * sizeof(uint32_t));
            if (!q) abort();
            p->e_next = q;
            p->cap_edge = cap;
        }
        for (uint32_t j = 0; j < deg; j++) {
            uint32_t i = nb[j];
            if (p->known[i]) continue;
            p->e_sym[p->n_edge] = s;
            p->e_next[p->n_edge] = p->head[i];
            p->head[i] = p->n_edge++;
        }
    }
    while (p->n_rip > 0) {
        uint32_t t = p->ripple[--p->n_rip];
        if (p->deg[t] != 1) continue;           /* already resolved */
        uint32_t i = p->idxor[t];
        if (p->known[i]) { p->deg[t] = 0; continue; }
        recover(p, i, t);
    }
    return p->n_known;
}

/* ======================================================================== */
/* GF(2) maximum-likelihood decoder                                         */
/* ======================================================================== */

int gf2_init(gf2_t *g, uint32_t k, size_t len)
{
    memset(g, 0, sizeof *g);
    g->k = k;
    g->words = (k + 63) / 64;
    g->len = len;
    g->rows = calloc((size_t)k * g->words, sizeof(uint64_t));
    g->has = calloc(k, 1);
    g->tmp = calloc(g->words, sizeof(uint64_t));
    g->pay = len ? calloc(k, len) : NULL;
    g->tmp_pay = len ? calloc(1, len) : NULL;
    return (g->rows && g->has && g->tmp && (!len || (g->pay && g->tmp_pay))) ? 0 : -1;
}

void gf2_free(gf2_t *g)
{
    free(g->rows); free(g->has); free(g->tmp); free(g->pay); free(g->tmp_pay);
    memset(g, 0, sizeof *g);
}

/* Reduce the incoming row against stored pivots, lowest column first.
 * Each stored row with pivot c has no bits below c, so one left-to-right
 * pass leaves the row either zero or with a fresh pivot. */
uint32_t gf2_add_row(gf2_t *g, const uint64_t *row, const uint8_t *payload)
{
    uint32_t W = g->words;
    memcpy(g->tmp, row, W * sizeof(uint64_t));
    if (g->len) memcpy(g->tmp_pay, payload, g->len);
    for (uint32_t w = 0; w < W; w++) {
        while (g->tmp[w]) {
            uint32_t c = w * 64 + (uint32_t)__builtin_ctzll(g->tmp[w]);
            if (!g->has[c]) {
                memcpy(g->rows + (size_t)c * W, g->tmp, W * sizeof(uint64_t));
                if (g->len) memcpy(g->pay + (size_t)c * g->len, g->tmp_pay, g->len);
                g->has[c] = 1;
                return ++g->rank;
            }
            const uint64_t *pr = g->rows + (size_t)c * W;
            for (uint32_t v = w; v < W; v++) g->tmp[v] ^= pr[v];
            if (g->len) xor_bytes(g->tmp_pay, g->pay + (size_t)c * g->len, g->len);
        }
    }
    return g->rank;
}

uint32_t gf2_add(gf2_t *g, const uint32_t *nb, uint32_t deg, const uint8_t *payload)
{
    uint64_t *row = calloc(g->words, sizeof(uint64_t));
    if (!row) abort();
    for (uint32_t j = 0; j < deg; j++) row[nb[j] / 64] ^= 1ULL << (nb[j] % 64);
    uint32_t r = gf2_add_row(g, row, payload);
    free(row);
    return r;
}

int gf2_solve(gf2_t *g, uint8_t *out)
{
    if (g->rank < g->k) return -1;
    uint32_t W = g->words;
    /* Highest pivot first: row c only has bits >= c, and every row above c
     * is already the unit vector, so clearing the bits above c finishes it. */
    for (uint32_t c = g->k; c-- > 0;) {
        uint64_t *rc = g->rows + (size_t)c * W;
        for (uint32_t w = c / 64; w < W; w++) {
            uint64_t bits = rc[w];
            if (w == c / 64) bits &= ~((2ULL << (c % 64)) - 1);  /* bits above c */
            while (bits) {
                uint32_t j = w * 64 + (uint32_t)__builtin_ctzll(bits);
                bits &= bits - 1;
                rc[w] ^= 1ULL << (j % 64);
                if (g->len) xor_bytes(g->pay + (size_t)c * g->len, g->pay + (size_t)j * g->len, g->len);
            }
        }
        if (g->len) memcpy(out + (size_t)c * g->len, g->pay + (size_t)c * g->len, g->len);
    }
    return 0;
}

/* ======================================================================== */
/* Analytic models                                                          */
/* ======================================================================== */

static double andor_gap(const degdist_t *dd, double eps, double y)
{
    return exp(-(1.0 + eps) * degdist_dpoly(dd, 1.0 - y)) - y;
}

/* Iterating y <- exp(-(1+eps) Omega'(1-y)) from y = 1 converges to the
 * largest fixed point, but takes ~1/sqrt(distance) steps near threshold.
 * Locate the same root directly: scan down from y = 1 (where the gap is
 * negative) for the first sign change, then bisect. */
double andor_unrecovered(const degdist_t *dd, double eps)
{
    /* grid: 1 - i/1000 down to 1e-3, then 300 log steps down to 1e-16 */
    double yprev = 1.0;
    for (int i = 1; i <= 1300; i++) {
        double y = i <= 1000 ? 1.0 - i * 1e-3 : pow(10.0, -3.0 - (i - 1000) * (13.0 / 300.0));
        if (i == 1000) y = 1e-3;
        if (andor_gap(dd, eps, y) >= 0.0) {
            double lo = y, hi = yprev;        /* gap(lo) >= 0 > gap(hi) */
            for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; it++) {
                double mid = 0.5 * (lo + hi);
                if (andor_gap(dd, eps, mid) >= 0.0) lo = mid; else hi = mid;
            }
            return 0.5 * (lo + hi);
        }
        yprev = y;
    }
    return 0.0;
}

/* Smallest reception overhead eps at which the tree predicts the decoder
 * runs to completion (largest fixed point below y_done). */
double andor_threshold(const degdist_t *dd, double y_done)
{
    double lo = -0.5, hi = 2.0;
    for (int it = 0; it < 40; it++) {
        double mid = 0.5 * (lo + hi);
        if (andor_unrecovered(dd, mid) < y_done) hi = mid; else lo = mid;
    }
    return hi;
}

/* Rank-k probability of a k x n uniform binary matrix (n >= k):
 *   prod_{i=0}^{k-1} (1 - 2^(i - n)). */
double random_fountain_success(uint32_t k, uint32_t n)
{
    if (n < k) return 0.0;
    double lp = 0.0;
    for (uint32_t i = 0; i < k; i++) lp += log1p(-ldexp(1.0, (int)i - (int)n));
    return exp(lp);
}

double arq_rounds_cdf(double N, double p, int r)
{
    if (r <= 0) return 0.0;
    return exp(N * log1p(-pow(p, r)));
}

/* E[R] = sum_{r>=0} P(R > r) = sum_{r>=0} 1 - (1 - p^r)^N. */
double arq_expected_rounds(double N, double p)
{
    double e = 1.0;
    for (int r = 1; r < 10000; r++) {
        double t = -expm1(N * log1p(-pow(p, r)));
        e += t;
        if (t < 1e-17) break;
    }
    return e;
}
