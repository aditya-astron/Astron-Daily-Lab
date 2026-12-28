/*
 * Astron Built this AP
 * Project 132 | Telemetry and error correction | LT fountain codes vs deferred-NAK ARQ for deep-space file delivery
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-28 IST
 *
 * LT (Luby Transform) erasure code: robust soliton degree distribution,
 * encoder driven by a per-symbol seed, incremental peeling decoder, GF(2)
 * maximum-likelihood decoder, and the analytic models used to check them.
 */
#ifndef LT_H
#define LT_H

#include <stddef.h>
#include <stdint.h>

/* ---- PRNG: xoshiro256** seeded through splitmix64 ---------------------- */
typedef struct { uint64_t s[4]; } rng_t;

void     rng_seed(rng_t *r, uint64_t seed);
uint64_t rng_next(rng_t *r);
double   rng_unit(rng_t *r);                 /* [0, 1), 53 bits */
uint32_t rng_below(rng_t *r, uint32_t n);    /* [0, n) */

/* ---- Degree distribution ------------------------------------------------ */
typedef struct {
    uint32_t k;
    double  *pmf;      /* pmf[d], d = 0..k (pmf[0] = 0) */
    double  *cdf;      /* cdf[d] = P(D <= d) */
    double   beta;     /* robust soliton normaliser; 1 for other dists */
    double   R;        /* c ln(k/delta) sqrt(k) */
    uint32_t spike;    /* k/R rounded down, the tau spike position */
} degdist_t;

int    degdist_robust_soliton(degdist_t *dd, uint32_t k, double c, double delta);
int    degdist_ideal_soliton(degdist_t *dd, uint32_t k);
int    degdist_custom(degdist_t *dd, uint32_t k, const double *w, uint32_t maxd);
void   degdist_free(degdist_t *dd);
double degdist_mean(const degdist_t *dd);
/* Omega'(x) = sum_d d pmf[d] x^(d-1) */
double degdist_dpoly(const degdist_t *dd, double x);
uint32_t degdist_sample(const degdist_t *dd, rng_t *r);

/* ---- Encoder ------------------------------------------------------------ */
/* Neighbours of encoded symbol `esi` for a block keyed by `block_seed`.
 * Both ends call this, so only the ESI travels with the symbol.
 * `mark` is scratch of k bytes, all zero on entry and on return. */
uint32_t lt_neighbors(const degdist_t *dd, uint64_t block_seed, uint32_t esi,
                      uint32_t *out, uint8_t *mark);

/* XOR of the neighbours' payloads into `dst` (len bytes). */
void lt_encode_symbol(const uint8_t *src, size_t len, const uint32_t *nb,
                      uint32_t deg, uint8_t *dst);

/* ---- Peeling (belief-propagation) decoder ------------------------------- */
typedef struct {
    uint32_t  k;
    size_t    len;          /* payload bytes per symbol; 0 = structure only */
    uint8_t  *known;        /* k flags */
    uint8_t  *data;         /* k * len recovered payloads */
    uint32_t  n_known;
    /* encoded symbols held for later */
    uint32_t  n_sym, cap_sym;
    uint32_t *deg;          /* unknown neighbours left */
    uint32_t *idxor;        /* XOR of unknown neighbour indices */
    uint8_t  *pay;          /* n_sym * len */
    /* input -> symbol adjacency as linked edge lists */
    uint32_t *head;         /* k, UINT32_MAX = empty */
    uint32_t  n_edge, cap_edge;
    uint32_t *e_sym, *e_next;
    /* ripple: symbols whose unknown degree is 1 */
    uint32_t *ripple;
    uint32_t  n_rip, cap_rip;
    uint64_t  xor_ops;      /* edge eliminations = symbol XORs when len > 0 */
} peel_t;

int  peel_init(peel_t *p, uint32_t k, size_t len);
void peel_free(peel_t *p);
/* Add one received symbol. Returns the number of inputs known afterwards. */
uint32_t peel_add(peel_t *p, const uint32_t *nb, uint32_t deg,
                  const uint8_t *payload);

/* ---- GF(2) maximum-likelihood decoder ----------------------------------- */
typedef struct {
    uint32_t  k, words;
    size_t    len;
    uint64_t *rows;         /* k rows, indexed by pivot column */
    uint8_t  *pay;          /* k * len */
    uint8_t  *has;          /* pivot present */
    uint32_t  rank;
    uint64_t *tmp;
    uint8_t  *tmp_pay;
} gf2_t;

int  gf2_init(gf2_t *g, uint32_t k, size_t len);
void gf2_free(gf2_t *g);
/* Add an equation given as a neighbour list. Returns the rank afterwards. */
uint32_t gf2_add(gf2_t *g, const uint32_t *nb, uint32_t deg,
                 const uint8_t *payload);
/* Add an equation given as a dense bit row (words uint64s). */
uint32_t gf2_add_row(gf2_t *g, const uint64_t *row, const uint8_t *payload);
/* Back-substitute once rank == k; writes k * len bytes. */
int gf2_solve(gf2_t *g, uint8_t *out);

/* ---- Analytic models ---------------------------------------------------- */
/* And-or tree fixed point: unrecovered input fraction y solving
 * y = exp(-(1 + eps) Omega'(1 - y)): the largest root, which is where
 * iteration from y = 1 ends up. */
double andor_unrecovered(const degdist_t *dd, double eps);
/* Smallest eps whose fixed point falls below y_done. */
double andor_threshold(const degdist_t *dd, double y_done);

/* P(a random k x n binary matrix, entries Bernoulli(1/2), has rank k). */
double random_fountain_success(uint32_t k, uint32_t n);

/* Deferred-NAK ARQ over an iid erasure channel: expected number of
 * transmission rounds for N segments with loss probability p. */
double arq_expected_rounds(double N, double p);
/* P(rounds <= r) */
double arq_rounds_cdf(double N, double p, int r);

#endif
