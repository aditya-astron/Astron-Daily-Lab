/*
 * Astron Built this AP
 * Project 136 | Embedded firmware | COBS vs HDLC framing for a payload UART
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-30 IST
 *
 * Study: framing overhead on random and structured payloads against closed
 * forms, the per-frame length distribution that sets UART slot budgets,
 * and frame survival on a binary symmetric channel against the exact
 * expectation sum_i (1 - b)^(8 (W_i + 2)).
 */
#include "framing.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s_rng = 0x243F6A8885A308D3ull;
static uint64_t next64(uint64_t *s)
{
    /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double unif(void) { return (next64(&s_rng) >> 11) * 0x1.0p-53; }

/* iid bytes: 0x00 with probability p, otherwise uniform on 1..255 */
static void fill_iid(uint8_t *b, size_t n, double p)
{
    for (size_t i = 0; i < n; i++)
        b[i] = (unif() < p) ? 0 : (uint8_t)(1 + next64(&s_rng) % 255);
}

/*
 * COBS overhead rate for iid bytes, P(0) = p, q = 1 - p. Zeros cut the
 * input into runs K ~ Geom(p); a run of K non-zeros plus its zero costs
 * floor(K/254) extra bytes, and E floor(K/254) = sum_m q^(254 m), so per
 * input byte the overhead is p q^254 / (1 - q^254), tending to 1/254 as
 * p -> 0. HDLC escapes 0x7E and 0x7D: rate 2 q / 255.
 */
static double cobs_rate(double p)
{
    if (p == 0.0)
        return 1.0 / 254.0;
    double q254 = pow(1.0 - p, 254.0);
    return p * q254 / (1.0 - q254);
}

static int fails;

static void overhead_iid(void)
{
    const size_t N = (size_t)1 << 25;
    uint8_t *src = malloc(N), *dst = malloc(COBS_ENC_MAX(N) + HDLC_ENC_MAX(N));
    const double ps[] = {0.0, 1.0 / 256, 0.002, 0.01, 0.02};

    printf("1. Overhead per payload byte on long iid streams (2^25 bytes, no delimiter)\n");
    printf("   P(0x00)    COBS sim    COBS theory   ratio     HDLC sim    HDLC theory  ratio\n");
    for (int k = 0; k < 5; k++) {
        fill_iid(src, N, ps[k]);
        /* the first code byte is the fixed +1 every frame pays, not a rate */
        double c = ((double)cobs_encode(src, N, dst) - 1.0 - N) / N;
        double h = ((double)hdlc_stuff(src, N, dst) - N) / N;
        double ct = cobs_rate(ps[k]), ht = 2.0 * (1.0 - ps[k]) / 255.0;
        printf("   %-9.5f  %.4e  %.4e    %.4f    %.4e  %.4e   %.4f\n", ps[k], c, ct,
               c / ct, h, ht, h / ht);
        if (fabs(c / ct - 1.0) > 0.03 || fabs(h / ht - 1.0) > 0.03)
            fails++;
    }
    printf("   uniform random bytes are the P = 1/256 row: COBS 0.229 %%, HDLC 0.781 %%\n\n");
    free(src);
    free(dst);
}

/* Binomial pmf via lgamma */
static double binom_pmf(int n, int k, double p)
{
    return exp(lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0) + k * log(p) +
               (n - k) * log1p(-p));
}

static void frame_budget(void)
{
    const int n = 130; /* 128-byte telemetry payload + CRC-16 */
    const double p = 2.0 / 256;
    const double baud_bytes = 115200.0 / 10.0; /* 8N1 */

    printf("2. Wire length of a 128 B payload + CRC-16 (130 B) frame, uniform random data\n");
    printf("   COBS: always %d B (code + data + delimiter), any content, since 130 < 254\n", n + 2);
    double mean = n * p, tail = 1.0;
    int q99999 = -1;
    for (int k = 0; k <= n; k++) {
        tail -= binom_pmf(n, k, p);
        if (q99999 < 0 && tail < 1e-5) q99999 = k;
    }
    double p_gt1 = 1.0 - binom_pmf(n, 0, p) - binom_pmf(n, 1, p);
    printf("   HDLC: %d + Binomial(130, 2/256) B: mean %.3f, P(longer than COBS) %.4f,\n", n + 1,
           n + 1 + mean, p_gt1);
    printf("         1e-5 quantile %d B, worst case %d B (all 0x7E/0x7D)\n", n + 1 + q99999,
           2 * n + 1);
    printf("   at 115200 8N1 a fixed slot must budget %.2f ms (COBS) vs %.2f ms (HDLC worst)\n",
           1e3 * (n + 2) / baud_bytes, 1e3 * (2 * n + 1) / baud_bytes);
    printf("   guaranteed rate %.1f vs %.1f frames/s\n\n", baud_bytes / (n + 2),
           baud_bytes / (2 * n + 1));
}

static void overhead_structured(void)
{
    enum { N = 1024 };
    static uint8_t p[N], buf[2 * N + 8];
    const char *names[] = {"uniform random", "12-bit ADC, BE int16", "sparse housekeeping",
                           "all 0x7E", "ramp 1..255 (no zeros)", "all 0x00"};

    printf("3. Overhead on a 1024 B payload (encoded + 1 delimiter - 1024)\n");
    printf("   %-24s  COBS   HDLC\n", "payload");
    for (int c = 0; c < 6; c++) {
        for (int i = 0; i < N; i++) {
            switch (c) {
            case 0: p[i] = (uint8_t)next64(&s_rng); break;
            case 1: {
                int s = (int)lround(1800.0 * sin(2 * M_PI * (i / 2) / 37.0) + 30.0 * (unif() - 0.5));
                uint16_t w = (uint16_t)(2048 + s); /* offset binary 0..4095 */
                p[i] = (i & 1) ? (uint8_t)w : (uint8_t)(w >> 8);
                break;
            }
            case 2: p[i] = (unif() < 0.7) ? 0 : (uint8_t)next64(&s_rng); break;
            case 3: p[i] = 0x7E; break;
            case 4: p[i] = (uint8_t)(1 + i % 255); break;
            case 5: p[i] = 0; break;
            }
        }
        long co = (long)cobs_encode(p, N, buf) + 1 - N;
        long ho = (long)hdlc_stuff(p, N, buf) + 1 - N;
        printf("   %-24s  %4ld   %4ld\n", names[c], co, ho);
    }
    printf("   COBS bound for 1024 B: +%u code bytes; HDLC bound: +1024\n\n",
           (unsigned)(COBS_ENC_MAX(N) - N));
}

/* Payload for sequence number seq: 4-byte seq then seeded bytes. */
static void make_payload(uint32_t seq, uint8_t *p, size_t n)
{
    uint64_t s = 0xD1B54A32D192ED03ull ^ ((uint64_t)seq * 0x9E3779B97F4A7C15ull);
    p[0] = (uint8_t)(seq >> 24);
    p[1] = (uint8_t)(seq >> 16);
    p[2] = (uint8_t)(seq >> 8);
    p[3] = (uint8_t)seq;
    for (size_t i = 4; i < n; i++) p[i] = (uint8_t)next64(&s);
}

struct bsc {
    double b, log1mb;
    long long gap; /* bits until the next flip */
};

static long long draw_gap(struct bsc *c)
{
    return (long long)floor(log(1.0 - unif()) / c->log1mb);
}

static uint8_t channel(struct bsc *c, uint8_t x)
{
    uint8_t m = 0;
    int bit = 0;
    while (c->gap < 8 - bit) {
        bit += (int)c->gap;
        m |= (uint8_t)(1u << bit);
        bit++;
        c->gap = draw_gap(c);
    }
    c->gap -= 8 - bit;
    return x ^ m;
}

static void bsc_study(void)
{
    enum { PL = 128, NF = 300000 };
    const double bers[] = {1e-5, 1e-4, 1e-3, 3e-3};
    static uint8_t pay[PL], frame[PL + 2], wire[2 * (PL + 2) + 4], rxbuf[1024], exp_p[PL];

    printf("4. Frame survival on a binary symmetric channel (128 B payload, %d frames)\n", NF);
    printf("   BER     framing  delivered  expected    z      lost %%   CRC fails  undetected (fails/2^16)\n");
    for (int bi = 0; bi < 4; bi++) {
        for (int k = 0; k < 2; k++) {
            struct bsc ch = {bers[bi], log1p(-bers[bi]), 0};
            ch.gap = draw_gap(&ch);
            struct cobs_rx cr;
            struct hdlc_rx hr;
            cobs_rx_init(&cr, rxbuf, sizeof rxbuf);
            hdlc_rx_init(&hr, rxbuf, sizeof rxbuf);
            long ok = 0, undetected = 0, crc_fail = 0;
            double expect = 0.0, var = 0.0;
            const uint8_t delim = k ? 0x00 : 0x7E;

            for (long f = -1; f < NF; f++) {
                size_t wl;
                if (f < 0) { /* leading delimiter */
                    wire[0] = delim;
                    wl = 1;
                } else {
                    make_payload((uint32_t)f, pay, PL);
                    memcpy(frame, pay, PL);
                    uint16_t c = crc16_ccitt(pay, PL);
                    frame[PL] = (uint8_t)(c >> 8);
                    frame[PL + 1] = (uint8_t)c;
                    wl = k ? cobs_encode(frame, PL + 2, wire) : hdlc_stuff(frame, PL + 2, wire);
                    wire[wl++] = delim;
                    /* the frame's own bytes, its delimiter and the one before it */
                    double ps = exp(8.0 * (double)(wl + 1) * ch.log1mb);
                    expect += ps;
                    var += ps * (1.0 - ps);
                }
                for (size_t i = 0; i < wl; i++) {
                    uint8_t y = channel(&ch, wire[i]);
                    enum rx_event ev = k ? cobs_rx_push(&cr, y) : hdlc_rx_push(&hr, y);
                    size_t fl = k ? cr.frame_len : hr.frame_len;
                    if (ev != RX_FRAME || fl < 2)
                        continue;
                    if (crc16_ccitt(rxbuf, fl) != 0) {
                        crc_fail++;
                        continue;
                    }
                    uint32_t seq = ((uint32_t)rxbuf[0] << 24) | ((uint32_t)rxbuf[1] << 16) |
                                   ((uint32_t)rxbuf[2] << 8) | rxbuf[3];
                    if (fl == PL + 2 && seq < NF) {
                        make_payload(seq, exp_p, PL);
                        if (memcmp(exp_p, rxbuf, PL) == 0) {
                            ok++;
                            continue;
                        }
                    }
                    undetected++;
                }
            }
            if (fabs(ok - expect) > 4.0 * sqrt(var) || undetected > 3.0 * crc_fail / 65536.0 + 3.0)
                fails++;
            printf("   %-7.0e %-7s  %9ld  %10.1f  %+5.2f  %7.3f   %9ld  %ld (%.2f)\n", bers[bi],
                   k ? "COBS" : "HDLC", ok, expect, (ok - expect) / sqrt(var),
                   100.0 * (NF - ok) / NF, crc_fail, undetected, crc_fail / 65536.0);
        }
    }
    printf("   CRC-16/CCITT has Hamming distance 4 at this length, so only >= 4-bit errors and\n"
           "   framing slips (splits, merges, escape shifts) can pass; fails/2^16 is the rate for\n"
           "   random garbage, an overestimate when most failures are 1-3 bit errors\n");
}

int main(int argc, char **argv)
{
    if (argc > 1) /* optional seed for repeat runs */
        s_rng ^= strtoull(argv[1], NULL, 0) * 0x9E3779B97F4A7C15ull;
    overhead_iid();
    frame_budget();
    overhead_structured();
    bsc_study();
    if (fails) {
        printf("\n%d result(s) outside tolerance\n", fails);
        return 1;
    }
    printf("\nall results within tolerance of theory\n");
    return 0;
}
