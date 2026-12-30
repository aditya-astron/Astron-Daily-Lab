/*
 * Astron Built this AP
 * Project 136 | Embedded firmware | COBS vs HDLC framing for a payload UART
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-30 IST
 *
 * Unit tests: CRC check value, the published COBS vectors, round trips and
 * the worst-case length bound, streaming receivers vs block decoding,
 * overflow handling, garbage fuzzing and single-bit-error containment.
 */
#include "framing.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);     \
            printf(__VA_ARGS__);                            \
            printf("\n");                                   \
        }                                                   \
    } while (0)

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

/* Random bytes where 0x00 appears with probability pz. */
static void fill(uint8_t *p, size_t n, double pz)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (rnd() / 4294967296.0 < pz) ? 0 : (uint8_t)(1 + rnd() % 255);
}

static void test_crc(void)
{
    const uint8_t s[] = "123456789";
    CHECK(crc16_ccitt(s, 9) == 0x29B1, "crc check value %04X", crc16_ccitt(s, 9));
    uint8_t f[11];
    memcpy(f, s, 9);
    uint16_t c = crc16_ccitt(s, 9);
    f[9] = (uint8_t)(c >> 8);
    f[10] = (uint8_t)c;
    CHECK(crc16_ccitt(f, 11) == 0, "crc residue not zero");
}

static void vec(const uint8_t *in, size_t n, const uint8_t *exp, size_t m, const char *name)
{
    uint8_t enc[600], dec[600];
    size_t e = cobs_encode(in, n, enc);
    CHECK(e == m && memcmp(enc, exp, m) == 0, "vector %s encode (len %zu vs %zu)", name, e, m);
    size_t d = cobs_decode(exp, m, dec, sizeof dec);
    CHECK(d == n && memcmp(dec, in, n) == 0, "vector %s decode", name);
}

static void test_vectors(void)
{
    uint8_t in[300] = {0}, ex[300];
    vec(in, 0, (const uint8_t[]){0x01}, 1, "empty");
    vec((const uint8_t[]){0x00}, 1, (const uint8_t[]){0x01, 0x01}, 2, "00");
    vec((const uint8_t[]){0x00, 0x00}, 2, (const uint8_t[]){0x01, 0x01, 0x01}, 3, "00 00");
    vec((const uint8_t[]){0x00, 0x11, 0x00}, 3, (const uint8_t[]){0x01, 0x02, 0x11, 0x01}, 4, "00 11 00");
    vec((const uint8_t[]){0x11, 0x22, 0x00, 0x33}, 4,
        (const uint8_t[]){0x03, 0x11, 0x22, 0x02, 0x33}, 5, "11 22 00 33");
    vec((const uint8_t[]){0x11, 0x22, 0x33, 0x44}, 4,
        (const uint8_t[]){0x05, 0x11, 0x22, 0x33, 0x44}, 5, "11 22 33 44");
    vec((const uint8_t[]){0x11, 0x00, 0x00, 0x00}, 4,
        (const uint8_t[]){0x02, 0x11, 0x01, 0x01, 0x01}, 5, "11 00 00 00");

    /* 01..FE -> FF 01..FE */
    for (int i = 0; i < 254; i++) in[i] = (uint8_t)(i + 1);
    ex[0] = 0xFF;
    memcpy(ex + 1, in, 254);
    vec(in, 254, ex, 255, "01..FE");

    /* 00 01..FE -> 01 FF 01..FE */
    in[0] = 0;
    for (int i = 0; i < 254; i++) in[i + 1] = (uint8_t)(i + 1);
    ex[0] = 0x01;
    ex[1] = 0xFF;
    memcpy(ex + 2, in + 1, 254);
    vec(in, 255, ex, 256, "00 01..FE");

    /* 01..FF -> FF 01..FE 02 FF */
    for (int i = 0; i < 255; i++) in[i] = (uint8_t)(i + 1);
    ex[0] = 0xFF;
    memcpy(ex + 1, in, 254);
    ex[255] = 0x02;
    ex[256] = 0xFF;
    vec(in, 255, ex, 257, "01..FF");

    /* 02..FF 00 -> FF 02..FF 01 01 */
    for (int i = 0; i < 254; i++) in[i] = (uint8_t)(i + 2);
    in[254] = 0;
    ex[0] = 0xFF;
    memcpy(ex + 1, in, 254);
    ex[255] = 0x01;
    ex[256] = 0x01;
    vec(in, 255, ex, 257, "02..FF 00");

    /* 03..FF 00 01 -> FE 03..FF 02 01 */
    for (int i = 0; i < 253; i++) in[i] = (uint8_t)(i + 3);
    in[253] = 0;
    in[254] = 1;
    ex[0] = 0xFE;
    memcpy(ex + 1, in, 253);
    ex[254] = 0x02;
    ex[255] = 0x01;
    vec(in, 255, ex, 256, "03..FF 00 01");
}

static void test_roundtrip_and_bound(void)
{
    enum { NMAX = 2100 };
    static uint8_t src[NMAX], enc[COBS_ENC_MAX(NMAX)], dec[NMAX], st[HDLC_ENC_MAX(NMAX)];
    const double pz[] = {0.0, 1.0 / 256, 0.05, 0.5, 1.0};

    for (size_t n = 0; n <= NMAX; n++) {
        /* all non-zero input reaches the bound exactly */
        for (size_t i = 0; i < n; i++) src[i] = (uint8_t)(1 + i % 255);
        size_t e = cobs_encode(src, n, enc);
        CHECK(e == COBS_ENC_MAX(n), "bound not tight at n=%zu (%zu vs %zu)", n, e,
              (size_t)COBS_ENC_MAX(n));
        for (int k = 0; k < 5; k++) {
            fill(src, n, pz[k]);
            e = cobs_encode(src, n, enc);
            CHECK(e <= COBS_ENC_MAX(n), "bound exceeded n=%zu", n);
            CHECK(memchr(enc, 0, e) == NULL, "zero in COBS output n=%zu", n);
            size_t d = cobs_decode(enc, e, dec, n);
            CHECK(d == n && memcmp(dec, src, n) == 0, "COBS round trip n=%zu pz=%g", n, pz[k]);
            size_t s = hdlc_stuff(src, n, st);
            CHECK(s <= HDLC_ENC_MAX(n) && memchr(st, 0x7E, s) == NULL, "HDLC stuff n=%zu", n);
        }
    }
    /* malformed input */
    CHECK(cobs_decode((const uint8_t[]){0x05, 0x11, 0x22}, 3, dec, 10) == (size_t)-1,
          "short block accepted");
    CHECK(cobs_decode((const uint8_t[]){0x03, 0x11, 0x00}, 3, dec, 10) == (size_t)-1,
          "embedded zero accepted");
    CHECK(cobs_decode((const uint8_t[]){0x05, 0x11, 0x22, 0x33, 0x44}, 5, dec, 3) == (size_t)-1,
          "capacity overrun accepted");
}

/* Frame = payload || CRC16 (big-endian), COBS-encoded, 0x00 terminated. */
static size_t wire_cobs(const uint8_t *p, size_t n, uint8_t *w)
{
    uint8_t tmp[4096];
    memcpy(tmp, p, n);
    uint16_t c = crc16_ccitt(p, n);
    tmp[n] = (uint8_t)(c >> 8);
    tmp[n + 1] = (uint8_t)c;
    size_t e = cobs_encode(tmp, n + 2, w);
    w[e] = 0x00;
    return e + 1;
}

static size_t wire_hdlc(const uint8_t *p, size_t n, uint8_t *w)
{
    uint8_t tmp[4096];
    memcpy(tmp, p, n);
    uint16_t c = crc16_ccitt(p, n);
    tmp[n] = (uint8_t)(c >> 8);
    tmp[n + 1] = (uint8_t)c;
    size_t e = hdlc_stuff(tmp, n + 2, w);
    w[e] = 0x7E;
    return e + 1;
}

struct rx_log {
    int n_ok, n_bad;
    size_t len[64];
    uint8_t data[64][1100];
};

static void run_rx(int cobs, const uint8_t *s, size_t n, size_t cap, struct rx_log *log)
{
    static uint8_t buf[4096];
    struct cobs_rx cr;
    struct hdlc_rx hr;
    cobs_rx_init(&cr, buf, cap);
    hdlc_rx_init(&hr, buf, cap);
    memset(log, 0, sizeof *log);
    for (size_t i = 0; i < n; i++) {
        enum rx_event ev = cobs ? cobs_rx_push(&cr, s[i]) : hdlc_rx_push(&hr, s[i]);
        size_t fl = cobs ? cr.frame_len : hr.frame_len;
        if (ev == RX_FRAME && fl >= 2 && crc16_ccitt(buf, fl) == 0 && log->n_ok < 64) {
            log->len[log->n_ok] = fl - 2;
            memcpy(log->data[log->n_ok], buf, fl - 2);
            log->n_ok++;
        } else if (ev == RX_FRAME || ev == RX_ERROR) {
            log->n_bad++;
        }
    }
}

static void test_streaming(void)
{
    enum { NF = 12 };
    static uint8_t pay[NF][1024], stream[2][40000];
    static struct rx_log log;
    size_t plen[NF], sl[2] = {0, 0};

    for (int f = 0; f < NF; f++) {
        plen[f] = (f == 0) ? 0 : (size_t)(rnd() % 1000);
        fill(pay[f], plen[f], (f % 3 == 0) ? 0.3 : 1.0 / 256);
        if (f == 5) /* a frame full of flag and escape bytes */
            for (size_t i = 0; i < plen[f]; i++) pay[f][i] = (i & 1) ? 0x7E : 0x7D;
    }
    for (int k = 0; k < 2; k++) {
        stream[k][sl[k]++] = k ? 0x00 : 0x7E;
        stream[k][sl[k]++] = k ? 0x00 : 0x7E; /* idle fill */
        for (int f = 0; f < NF; f++) {
            sl[k] += k ? wire_cobs(pay[f], plen[f], stream[k] + sl[k])
                       : wire_hdlc(pay[f], plen[f], stream[k] + sl[k]);
        }
        run_rx(k, stream[k], sl[k], 2048, &log);
        CHECK(log.n_ok == NF && log.n_bad == 0, "%s stream: %d ok %d bad", k ? "COBS" : "HDLC",
              log.n_ok, log.n_bad);
        for (int f = 0; f < log.n_ok && f < NF; f++)
            CHECK(log.len[f] == plen[f] && memcmp(log.data[f], pay[f], plen[f]) == 0,
                  "%s frame %d mismatch", k ? "COBS" : "HDLC", f);
    }
    /* frames 5 and 7 overflow a 600-byte buffer if long; others must survive */
    for (int k = 0; k < 2; k++) {
        int expect = 0;
        for (int f = 0; f < NF; f++) expect += (plen[f] + 2 <= 600);
        run_rx(k, stream[k], sl[k], 600, &log);
        CHECK(log.n_ok == expect && log.n_bad == NF - expect, "%s overflow: %d ok of %d",
              k ? "COBS" : "HDLC", log.n_ok, expect);
    }
}

static void test_fuzz(void)
{
    static uint8_t buf[300];
    struct cobs_rx cr;
    struct hdlc_rx hr;
    cobs_rx_init(&cr, buf, sizeof buf);
    hdlc_rx_init(&hr, buf, sizeof buf);
    long frames = 0;
    for (long i = 0; i < 3000000; i++) {
        uint8_t b = (rnd() % 7 == 0) ? 0 : (uint8_t)rnd();
        if (cobs_rx_push(&cr, b) == RX_FRAME) {
            CHECK(cr.frame_len <= sizeof buf, "COBS fuzz overlong");
            frames++;
        }
        b = (rnd() % 7 == 0) ? 0x7E : (uint8_t)rnd();
        if (hdlc_rx_push(&hr, b) == RX_FRAME) {
            CHECK(hr.frame_len <= sizeof buf, "HDLC fuzz overlong");
            frames++;
        }
    }
    CHECK(frames > 0, "fuzz produced no frames");
}

/* Flip every bit of a 3-frame stream: the outer frames survive unless the
 * flip hits their own bytes or the delimiter they share with the middle. */
static void test_containment(void)
{
    static uint8_t pay[3][200], s[2][2000], c[2000];
    static struct rx_log log;
    size_t plen[3] = {150, 180, 120}, sl[2], b0[2][4];

    for (int f = 0; f < 3; f++) fill(pay[f], plen[f], 0.02);
    pay[1][10] = 0x7E;
    pay[1][11] = 0x7D;
    for (int k = 0; k < 2; k++) {
        sl[k] = 0;
        s[k][sl[k]++] = k ? 0x00 : 0x7E;
        for (int f = 0; f < 3; f++) {
            b0[k][f] = sl[k];
            sl[k] += k ? wire_cobs(pay[f], plen[f], s[k] + sl[k]) : wire_hdlc(pay[f], plen[f], s[k] + sl[k]);
        }
        b0[k][3] = sl[k];
    }
    for (int k = 0; k < 2; k++) {
        int undetected = 0, bad_contain = 0;
        for (size_t byte = b0[k][1]; byte < b0[k][2]; byte++)
            for (int bit = 0; bit < 8; bit++) {
                memcpy(c, s[k], sl[k]);
                c[byte] ^= (uint8_t)(1u << bit);
                run_rx(k, c, sl[k], 2048, &log);
                int first = 0, last = 0;
                for (int i = 0; i < log.n_ok; i++) {
                    if (log.len[i] == plen[0] && !memcmp(log.data[i], pay[0], plen[0])) first = 1;
                    else if (log.len[i] == plen[2] && !memcmp(log.data[i], pay[2], plen[2])) last = 1;
                    else undetected++;
                }
                /* the middle frame's own trailing delimiter also bounds frame 3 */
                int last_exp = (byte != b0[k][2] - 1);
                if (!first || last != last_exp)
                    bad_contain++;
            }
        CHECK(bad_contain == 0, "%s containment failures %d", k ? "COBS" : "HDLC", bad_contain);
        CHECK(undetected == 0, "%s single-bit undetected %d", k ? "COBS" : "HDLC", undetected);
    }
}

int main(void)
{
    test_crc();
    test_vectors();
    test_roundtrip_and_bound();
    test_streaming();
    test_fuzz();
    test_containment();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("all framing tests passed\n");
    return 0;
}
