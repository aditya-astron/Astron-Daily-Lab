/*
 * Astron Built this AP
 * Project 136 | Embedded firmware | COBS vs HDLC framing for a payload UART
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-30 IST
 */
#include "framing.h"

static uint16_t crc_table[256];
static int crc_ready;

static void crc_init(void)
{
    for (unsigned i = 0; i < 256; i++) {
        uint16_t c = (uint16_t)(i << 8);
        for (int k = 0; k < 8; k++)
            c = (c & 0x8000u) ? (uint16_t)((c << 1) ^ 0x1021u) : (uint16_t)(c << 1);
        crc_table[i] = c;
    }
    crc_ready = 1;
}

uint16_t crc16_ccitt_update(uint16_t crc, const uint8_t *p, size_t n)
{
    if (!crc_ready)
        crc_init();
    while (n--)
        crc = (uint16_t)((crc << 8) ^ crc_table[(uint8_t)((crc >> 8) ^ *p++)]);
    return crc;
}

uint16_t crc16_ccitt(const uint8_t *p, size_t n)
{
    return crc16_ccitt_update(0xFFFFu, p, n);
}

/*
 * Each block is a code byte c followed by c - 1 non-zero bytes. c < 0xFF
 * means a zero follows the block (dropped at the very end); c = 0xFF is a
 * full 254-byte run with no implied zero. A run that fills a block exactly
 * at the end of input does not open another block, so 254 non-zero bytes
 * encode as FF + 254 bytes, not FF + 254 + 01.
 */
size_t cobs_encode(const uint8_t *src, size_t n, uint8_t *dst)
{
    size_t code_idx = 0, out = 1;
    uint8_t code = 1;
    int open = 1;

    for (size_t i = 0; i < n; i++) {
        if (src[i]) {
            dst[out++] = src[i];
            code++;
        }
        if (src[i] == 0 || code == 0xFF) {
            dst[code_idx] = code;
            code = 1;
            if (src[i] == 0 || i + 1 < n) {
                code_idx = out++;
            } else {
                open = 0;
            }
        }
    }
    if (open)
        dst[code_idx] = code;
    return out;
}

size_t cobs_decode(const uint8_t *src, size_t n, uint8_t *dst, size_t cap)
{
    size_t i = 0, out = 0;

    while (i < n) {
        uint8_t code = src[i++];
        if (code == 0)
            return (size_t)-1;
        for (uint8_t j = 1; j < code; j++) {
            if (i >= n || src[i] == 0 || out >= cap)
                return (size_t)-1;
            dst[out++] = src[i++];
        }
        if (code != 0xFF && i < n) {
            if (out >= cap)
                return (size_t)-1;
            dst[out++] = 0;
        }
    }
    return out;
}

size_t hdlc_stuff(const uint8_t *src, size_t n, uint8_t *dst)
{
    size_t out = 0;
    for (size_t i = 0; i < n; i++) {
        if (src[i] == 0x7E || src[i] == 0x7D) {
            dst[out++] = 0x7D;
            dst[out++] = (uint8_t)(src[i] ^ 0x20);
        } else {
            dst[out++] = src[i];
        }
    }
    return out;
}

void cobs_rx_init(struct cobs_rx *rx, uint8_t *buf, size_t cap)
{
    rx->buf = buf;
    rx->cap = cap;
    rx->len = rx->frame_len = 0;
    rx->remaining = rx->pending_zero = rx->in_block = rx->bad = 0;
}

static void cobs_rx_reset(struct cobs_rx *rx)
{
    rx->len = 0;
    rx->remaining = rx->pending_zero = rx->in_block = rx->bad = 0;
}

/*
 * The decoder needs no lookahead: an implied zero is held back until the
 * next code byte proves the frame continues. A delimiter arriving while a
 * block still expects data means a code byte was corrupted; the frame is
 * dropped and the receiver is already aligned on the next one.
 */
enum rx_event cobs_rx_push(struct cobs_rx *rx, uint8_t b)
{
    if (b == 0) {
        enum rx_event ev;
        if (!rx->in_block && !rx->bad)
            ev = RX_NONE; /* idle fill or back-to-back delimiters */
        else if (rx->bad || rx->remaining)
            ev = RX_ERROR;
        else
            ev = RX_FRAME;
        rx->frame_len = (ev == RX_FRAME) ? rx->len : 0;
        cobs_rx_reset(rx);
        return ev;
    }
    if (rx->bad)
        return RX_NONE;
    if (rx->remaining == 0) {
        if (rx->pending_zero) {
            if (rx->len >= rx->cap) {
                rx->bad = 1;
                return RX_NONE;
            }
            rx->buf[rx->len++] = 0;
        }
        rx->in_block = 1;
        rx->remaining = (uint8_t)(b - 1);
        rx->pending_zero = (b != 0xFF);
        return RX_NONE;
    }
    if (rx->len >= rx->cap) {
        rx->bad = 1;
        return RX_NONE;
    }
    rx->buf[rx->len++] = b;
    rx->remaining--;
    return RX_NONE;
}

void hdlc_rx_init(struct hdlc_rx *rx, uint8_t *buf, size_t cap)
{
    rx->buf = buf;
    rx->cap = cap;
    rx->len = rx->frame_len = 0;
    rx->esc = rx->bad = 0;
}

/* RFC 1662: 0x7D 0x7E aborts the frame; empty frames between flags are idle. */
enum rx_event hdlc_rx_push(struct hdlc_rx *rx, uint8_t b)
{
    if (b == 0x7E) {
        enum rx_event ev;
        if (rx->bad || rx->esc)
            ev = RX_ERROR;
        else if (rx->len == 0)
            ev = RX_NONE;
        else
            ev = RX_FRAME;
        rx->frame_len = (ev == RX_FRAME) ? rx->len : 0;
        rx->len = 0;
        rx->esc = rx->bad = 0;
        return ev;
    }
    if (rx->bad)
        return RX_NONE;
    if (b == 0x7D && !rx->esc) {
        rx->esc = 1;
        return RX_NONE;
    }
    if (rx->len >= rx->cap) {
        rx->bad = 1;
        return RX_NONE;
    }
    rx->buf[rx->len++] = rx->esc ? (uint8_t)(b ^ 0x20) : b;
    rx->esc = 0;
    return RX_NONE;
}
