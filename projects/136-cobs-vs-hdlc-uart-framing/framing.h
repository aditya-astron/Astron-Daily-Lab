/*
 * Astron Built this AP
 * Project 136 | Embedded firmware | COBS vs HDLC framing for a payload UART
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-30 IST
 *
 * Byte-oriented framing for a UART link: CRC-16/CCITT-FALSE, COBS
 * (Cheshire and Baker, 0x00 delimiter) and async HDLC byte stuffing
 * (RFC 1662, 0x7E flag, 0x7D escape). Encoders work on whole buffers;
 * receivers are one-byte-at-a-time state machines with a fixed buffer, so
 * they can run from a UART RX interrupt with no allocation.
 */
#ifndef FRAMING_H
#define FRAMING_H

#include <stddef.h>
#include <stdint.h>

/* CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout.
 * Check value over "123456789" is 0x29B1. Appending the CRC big-endian
 * makes the CRC of the whole frame zero, which is what receivers test. */
uint16_t crc16_ccitt(const uint8_t *p, size_t n);
uint16_t crc16_ccitt_update(uint16_t crc, const uint8_t *p, size_t n);

/* Worst-case COBS length for n input bytes (excluding the delimiter):
 * one code byte per started 254-byte run of non-zeros, at least one. */
#define COBS_ENC_MAX(n) ((n) + ((n) + 253u) / 254u + ((n) == 0u))
/* Worst-case HDLC stuffed length: every byte escaped. */
#define HDLC_ENC_MAX(n) (2u * (n))

/* Returns encoded length. dst must hold COBS_ENC_MAX(n); no delimiter. */
size_t cobs_encode(const uint8_t *src, size_t n, uint8_t *dst);
/* Returns decoded length, or (size_t)-1 on malformed input. */
size_t cobs_decode(const uint8_t *src, size_t n, uint8_t *dst, size_t cap);
/* Stuffs src into dst (no flags). dst must hold HDLC_ENC_MAX(n). */
size_t hdlc_stuff(const uint8_t *src, size_t n, uint8_t *dst);

/* Receiver result for one pushed byte. */
enum rx_event {
    RX_NONE = 0,  /* byte absorbed, nothing to report */
    RX_FRAME,     /* frame in buf[0..frame_len), valid until the next push */
    RX_ERROR      /* malformed or overlong frame discarded at a delimiter */
};

struct cobs_rx {
    uint8_t *buf;
    size_t cap, len, frame_len;
    uint8_t remaining;    /* data bytes left in the current block */
    uint8_t pending_zero; /* previous block implies a 0x00 unless frame ends */
    uint8_t in_block;     /* at least one code byte seen this frame */
    uint8_t bad;          /* discard until next delimiter */
};

struct hdlc_rx {
    uint8_t *buf;
    size_t cap, len, frame_len;
    uint8_t esc, bad;
};

void cobs_rx_init(struct cobs_rx *rx, uint8_t *buf, size_t cap);
enum rx_event cobs_rx_push(struct cobs_rx *rx, uint8_t b);
void hdlc_rx_init(struct hdlc_rx *rx, uint8_t *buf, size_t cap);
enum rx_event hdlc_rx_push(struct hdlc_rx *rx, uint8_t b);

#endif
