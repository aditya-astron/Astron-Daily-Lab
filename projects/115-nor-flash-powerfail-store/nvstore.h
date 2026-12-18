/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 */
#ifndef NVSTORE_H
#define NVSTORE_H

#include "flash.h"

/*
 * Log-structured key/value store for flight parameters on NOR flash.
 *
 * Every sector is a ring of 16-byte slots. Slot 0 holds the sector header
 * {magic, seq, crc, 0xFFFFFFFF}; the rest hold records
 * {key<<16 | type<<8 | tag, value lo, value hi, crc32}. The CRC is the last
 * word programmed, so it is the commit point of a record.
 *
 * Sectors fill in sequence order. When the head is full a blank sector is
 * opened, and while fewer than two blank sectors remain the oldest sector is
 * compacted: its live records are copied forward, a META record naming its
 * sequence number is committed, and only then is it erased. The second blank
 * sector absorbs copies that spill over after torn writes have wasted slots.
 */

#define NV_MAX_KEYS 512
#define NV_SLOT_WORDS 4

enum { NV_OK = 0, NV_ERR_POWER = -1, NV_ERR_FULL = -2, NV_ERR_KEY = -3,
       NV_NOT_FOUND = -4, NV_ERR_CORRUPT = -5 };

enum { REC_VALUE = 1, REC_TOMB = 2, REC_META = 3 };

typedef struct {
    int16_t sector;         /* -1: no record */
    int16_t slot;
    uint8_t type;
} nv_loc_t;

typedef struct {
    flash_t *f;
    int nsec;
    int slots;              /* slots per sector, header included */
    int head;
    int append;             /* next free slot in head */
    uint32_t seq[64];       /* 0 = sector not in use */
    int live;               /* keys with a value record as latest */
    int max_live;
    nv_loc_t idx[NV_MAX_KEYS];
    uint64_t user_writes, copy_writes, meta_writes, compactions;
} nvstore_t;

uint32_t nv_crc32(const void *data, int len);

int nv_mount(nvstore_t *s, flash_t *f);
int nv_get(const nvstore_t *s, int key, uint64_t *value);
int nv_put(nvstore_t *s, int key, uint64_t value);
int nv_del(nvstore_t *s, int key);

#endif
