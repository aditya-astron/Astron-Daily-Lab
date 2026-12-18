/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 */
#include "nvstore.h"

#include <string.h>

#define HDR_MAGIC 0x4E565331u   /* "NVS1" */
#define REC_TAG 0xA5u
#define META_KEY 0xFFFEu
#define BLANK 0xFFFFFFFFu

uint32_t nv_crc32(const void *data, int len)
{
    /* IEEE 802.3 reflected CRC-32; bitwise keeps the firmware table-free */
    const uint8_t *p = data;
    uint32_t c = 0xFFFFFFFFu;
    for (int i = 0; i < len; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static uint32_t crc_words(const uint32_t *w, int n)
{
    uint8_t buf[16];
    for (int i = 0; i < n; i++)
        for (int b = 0; b < 4; b++)
            buf[4 * i + b] = (uint8_t)(w[i] >> (8 * b));
    return nv_crc32(buf, 4 * n);
}

static void read_slot(const nvstore_t *s, int sec, int slot, uint32_t w[4])
{
    for (int i = 0; i < 4; i++)
        w[i] = flash_read(s->f, sec, slot * NV_SLOT_WORDS + i);
}

static int slot_blank(const uint32_t w[4])
{
    return (w[0] & w[1] & w[2] & w[3]) == BLANK;
}

static int sector_blank(const nvstore_t *s, int sec)
{
    for (int i = 0; i < s->f->words_per_sector; i++)
        if (flash_read(s->f, sec, i) != BLANK)
            return 0;
    return 1;
}

/* Returns the sequence number of a valid header, 0 otherwise. */
static uint32_t header_seq(const nvstore_t *s, int sec)
{
    uint32_t w[4];
    read_slot(s, sec, 0, w);
    if (w[0] != HDR_MAGIC || w[1] == 0 || w[1] == BLANK || w[3] != BLANK)
        return 0;
    return crc_words(w, 2) == w[2] ? w[1] : 0;
}

/* Decodes a committed record; returns its type or 0. */
static int decode(const uint32_t w[4], int *key, uint64_t *value)
{
#ifdef MUTANT_NO_CRC
    if ((w[0] & 0xFFu) != REC_TAG || w[3] == BLANK)
#else
    if ((w[0] & 0xFFu) != REC_TAG || crc_words(w, 3) != w[3])
#endif
        return 0;
    int type = (int)((w[0] >> 8) & 0xFFu);
    if (type < REC_VALUE || type > REC_META)
        return 0;
    *key = (int)(w[0] >> 16);
    *value = (uint64_t)w[1] | ((uint64_t)w[2] << 32);
    return type;
}

static int program_slot(nvstore_t *s, int sec, int slot, const uint32_t w[4])
{
    /* Word order matters: the CRC in w[3] goes last and commits the slot. */
    for (int i = 0; i < 4; i++)
        if (flash_program(s->f, sec, slot * NV_SLOT_WORDS + i, w[i]) != 0)
            return NV_ERR_POWER;
    return NV_OK;
}

static int count_blank(const nvstore_t *s)
{
    int n = 0;
    for (int i = 0; i < s->nsec; i++)
        n += s->seq[i] == 0;
    return n;
}

static int oldest(const nvstore_t *s)
{
    int o = -1;
    for (int i = 0; i < s->nsec; i++)
        if (s->seq[i] && (o < 0 || s->seq[i] < s->seq[o]))
            o = i;
    return o;
}

static int open_sector(nvstore_t *s)
{
    int b = -1;
    for (int k = 1; k <= s->nsec && b < 0; k++) {
        int i = (s->head + k) % s->nsec;
        if (s->seq[i] == 0)
            b = i;
    }
    if (b < 0)
        return NV_ERR_CORRUPT;
    uint32_t w[4] = { HDR_MAGIC, s->seq[s->head] + 1, 0, BLANK };
    w[2] = crc_words(w, 2);
    for (int i = 0; i < 3; i++)
        if (flash_program(s->f, b, i, w[i]) != 0)
            return NV_ERR_POWER;
    s->seq[b] = w[1];
    s->head = b;
    s->append = 1;
    return NV_OK;
}

/* Appends one record, opening a new sector when the head is full. Opening a
 * sector never triggers compaction here; callers decide when to compact. */
static int append_raw(nvstore_t *s, int key, int type, uint64_t value, nv_loc_t *where)
{
    if (s->append >= s->slots) {
        int rc = open_sector(s);
        if (rc)
            return rc;
    }
    uint32_t w[4] = { ((uint32_t)key << 16) | ((uint32_t)type << 8) | REC_TAG,
                      (uint32_t)value, (uint32_t)(value >> 32), 0 };
    w[3] = crc_words(w, 3);
    int slot = s->append++;     /* a torn slot is burned, never reused */
    int rc = program_slot(s, s->head, slot, w);
    if (rc)
        return rc;
    where->sector = (int16_t)s->head;
    where->slot = (int16_t)slot;
    where->type = (uint8_t)type;
    return NV_OK;
}

static int compact_oldest(nvstore_t *s)
{
    int o = oldest(s);
    if (o < 0 || o == s->head)
        return NV_ERR_CORRUPT;
    for (int key = 0; key < NV_MAX_KEYS; key++) {
        nv_loc_t *l = &s->idx[key];
        if (l->sector != o)
            continue;
        if (l->type == REC_TOMB) {
            /* Oldest sector: nothing older can resurrect, the tombstone dies. */
            l->sector = -1;
            continue;
        }
        uint32_t w[4];
        int k;
        uint64_t v;
        read_slot(s, o, l->slot, w);
        if (decode(w, &k, &v) != REC_VALUE || k != key)
            return NV_ERR_CORRUPT;
        nv_loc_t nl;
        int rc = append_raw(s, key, REC_VALUE, v, &nl);
        if (rc)
            return rc;
        *l = nl;
        s->copy_writes++;
    }
    uint32_t oseq = s->seq[o];
    s->seq[o] = 0;              /* obsolete from here on, whatever the erase does */
#ifdef MUTANT_ERASE_BEFORE_META
    if (flash_erase(s->f, o) != 0)
        return NV_ERR_POWER;
#endif
    nv_loc_t ml;
    int rc = append_raw(s, META_KEY, REC_META, oseq, &ml);
    if (rc)
        return rc;
    s->meta_writes++;
#ifndef MUTANT_ERASE_BEFORE_META
    if (flash_erase(s->f, o) != 0)
        return NV_ERR_POWER;
#endif
    s->compactions++;
    return NV_OK;
}

static int keep_spares(nvstore_t *s)
{
#ifdef MUTANT_ONE_SPARE
    while (count_blank(s) < 1) {
#else
    while (count_blank(s) < 2) {
#endif
        int rc = compact_oldest(s);
        if (rc)
            return rc;
    }
    return NV_OK;
}

int nv_mount(nvstore_t *s, flash_t *f)
{
    memset(s, 0, sizeof *s);
    s->f = f;
    s->nsec = f->sectors;
    s->slots = f->words_per_sector / NV_SLOT_WORDS;
    s->max_live = (s->nsec - 3) * (s->slots - 1);
    if (s->nsec < 4 || s->nsec > 64 || s->slots < 4)
        return NV_ERR_CORRUPT;
    for (int k = 0; k < NV_MAX_KEYS; k++)
        s->idx[k].sector = -1;

    /* 1. Valid headers, and the newest compaction record each one holds. */
    uint32_t obsolete = 0;
    for (int i = 0; i < s->nsec; i++) {
        s->seq[i] = header_seq(s, i);
        if (!s->seq[i])
            continue;
        for (int j = 1; j < s->slots; j++) {
            uint32_t w[4];
            int key;
            uint64_t v;
            read_slot(s, i, j, w);
            if (decode(w, &key, &v) == REC_META && v > obsolete && v < BLANK)
                obsolete = (uint32_t)v;
#ifdef MUTANT_NO_META
            obsolete = 0;
#endif
        }
    }

    /* 2. Erase torn headers, torn erases and sectors already compacted. A
     *    sector named by a META record may still look valid after a torn erase
     *    with stale records in it, so it must not be indexed. */
    for (int i = 0; i < s->nsec; i++) {
        if (s->seq[i] && s->seq[i] > obsolete)
            continue;
        s->seq[i] = 0;
        if (!sector_blank(s, i) && flash_erase(f, i) != 0)
            return NV_ERR_POWER;
    }

    /* 3. Fresh device. */
    s->head = oldest(s);
    if (s->head < 0) {
        uint32_t w[4] = { HDR_MAGIC, 1, 0, BLANK };
        w[2] = crc_words(w, 2);
        for (int i = 0; i < 3; i++)
            if (flash_program(f, 0, i, w[i]) != 0)
                return NV_ERR_POWER;
        s->seq[0] = 1;
        s->head = 0;
        s->append = 1;
        return NV_OK;
    }

    /* 4. Replay sectors oldest first; later records win. */
    int order[64], n = 0;
    for (int i = 0; i < s->nsec; i++)
        if (s->seq[i])
            order[n++] = i;
    for (int a = 1; a < n; a++)
        for (int b = a; b > 0 && s->seq[order[b]] < s->seq[order[b - 1]]; b--) {
            int t = order[b];
            order[b] = order[b - 1];
            order[b - 1] = t;
        }
    for (int a = 0; a < n; a++) {
        int sec = order[a];
        for (int j = 1; j < s->slots; j++) {
            uint32_t w[4];
            int key;
            uint64_t v;
            read_slot(s, sec, j, w);
            int type = decode(w, &key, &v);
            if (type == REC_VALUE || type == REC_TOMB) {
                if (key >= NV_MAX_KEYS)
                    continue;
                s->idx[key].sector = (int16_t)sec;
                s->idx[key].slot = (int16_t)j;
                s->idx[key].type = (uint8_t)type;
            }
        }
    }
    s->head = order[n - 1];
    s->append = s->slots;
    while (s->append > 1) {
        uint32_t w[4];
        read_slot(s, s->head, s->append - 1, w);
        if (!slot_blank(w))
            break;
        s->append--;
    }
    for (int k = 0; k < NV_MAX_KEYS; k++)
        s->live += s->idx[k].sector >= 0 && s->idx[k].type == REC_VALUE;

    /* 5. Finish a compaction the cut interrupted (idempotent: records already
     *    copied have their latest version in the head, not the old sector). */
    return keep_spares(s);
}

int nv_get(const nvstore_t *s, int key, uint64_t *value)
{
    if (key < 0 || key >= NV_MAX_KEYS)
        return NV_ERR_KEY;
    const nv_loc_t *l = &s->idx[key];
    if (l->sector < 0 || l->type != REC_VALUE)
        return NV_NOT_FOUND;
    uint32_t w[4];
    int k;
    read_slot(s, l->sector, l->slot, w);
    if (decode(w, &k, value) != REC_VALUE || k != key)
        return NV_ERR_CORRUPT;
    return NV_OK;
}

static int write_record(nvstore_t *s, int key, int type, uint64_t value)
{
    nv_loc_t nl;
    int opened = s->append >= s->slots;
    int rc = append_raw(s, key, type, value, &nl);
    if (rc)
        return rc;
    nv_loc_t old = s->idx[key];
    s->live += (type == REC_VALUE) - (old.sector >= 0 && old.type == REC_VALUE);
    s->idx[key] = nl;
    s->user_writes++;
    return opened ? keep_spares(s) : NV_OK;
}

int nv_put(nvstore_t *s, int key, uint64_t value)
{
    if (key < 0 || key >= NV_MAX_KEYS)
        return NV_ERR_KEY;
    const nv_loc_t *l = &s->idx[key];
    int exists = l->sector >= 0 && l->type == REC_VALUE;
    if (!exists && s->live >= s->max_live)
        return NV_ERR_FULL;
    return write_record(s, key, REC_VALUE, value);
}

int nv_del(nvstore_t *s, int key)
{
    if (key < 0 || key >= NV_MAX_KEYS)
        return NV_ERR_KEY;
    const nv_loc_t *l = &s->idx[key];
    if (l->sector < 0 || l->type != REC_VALUE)
        return NV_NOT_FOUND;
    return write_record(s, key, REC_TOMB, 0);
}
