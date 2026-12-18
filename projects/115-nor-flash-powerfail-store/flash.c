/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 */
#include "flash.h"

#include <stdlib.h>
#include <string.h>

uint64_t flash_rand(flash_t *f)
{
    /* splitmix64: deterministic, so every failing cut can be replayed */
    uint64_t z = (f->rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int flash_init(flash_t *f, int sectors, int words_per_sector, uint64_t seed)
{
    memset(f, 0, sizeof *f);
    f->sectors = sectors;
    f->words_per_sector = words_per_sector;
    f->mem = malloc((size_t)sectors * (size_t)words_per_sector * sizeof(uint32_t));
    f->erase_count = calloc((size_t)sectors, sizeof(uint32_t));
    if (!f->mem || !f->erase_count)
        return -1;
    memset(f->mem, 0xFF, (size_t)sectors * (size_t)words_per_sector * sizeof(uint32_t));
    f->budget = -1;
    f->rng = seed;
    return 0;
}

void flash_free(flash_t *f)
{
    free(f->mem);
    free(f->erase_count);
    f->mem = NULL;
    f->erase_count = NULL;
}

void flash_power_on(flash_t *f)
{
    f->dead = 0;
    f->budget = -1;
    f->torn_erase = 0;
}

void flash_schedule_cut(flash_t *f, long after_ops, int mode)
{
    f->budget = after_ops;
    f->cut_mode = mode;
}

uint32_t flash_read(const flash_t *f, int sector, int word)
{
    return f->mem[(size_t)sector * (size_t)f->words_per_sector + (size_t)word];
}

/* Random bit mask with a random density, so torn operations range from
 * barely started to nearly finished. */
static uint32_t partial_mask(flash_t *f, uint32_t density_q16)
{
    uint32_t m = 0;
    for (int b = 0; b < 32; b++)
        if ((uint32_t)(flash_rand(f) & 0xFFFF) < density_q16)
            m |= 1u << b;
    return m;
}

/* Returns 1 if this primitive is the torn one, -1 if power is already gone,
 * 0 if it completes normally. */
static int consume(flash_t *f)
{
    if (f->dead)
        return -1;
    if (f->budget == 0) {
        f->dead = 1;
        return 1;
    }
    if (f->budget > 0)
        f->budget--;
    return 0;
}

int flash_program(flash_t *f, int sector, int word, uint32_t value)
{
    uint32_t *cell = &f->mem[(size_t)sector * (size_t)f->words_per_sector + (size_t)word];
    int c = consume(f);
    if (c < 0)
        return -1;
    f->n_prog++;
    if (*cell != 0xFFFFFFFFu)
        f->reprogram_violations++;
    if (c == 0) {
        *cell &= value;
        return 0;
    }
    uint32_t to_clear = *cell & ~value;
    if (f->cut_mode == CUT_FULL)
        *cell &= ~to_clear;
    else if (f->cut_mode == CUT_PARTIAL)
        *cell &= ~(to_clear & partial_mask(f, (uint32_t)(flash_rand(f) & 0xFFFF)));
    return -1;
}

int flash_erase(flash_t *f, int sector)
{
    uint32_t *s = &f->mem[(size_t)sector * (size_t)f->words_per_sector];
    int c = consume(f);
    if (c < 0)
        return -1;
    f->n_erase++;
    f->erase_count[sector]++;
    f->torn_erase = c == 1;
    if (c == 0 || f->cut_mode == CUT_FULL) {
        for (int i = 0; i < f->words_per_sector; i++)
            s[i] = 0xFFFFFFFFu;
        return c == 0 ? 0 : -1;
    }
    if (f->cut_mode == CUT_PARTIAL) {
        /* Either scattered bits (cells erasing at different rates) or whole
         * words, which can wipe one record and leave its neighbour intact. */
        uint32_t d = (uint32_t)(flash_rand(f) & 0xFFFF);
        int by_word = (int)(flash_rand(f) & 1);
        for (int i = 0; i < f->words_per_sector; i++) {
            if (by_word)
                s[i] |= (uint32_t)(flash_rand(f) & 0xFFFF) < d ? 0xFFFFFFFFu : 0u;
            else
                s[i] |= partial_mask(f, d);
        }
    }
    return -1;
}
