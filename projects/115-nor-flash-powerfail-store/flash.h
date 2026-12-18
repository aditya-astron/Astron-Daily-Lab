/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 */
#ifndef FLASH_H
#define FLASH_H

#include <stdint.h>

/*
 * NOR flash emulator with power-loss injection.
 *
 * Program can only clear bits (cell &= value); erase sets a whole sector to
 * 0xFF. A power cut lands on one primitive operation: the cut primitive
 * leaves a random subset of the bits it was changing (torn program / torn
 * erase), and every later primitive is a no-op that reports failure until
 * flash_power_on() is called.
 */

enum { CUT_NONE = 0, CUT_FULL = 1, CUT_PARTIAL = 2 };

typedef struct {
    uint32_t *mem;
    int sectors;
    int words_per_sector;
    long budget;            /* primitives that complete before the cut; <0 = no cut */
    int cut_mode;           /* what the torn primitive leaves behind */
    int dead;               /* power is gone */
    uint64_t rng;
    uint64_t n_prog, n_erase;
    int torn_erase;         /* the cut landed on an erase */
    uint64_t reprogram_violations; /* program into a word that was not erased */
    uint32_t *erase_count;
} flash_t;

int flash_init(flash_t *f, int sectors, int words_per_sector, uint64_t seed);
void flash_free(flash_t *f);
void flash_power_on(flash_t *f);
void flash_schedule_cut(flash_t *f, long after_ops, int mode);

uint32_t flash_read(const flash_t *f, int sector, int word);
int flash_program(flash_t *f, int sector, int word, uint32_t value);
int flash_erase(flash_t *f, int sector);

uint64_t flash_rand(flash_t *f);

#endif
