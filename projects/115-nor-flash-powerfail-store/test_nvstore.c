/*
 * Astron Built this AP
 * Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
 * Author: Aditya (aditya-astron)
 * Date: 2026-12-18 IST
 *
 * Verification:
 *   1. CRC-32 check value and basic put/get/delete/remount semantics.
 *   2. Long run against a golden model across hundreds of compactions.
 *   3. Exhaustive power cut: every primitive of every operation of a workload
 *      is torn (not started / completed / random partial bits), then the
 *      device reboots, optionally takes a second cut inside recovery, and must
 *      show each key at its pre-op value, except the key being written, which
 *      may show either the pre-op or post-op value. Afterwards the store must
 *      keep working and agree with the model.
 *   4. Random-reboot soak: power cut at random intervals for 200k operations.
 */
#include "nvstore.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

/* golden model: present[k], val[k] */
typedef struct { uint8_t present[NV_MAX_KEYS]; uint64_t val[NV_MAX_KEYS]; } model_t;

static int matches(const nvstore_t *s, const model_t *m, int nkeys, int skip_key)
{
    for (int k = 0; k < nkeys; k++) {
        if (k == skip_key)
            continue;
        uint64_t v;
        int rc = nv_get(s, k, &v);
        if (m->present[k] ? (rc != NV_OK || v != m->val[k]) : rc != NV_NOT_FOUND)
            return 0;
    }
    return 1;
}

static int key_is(const nvstore_t *s, const model_t *m, int k)
{
    uint64_t v;
    int rc = nv_get(s, k, &v);
    return m->present[k] ? (rc == NV_OK && v == m->val[k]) : rc == NV_NOT_FOUND;
}

typedef struct { int del; int key; uint64_t val; } op_t;

static int apply(nvstore_t *s, const op_t *op)
{
    return op->del ? nv_del(s, op->key) : nv_put(s, op->key, op->val);
}

static void model_apply(model_t *m, const op_t *op)
{
    if (op->del) {
        m->present[op->key] = 0;
    } else {
        m->present[op->key] = 1;
        m->val[op->key] = op->val;
    }
}

static uint64_t rng_state = 12345;
static uint64_t rnd(void)
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Random workload of puts and deletes on existing keys only, so every op
 * writes flash. */
static int cold_keys;

static op_t random_op(const model_t *m, int nkeys)
{
    op_t op;
    op.key = cold_keys + (int)(rnd() % (uint64_t)(nkeys - cold_keys));
    op.del = m->present[op.key] && rnd() % 100 < 15;
    op.val = rnd();
    return op;
}

static void test_basics(void)
{
    CHECK(nv_crc32("123456789", 9) == 0xCBF43926u, "crc32 check value");

    flash_t f;
    flash_init(&f, 6, 64, 1);
    nvstore_t s;
    CHECK(nv_mount(&s, &f) == NV_OK, "format");
    uint64_t v;
    CHECK(nv_get(&s, 3, &v) == NV_NOT_FOUND, "empty get");
    CHECK(nv_put(&s, 3, 0x1122334455667788ull) == NV_OK, "put");
    CHECK(nv_put(&s, 7, 42) == NV_OK, "put");
    CHECK(nv_put(&s, 3, 99) == NV_OK, "overwrite");
    CHECK(nv_del(&s, 7) == NV_OK, "delete");
    CHECK(nv_del(&s, 7) == NV_NOT_FOUND, "delete twice");
    CHECK(nv_put(&s, NV_MAX_KEYS, 1) == NV_ERR_KEY, "key range");
    CHECK(nv_mount(&s, &f) == NV_OK, "remount");
    CHECK(nv_get(&s, 3, &v) == NV_OK && v == 99, "value after remount");
    CHECK(nv_get(&s, 7, &v) == NV_NOT_FOUND, "tombstone after remount");

    /* capacity: (6 - 3) sectors x 15 record slots */
    int n = 0;
    for (int k = 0; k < 100; k++)
        if (nv_put(&s, k, (uint64_t)k) == NV_OK)
            n++;
    CHECK(n == 45 && s.live == 45, "capacity %d", n);
    CHECK(nv_put(&s, 200, 1) == NV_ERR_FULL, "full");
    for (int r = 0; r < 50; r++)
        for (int k = 0; k < 45; k++)
            CHECK(nv_put(&s, k, (uint64_t)(r * 1000 + k)) == NV_OK, "rewrite at full");
    CHECK(nv_mount(&s, &f) == NV_OK, "remount full");
    for (int k = 0; k < 45; k++)
        CHECK(nv_get(&s, k, &v) == NV_OK && v == (uint64_t)(49000 + k), "full value %d", k);
    /* worst case for compaction: 44 cold keys, every write hits one key, so
     * whole sectors of live records keep reaching the tail */
    int rc_cold = NV_OK;
    for (int r = 0; r < 3000 && rc_cold == NV_OK; r++)
        rc_cold = nv_put(&s, 44, (uint64_t)r);
    CHECK(rc_cold == NV_OK, "cold-data churn rc %d", rc_cold);
    CHECK(nv_mount(&s, &f) == NV_OK, "remount cold");
    for (int k = 0; k < 44; k++)
        CHECK(nv_get(&s, k, &v) == NV_OK && v == (uint64_t)(49000 + k), "cold value %d", k);
    CHECK(nv_get(&s, 44, &v) == NV_OK && v == 2999, "hot value");
    CHECK(f.reprogram_violations == 0, "reprogram");
    flash_free(&f);
}

static void test_long_run(void)
{
    flash_t f;
    flash_init(&f, 8, 256, 2);      /* 8 x 1 KiB */
    nvstore_t s;
    nv_mount(&s, &f);
    model_t m;
    memset(&m, 0, sizeof m);
    int nkeys = 200, bad = 0;
    for (int i = 0; i < 300000; i++) {
        op_t op = random_op(&m, nkeys);
        if (apply(&s, &op) != NV_OK) {
            bad++;
            continue;
        }
        model_apply(&m, &op);
        if (i % 9973 == 0) {
            nv_mount(&s, &f);
            if (!matches(&s, &m, nkeys, -1))
                bad++;
        }
    }
    bad += !matches(&s, &m, nkeys, -1);
    uint32_t emin = ~0u, emax = 0;
    for (int i = 0; i < f.sectors; i++) {
        emin = f.erase_count[i] < emin ? f.erase_count[i] : emin;
        emax = f.erase_count[i] > emax ? f.erase_count[i] : emax;
    }
    printf("long run: 300000 ops, 31 remounts, %llu erases, erase count per sector %u..%u\n",
           (unsigned long long)f.n_erase, emin, emax);
    CHECK(bad == 0, "long run mismatches %d", bad);
    CHECK(emax - emin <= 1, "FIFO wear spread %u", emax - emin);
    CHECK(f.reprogram_violations == 0, "reprogram");
    flash_free(&f);
}

static void test_power_cut(int nkeys, int cold, int nops, uint64_t seed)
{
    const int nsec = 5, wps = 64;
    flash_t f;
    flash_init(&f, nsec, wps, seed);
    nvstore_t s;
    nv_mount(&s, &f);
    model_t pre, post;
    memset(&pre, 0, sizeof pre);
    /* cold keys are written once up front and never again */
    for (int k = 0; k < cold; k++) {
        op_t op = { 0, k, rnd() };
        CHECK(apply(&s, &op) == NV_OK, "cold fill");
        model_apply(&pre, &op);
    }
    cold_keys = cold;
    size_t bytes = (size_t)nsec * (size_t)wps * 4;
    uint32_t *snap = malloc(bytes);

    long scenarios = 0, saw_old = 0, saw_new = 0, double_faults = 0, torn_erases = 0;
    long bad_state = 0, bad_continue = 0, mount_wrote = 0, mount_fail = 0;
    for (int k = 0; k < nops; k++) {
        op_t op = random_op(&pre, nkeys);
        post = pre;
        model_apply(&post, &op);

        memcpy(snap, f.mem, bytes);
        uint64_t p0 = f.n_prog + f.n_erase;
        nv_mount(&s, &f);
        CHECK(apply(&s, &op) == NV_OK, "dry run op %d", k);
        long prims = (long)(f.n_prog + f.n_erase - p0);

        for (long cut = 0; cut < prims; cut++) {
            /* probe whether this primitive is an erase: those get many more
             * random torn patterns, since that is where resurrection bugs live */
            memcpy(f.mem, snap, bytes);
            nv_mount(&s, &f);
            flash_schedule_cut(&f, cut, CUT_NONE);
            apply(&s, &op);
            int is_erase = f.torn_erase;
            flash_power_on(&f);
            int nmodes = is_erase ? 60 : 5;
            for (int mode = 0; mode < nmodes; mode++) {
                int cm = mode < 2 ? mode : CUT_PARTIAL;
                memcpy(f.mem, snap, bytes);
                uint64_t before = f.n_prog + f.n_erase;
                if (nv_mount(&s, &f) != NV_OK)
                    mount_fail++;
                mount_wrote += f.n_prog + f.n_erase != before;

                flash_schedule_cut(&f, cut, cm);
                int rc = apply(&s, &op);
                CHECK(rc == NV_ERR_POWER, "op %d cut %ld survived (rc %d)", k, cut, rc);
                torn_erases += f.torn_erase && cm == CUT_PARTIAL;
                flash_power_on(&f);

                /* every third scenario: a second cut somewhere in recovery */
                if (scenarios % 3 == 0) {
                    flash_schedule_cut(&f, (long)(rnd() % 40), (int)(rnd() % 3));
                    if (nv_mount(&s, &f) == NV_ERR_POWER)
                        double_faults++;
                    flash_power_on(&f);
                }
                if (nv_mount(&s, &f) != NV_OK) {
                    mount_fail++;
                    continue;
                }
                scenarios++;
                int old_ok = key_is(&s, &pre, op.key), new_ok = key_is(&s, &post, op.key);
                if (!matches(&s, &pre, nkeys, op.key) || !(old_ok || new_ok)) {
                    bad_state++;
                    if (bad_state < 5)
                        printf("  bad state: op %d (%s key %d) cut %ld mode %d\n",
                               k, op.del ? "del" : "put", op.key, cut, mode);
                }
                saw_old += old_ok && !new_ok;
                saw_new += new_ok && !old_ok;

                /* the store must carry on: redo the op, one more op, reboot */
                model_t m2 = post;
                op_t redo = op;
                if (redo.del && !key_is(&s, &pre, op.key))
                    redo.del = 0, redo.val = 7, m2.present[op.key] = 1, m2.val[op.key] = 7;
                int ok = apply(&s, &redo) == NV_OK;
                op_t more = random_op(&m2, nkeys);
                ok &= apply(&s, &more) == NV_OK;
                model_apply(&m2, &more);
                ok &= nv_mount(&s, &f) == NV_OK && matches(&s, &m2, nkeys, -1);
                bad_continue += !ok;
            }
        }
        memcpy(f.mem, snap, bytes);
        nv_mount(&s, &f);
        apply(&s, &op);
        pre = post;
    }
    printf("power cut (%d hot + %d cold keys): %d ops, %ld scenarios (%ld with a second cut in recovery, "
           "%ld random torn erases)\n", nkeys - cold, cold, nops, scenarios, double_faults, torn_erases);
    printf("  key under write showed old value %ld, new value %ld times\n", saw_old, saw_new);
    printf("  bad states %ld, failed continuations %ld, writes by clean mount %ld, "
           "mount failures %ld\n", bad_state, bad_continue, mount_wrote, mount_fail);
    CHECK(bad_state == 0 && bad_continue == 0, "power-cut consistency");
    CHECK(mount_wrote == 0 && mount_fail == 0, "mount");
    CHECK(f.reprogram_violations == 0, "reprogram %llu",
          (unsigned long long)f.reprogram_violations);
    free(snap);
    flash_free(&f);
    cold_keys = 0;
}

static void test_soak(void)
{
    flash_t f;
    flash_init(&f, 6, 128, 4);
    nvstore_t s;
    nv_mount(&s, &f);
    model_t m;
    memset(&m, 0, sizeof m);
    const int nkeys = 60;
    long cuts = 0, bad = 0, i;
    for (i = 0; i < 200000; i++) {
        op_t op = random_op(&m, nkeys);
        if (rnd() % 50 == 0) {
            flash_schedule_cut(&f, (long)(rnd() % 12), (int)(rnd() % 3));
            int rc = apply(&s, &op);
            flash_power_on(&f);
            if (rc == NV_ERR_POWER) {
                cuts++;
                while (nv_mount(&s, &f) != NV_OK)
                    ;
                model_t post = m;
                model_apply(&post, &op);
                if (!matches(&s, &m, nkeys, op.key))
                    bad++;
                if (key_is(&s, &post, op.key))
                    m = post;
                else if (!key_is(&s, &m, op.key))
                    bad++;
                continue;
            }
            if (rc == NV_OK)
                model_apply(&m, &op);
            continue;
        }
        if (apply(&s, &op) == NV_OK)
            model_apply(&m, &op);
        else
            bad++;
    }
    nv_mount(&s, &f);
    bad += !matches(&s, &m, nkeys, -1);
    printf("soak: %ld ops, %ld power cuts, %ld mismatches\n", i, cuts, bad);
    CHECK(bad == 0, "soak");
    CHECK(f.reprogram_violations == 0, "reprogram");
    flash_free(&f);
}

int main(void)
{
    test_basics();
    test_long_run();
    test_power_cut(24, 0, 1500, 3);
    test_power_cut(30, 14, 1500, 5);
    test_soak();
    printf(failures ? "%d FAILURES\n" : "all tests passed\n", failures);
    return failures != 0;
}
