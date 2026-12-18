# 115 - Power-fail-safe NOR flash parameter store

Flight software keeps tuning gains, counters and last-known-good states in
on-board NOR flash, and the power can drop at any instant: brownout, latch-up
reset, a watchdog-driven power cycle. The store has to come back after a cut
at any point, including inside an erase or inside its own recovery, with every
parameter at a value that was actually written, and it must not wear one
sector out ahead of the others.

This project builds a log-structured key/value store in C on a NOR flash
emulator that injects torn writes and torn erases, proves atomicity by
cutting power at every primitive of a workload, and checks a write
amplification model against simulation to size the flash for mission life.

## Design

- 16-byte slots. Sector header `{magic, seq, crc32, FFFFFFFF}`; record
  `{key<<16 | type<<8 | tag, value lo, value hi, crc32}`. Words are programmed
  in order and the CRC goes last, so it is the commit point. A torn slot is
  skipped and never reprogrammed (NOR can only clear bits).
- Sectors fill in sequence order. Mount replays valid sectors oldest first,
  last record per key wins; deletes are tombstones.
- Two blank sectors are kept. When the head fills, a blank is opened and the
  oldest sector is compacted: live records copied forward, then a META
  record naming the old sector's sequence number, then the erase. The second
  blank exists because the trigger record plus a fully live (cold) sector is
  one slot more than a sector holds, and because torn writes burn slots.
- Tombstones are dropped when their sector is the oldest: nothing older
  exists to come back.
- Recovery: erase torn headers, torn erases and every sector named by a META
  record (it may still look valid after a torn erase, with a corrupted
  tombstone and an intact older value that would resurrect a deleted key),
  then finish any interrupted compaction. Re-copying is idempotent because
  copied keys already have their latest version in the head.
- Capacity is `(K - 3)(C - 1)` keys for `K` sectors of `C` slots.

Torn program clears a random subset of the bits being cleared. Torn erase sets
either scattered bits at a random density or whole words, since word-level
damage can wipe one record and leave its neighbour intact.

## Write amplification model

Uniform updates over `L` keys, `C' = C - 1` record slots. A sector is
compacted once `K - 3` newer sectors have filled and one record has gone into
the new head, so a record in slot `j` survives the `U_j` user writes after it
with probability `(1 - 1/L)^U_j`. The expected copies per compaction `m`
solve

    m = sum_j (1 - 1/L)^U_j(m),    sector layout [trigger, m copies, META, user...]

and `WA = C' / (C' - m - 1)`. It matches simulation to 0.2 % from 25 % to
100 % fill.

## Results

- Power cut at every primitive of 3000 operations (hot-only and 14 cold
  keys), 145 595 scenarios with not-started, completed and random torn
  patterns, 22 330 random torn erases, a second cut inside recovery in 14 599
  runs: no bad state, every continuation agrees with the model, a clean mount
  never writes, and no word is ever programmed twice.
- 200 000-operation soak with 1414 random power cuts: no mismatches.
- Mutation check (`make mutants`): accepting records without the CRC,
  erasing before the META record, ignoring META at mount, and keeping one
  spare instead of two are all caught.
- FIFO compaction levels wear to within one erase across sectors.
- Write amplification is 1.20 at 50 % fill and 3.9 at 100 % (K = 8, 1 KiB
  sectors); 80/20 hot/cold traffic adds 0.1-0.25 because cold data rides the
  ring.
- Sizing: 120 parameters at one update per 5 s on 4 KiB sectors give 15 years
  of 100k-cycle life with 4 sectors and 32 years with 8.

## Run

    make test       # tests, then the wear study
    make mutants    # each safety measure removed in turn must fail the tests

Requires a C11 compiler. Takes about 10 s.

## Sample output

See `sample_output.txt`.

    power cut (16 hot + 14 cold keys): 1500 ops, 90115 scenarios (12354 with a second cut in recovery, 13862 random torn erases)
      key under write showed old value 30627, new value 59488 times
      bad states 0, failed continuations 0, writes by clean mount 0, mount failures 0
    soak: 200000 ops, 1414 power cuts, 0 mismatches
      K  keys   fill    model      sim   err %    80/20  spread
      8   157   0.50    1.203    1.202   +0.01    1.415       1
      8   315   1.00    3.903    3.895   +0.20    4.120       1

## Files

- `flash.c/.h` - NOR emulator with torn program/erase injection
- `nvstore.c/.h` - the store
- `test_nvstore.c` - semantics, long run, exhaustive power cut, soak
- `wear.c` - write amplification model vs simulation, endurance sizing
