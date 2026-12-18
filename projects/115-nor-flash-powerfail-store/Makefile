# Astron Built this AP
# Project 115 | Embedded firmware | Power-fail-safe NOR flash parameter store
# Author: Aditya (aditya-astron)
# Date: 2026-12-18 IST
CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wconversion -Wno-sign-conversion
SRC = nvstore.c flash.c
HDR = nvstore.h flash.h
MUTANTS = NO_CRC ERASE_BEFORE_META NO_META ONE_SPARE

all: test_nvstore wear

test_nvstore: test_nvstore.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ test_nvstore.c $(SRC)

wear: wear.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ wear.c $(SRC) -lm

test: test_nvstore wear
	./test_nvstore && ./wear

# Each mutant removes one safety measure; the power-cut test must catch all.
mutants:
	@for m in $(MUTANTS); do \
	  $(CC) $(CFLAGS) -DMUTANT_$$m -o mutant test_nvstore.c $(SRC) || exit 1; \
	  if ./mutant > /dev/null; then echo "$$m: NOT caught"; exit 1; \
	  else echo "$$m: caught"; fi; \
	done; rm -f mutant

clean:
	rm -f test_nvstore wear mutant

.PHONY: all test mutants clean
