# Astron Built this AP
# Project 072 | Numerical methods / Orbital mechanics | Kepler's equation near the parabolic limit
# Author: Aditya (aditya-astron)
# Date: 2026-11-30 IST

CC ?= gcc
CFLAGS ?= -O2 -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra -Wpedantic

all: study test_kepler

study: study.c kepler.c kepler.h
	$(CC) $(CFLAGS) -o $@ study.c kepler.c -lm

test_kepler: test_kepler.c kepler.c kepler.h
	$(CC) $(CFLAGS) -o $@ test_kepler.c kepler.c -lm

test: test_kepler
	./test_kepler

run: study
	./study

clean:
	rm -f study test_kepler

.PHONY: all test run clean
