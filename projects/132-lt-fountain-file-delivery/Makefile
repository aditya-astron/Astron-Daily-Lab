# Astron Built this AP
# Project 132 | Telemetry and error correction | LT fountain codes vs deferred-NAK ARQ for deep-space file delivery
# Author: Aditya (aditya-astron)
# Date: 2026-12-28 IST

CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDLIBS = -lm

all: study test_lt

study: study.c lt.c lt.h
	$(CC) $(CFLAGS) -o $@ study.c lt.c $(LDLIBS)

test_lt: test_lt.c lt.c lt.h
	$(CC) $(CFLAGS) -o $@ test_lt.c lt.c $(LDLIBS)

test: test_lt
	./test_lt

run: study
	./study

sanitize:
	$(CC) -O1 -g -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -o test_lt_san test_lt.c lt.c $(LDLIBS) && ./test_lt_san

clean:
	rm -f study test_lt test_lt_san

.PHONY: all test run sanitize clean
