# Astron Built this AP
# Project 136 | Embedded firmware | COBS vs HDLC framing for a payload UART
# Author: Aditya (aditya-astron)
# Date: 2026-12-30 IST

CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic -D_DEFAULT_SOURCE
LDLIBS = -lm

all: study test_framing

study: study.c framing.c framing.h
	$(CC) $(CFLAGS) -o $@ study.c framing.c $(LDLIBS)

test_framing: test_framing.c framing.c framing.h
	$(CC) $(CFLAGS) -o $@ test_framing.c framing.c $(LDLIBS)

test: test_framing
	./test_framing

run: study
	./study

sanitize:
	$(CC) -O1 -g -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -o test_framing_san test_framing.c framing.c $(LDLIBS) && ./test_framing_san

clean:
	rm -f study test_framing test_framing_san

.PHONY: all test run sanitize clean
