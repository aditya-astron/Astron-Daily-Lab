# Astron Built this AP
# Project 103 | Embedded firmware | CAN bit timing and oscillator tolerance
# Author: Aditya (aditya-astron)
# Date: 2026-12-14 IST
CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wconversion -Wno-sign-conversion

all: test_can study

test_can: test_can.c can_bt.c can_bt.h
	$(CC) $(CFLAGS) -o $@ test_can.c can_bt.c -lm

study: study.c can_bt.c can_bt.h
	$(CC) $(CFLAGS) -o $@ study.c can_bt.c -lm

test: test_can
	./test_can

run: study
	./study

clean:
	rm -f test_can study

.PHONY: all test run clean
