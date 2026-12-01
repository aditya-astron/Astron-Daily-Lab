# Astron Built this AP
# Project 075 | Electronics / Embedded firmware | NTC thermistor telemetry chain
# Author: Aditya (aditya-astron)
# Date: 2026-12-01 IST
CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wconversion -Wno-sign-conversion
SRC = ntc.c lut.c
HDR = ntc.h lut.h

all: test_ntc study

test_ntc: test_ntc.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ test_ntc.c $(SRC) -lm

study: study.c $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ study.c $(SRC) -lm

test: test_ntc
	./test_ntc

run: study
	./study

clean:
	rm -f test_ntc study

.PHONY: all test run clean
