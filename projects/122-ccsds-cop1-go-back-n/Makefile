CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -pedantic
SRC = cop1.c linksim.c

all: cop1_study test_cop1

cop1_study: study.c $(SRC) cop1.h linksim.h
	$(CC) $(CFLAGS) -o $@ study.c $(SRC) -lm

test_cop1: test_cop1.c $(SRC) cop1.h linksim.h
	$(CC) $(CFLAGS) -o $@ test_cop1.c $(SRC) -lm

test: test_cop1
	./test_cop1

run: cop1_study
	./cop1_study

clean:
	rm -f cop1_study test_cop1

.PHONY: all test run clean
