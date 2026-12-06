# Astron Built this AP
# Project 082 | Spacecraft power systems | Partially shaded solar string and global MPPT
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic

all: test_pv study

test_pv: test_pv.cpp pv.cpp pv.h
	$(CXX) $(CXXFLAGS) -o $@ test_pv.cpp pv.cpp

study: study.cpp pv.cpp pv.h
	$(CXX) $(CXXFLAGS) -o $@ study.cpp pv.cpp

test: test_pv
	./test_pv

run: study
	./study

clean:
	rm -f test_pv study

.PHONY: all test run clean
