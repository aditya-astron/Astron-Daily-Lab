# Astron Built this AP
# Project 127 | Algorithmic problem solving | Energy-optimal lunar rover traverse with regenerative braking
# Author: Aditya (aditya-astron)
# Date: 2026-12-26 IST

CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: study test_traverse

study: study.cpp traverse.hpp terrain.hpp
	$(CXX) $(CXXFLAGS) -o $@ study.cpp

test_traverse: test_traverse.cpp traverse.hpp terrain.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_traverse.cpp

test: test_traverse
	./test_traverse

run: study
	./study

clean:
	rm -f study test_traverse routes.csv

.PHONY: all test run clean
