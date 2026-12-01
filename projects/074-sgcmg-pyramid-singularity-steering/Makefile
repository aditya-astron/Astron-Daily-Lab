CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pedantic

all: study test_cmg

study: study.cpp cmg.hpp fiber.hpp sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ study.cpp

test_cmg: test_cmg.cpp cmg.hpp fiber.hpp sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_cmg.cpp

test: test_cmg
	./test_cmg

run: study
	./study

clean:
	rm -f study test_cmg

.PHONY: all test run clean
