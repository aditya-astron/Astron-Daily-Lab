CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: study test_regolith

study: study.cpp regolith.hpp
	$(CXX) $(CXXFLAGS) -o $@ study.cpp

test_regolith: test_regolith.cpp regolith.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_regolith.cpp

test: test_regolith
	./test_regolith

run: study
	./study

clean:
	rm -f study test_regolith

.PHONY: all test run clean
