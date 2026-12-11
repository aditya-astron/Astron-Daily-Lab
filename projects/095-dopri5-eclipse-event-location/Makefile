CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: study test_eclipse

study: study.cpp eclipse.hpp
	$(CXX) $(CXXFLAGS) -o $@ study.cpp

test_eclipse: test_eclipse.cpp eclipse.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_eclipse.cpp

test: test_eclipse
	./test_eclipse

run: study
	./study

clean:
	rm -f study test_eclipse

.PHONY: all test run clean
