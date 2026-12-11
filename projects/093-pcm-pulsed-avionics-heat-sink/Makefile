CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: study test_pcm

study: study.cpp pcm.hpp
	$(CXX) $(CXXFLAGS) -o $@ study.cpp

test_pcm: test_pcm.cpp pcm.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_pcm.cpp

test: test_pcm
	./test_pcm

run: study
	./study

clean:
	rm -f study test_pcm

.PHONY: all test run clean
