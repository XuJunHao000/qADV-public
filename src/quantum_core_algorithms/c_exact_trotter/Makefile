# Makefile for Exact Trotter C library
# OpenMP enabled by default for high-performance parallel execution

CC = gcc
CFLAGS = -O3 -march=native -fPIC -Wall -Wextra -std=c11
CFLAGS += -ffast-math -funroll-loops -ftree-vectorize
CFLAGS += -fopenmp  # OpenMP enabled by default

LDFLAGS = -shared -lm -fopenmp

# Platform detection
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    TARGET = libexact_trotter.so
endif
ifeq ($(UNAME_S),Darwin)
    TARGET = libexact_trotter.dylib
    LDFLAGS += -dynamiclib -undefined dynamic_lookup
    # macOS: use brew's libomp if available
    CFLAGS += -Xpreprocessor -fopenmp
    LDFLAGS += -lomp
endif

# Source and object files
SRC = exact_trotter.c
OBJ = $(SRC:.c=.o)

# Default target
all: $(TARGET)

# Build shared library
$(TARGET): $(OBJ)
	$(CC) $(LDFLAGS) -o $@ $^

# Compile source files
%.o: %.c exact_trotter.h
	$(CC) $(CFLAGS) -c $< -o $@

# Build without OpenMP (for debugging)
serial: CFLAGS := $(filter-out -fopenmp,$(CFLAGS))
serial: LDFLAGS := $(filter-out -fopenmp,$(LDFLAGS))
serial: clean all

# Build with compile-time DEBUG output (deprecated, use TROTTER_DEBUG=1 at runtime)
debug: CFLAGS += -DDEBUG -g
debug: clean all
	@echo "Built debug version with DEBUG macro enabled"

# Unit tests for cache optimization
TEST_DIR = ../../../test
test_cache: $(TEST_DIR)/test_exact_trotter_cache_optimization.c exact_trotter.c exact_trotter.h
	$(CC) $(CFLAGS) -I. -o $@ $(TEST_DIR)/test_exact_trotter_cache_optimization.c exact_trotter.c -lm -fopenmp
	@echo "Running cache optimization tests..."
	./$@

# Clean build artifacts
clean:
	rm -f $(OBJ) $(TARGET) test_cache

# Test compilation
test: $(TARGET)
	@echo "Library compiled successfully: $(TARGET)"
	@file $(TARGET)
	@echo "Size: $$(du -h $(TARGET) | cut -f1)"
	@echo "OpenMP symbols:"
	@nm $(TARGET) | grep -i omp || echo "  (none found - serial build)"

# Show exported symbols
symbols: $(TARGET)
	@echo "=== Exported symbols ==="
	@nm -D $(TARGET) | grep " T " | sort

.PHONY: all clean serial debug test test_cache symbols
