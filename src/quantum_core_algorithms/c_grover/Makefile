# Makefile for Grover Search C library
# Follows the same pattern as c_exact_trotter/Makefile

CC = gcc
CFLAGS = -O3 -march=native -fPIC -Wall -Wextra -std=c11
CFLAGS += -ffast-math -funroll-loops -ftree-vectorize
CFLAGS += -fopenmp

LDFLAGS = -shared -lm -fopenmp

# Platform detection
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    TARGET = libgrover.so
endif
ifeq ($(UNAME_S),Darwin)
    TARGET = libgrover.dylib
    LDFLAGS += -dynamiclib -undefined dynamic_lookup
    CFLAGS += -Xpreprocessor -fopenmp
    LDFLAGS += -lomp
endif

SRC = grover.c
OBJ = $(SRC:.c=.o)

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(LDFLAGS) -o $@ $^

%.o: %.c grover.h
	$(CC) $(CFLAGS) -c $< -o $@

serial: CFLAGS := $(filter-out -fopenmp,$(CFLAGS))
serial: LDFLAGS := $(filter-out -fopenmp,$(LDFLAGS))
serial: clean all

clean:
	rm -f $(OBJ) $(TARGET)

test: $(TARGET)
	@echo "Library compiled successfully: $(TARGET)"
	@file $(TARGET)
	@echo "Size: $$(du -h $(TARGET) | cut -f1)"

symbols: $(TARGET)
	@echo "=== Exported symbols ==="
	@nm -D $(TARGET) | grep " T " | sort

.PHONY: all clean serial test symbols
