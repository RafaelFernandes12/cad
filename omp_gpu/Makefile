# Offload OpenMP para GPU NVIDIA com gcc (pacote gcc-offload-nvptx).
# Com outro compilador, ajuste CC/OFFLOAD (ex.: nvc -mp=gpu, clang
# -fopenmp-targets=nvptx64).
CC = gcc
OFFLOAD = -foffload=nvptx-none
CFLAGS = -O3 -Wall -Wextra -fopenmp $(OFFLOAD) -I../common
LDFLAGS = -lm -fopenmp $(OFFLOAD)

SRCS = main.c ../common/tsp.c ../common/ga.c
TARGET = tsp_omp_gpu

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

.PHONY: all clean

clean:
	rm -f $(TARGET)
