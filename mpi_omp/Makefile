# Requer o wrapper do MPI no PATH (no Fedora: module load mpi/openmpi-x86_64)
CC = mpicc
CFLAGS = -O3 -Wall -Wextra -fopenmp -I../common
LDFLAGS = -lm -fopenmp

SRCS = main.c ../common/tsp.c ../common/ga.c
TARGET = tsp_mpi_omp

all: $(TARGET)

debug: CFLAGS = -g -O0 -Wall -Wextra -fopenmp -I../common
debug: clean $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

.PHONY: all debug clean

clean:
	rm -f $(TARGET)
