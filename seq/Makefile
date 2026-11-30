CC = gcc
CFLAGS = -O3 -Wall -Wextra -I../common
LDFLAGS = -lm

SRCS = main.c ../common/tsp.c ../common/ga.c
TARGET = tsp_seq

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

clean:
	rm -f $(TARGET)