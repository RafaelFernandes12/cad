CC = gcc
CFLAGS = -O3 -Wall -Wextra -I../common
LDFLAGS = -lm

SRCS = main.c ../common/tsp.c ../common/ga.c
TARGET = main

all: $(TARGET)

debug: CFLAGS = -g -O0 -Wall -Wextra -I../common
debug: clean $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

.PHONY: all debug clean

clean:
	rm -f $(TARGET)
