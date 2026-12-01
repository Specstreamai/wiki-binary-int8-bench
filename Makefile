CC ?= gcc
CFLAGS = -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra

all: libhamming_rescore.so

libhamming_rescore.so: hamming_rescore.c
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f libhamming_rescore.so
