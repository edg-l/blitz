// What the drivers share: input that is the same everywhere, and a digest to print.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t outside_state = 1;

// The next number of a linear congruential generator.
static uint32_t outside_random(void) {
    outside_state = outside_state * 1664525u + 1013904223u;
    return outside_state >> 8;
}

// Bytes with runs and repeats in them, as text and images have.
static void outside_fill(uint8_t *to, size_t size) {
    size_t i = 0;
    while (i < size) {
        uint32_t kind = outside_random() % 4;
        size_t run = 1 + outside_random() % 40;
        uint8_t byte = outside_random();
        size_t back = 1 + outside_random() % 300;
        for (size_t j = 0; j < run && i < size; j++, i++) {
            if (kind == 0) to[i] = byte;
            else if (kind == 1 && i >= back) to[i] = to[i - back];
            else if (kind == 2) to[i] = 'a' + (byte + j) % 26;
            else to[i] = outside_random();
        }
    }
}

// Prints a digest of `bytes` (FNV-1a).
static void outside_show(const char *what, const uint8_t *bytes, size_t size) {
    uint64_t digest = 14695981039346656037ul;
    for (size_t i = 0; i < size; i++) digest = (digest ^ bytes[i]) * 1099511628211ul;
    printf("%s %lu %016lx\n", what, size, digest);
}

// How often to repeat the work: once, or as the third argument says, for a timing.
static int outside_rounds(int argc, char **argv) { return argc > 3 ? atoi(argv[3]) : 1; }

// The bytes of the file `path` with a zero behind them.
static char *outside_read(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        printf("cannot read %s\n", path);
        exit(3);
    }
    fseek(file, 0, SEEK_END);
    *size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *bytes = malloc(*size + 1);
    *size = fread(bytes, 1, *size, file);
    bytes[*size] = 0;
    fclose(file);
    return bytes;
}
