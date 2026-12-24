#pragma once
#include <stddef.h>
typedef struct FILE FILE;
FILE *fopen(const char *path, const char *mode);
size_t fread(void *to, size_t size, size_t count, FILE *file);
int fclose(FILE *file);
int snprintf(char *to, size_t size, const char *format, ...);
int printf(const char *format, ...);
int puts(const char *text);
int putchar(int byte);
