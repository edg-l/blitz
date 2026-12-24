#pragma once
#include <stddef.h>
void *malloc(size_t size);
void *calloc(size_t count, size_t size);
void *realloc(void *old, size_t size);
void free(void *memory);
int abs(int value);
void exit(int status);
double strtod(const char *text, char **end);
long strtol(const char *text, char **end, int base);
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
char *getenv(const char *name);
int system(const char *command);
void abort(void);
