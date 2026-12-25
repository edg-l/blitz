#pragma once
#include <stddef.h>
typedef struct {
    size_t gl_pathc;
    char **gl_pathv;
    size_t gl_offs;
    long rest[6];
} glob_t;
int glob(const char *pattern, int flags, int (*error)(const char *, int), glob_t *to);
void globfree(glob_t *of);
