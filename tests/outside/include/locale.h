#pragma once
#define LC_CTYPE 0
#define LC_NUMERIC 1
#define LC_TIME 2
#define LC_COLLATE 3
#define LC_MONETARY 4
#define LC_ALL 6
// Only the start of glibc's.
struct lconv {
    char *decimal_point;
};
struct lconv *localeconv(void);
char *setlocale(int category, const char *name);
