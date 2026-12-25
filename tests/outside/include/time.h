#pragma once
#include <stddef.h>
typedef long time_t;
typedef long clock_t;
#define CLOCKS_PER_SEC 1000000l
struct tm {
    int tm_sec, tm_min, tm_hour, tm_mday, tm_mon, tm_year, tm_wday, tm_yday, tm_isdst;
    long tm_gmtoff;
    const char *tm_zone;
};
time_t time(time_t *to);
clock_t clock(void);
double difftime(time_t a, time_t b);
time_t mktime(struct tm *parts);
struct tm *localtime(const time_t *time);
struct tm *gmtime(const time_t *time);
size_t strftime(char *to, size_t size, const char *format, const struct tm *parts);
struct timespec {
    long tv_sec, tv_nsec;
};
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
int clock_gettime(int which, struct timespec *to);
struct tm *localtime_r(const time_t *time, struct tm *to);
struct tm *gmtime_r(const time_t *time, struct tm *to);
char *ctime_r(const time_t *time, char *to);
