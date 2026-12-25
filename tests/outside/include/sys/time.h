#pragma once
#include <time.h>
struct timeval {
    long tv_sec, tv_usec;
};
int gettimeofday(struct timeval *to, void *zone);
