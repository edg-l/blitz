// Types and calls of glibc, whose sizes these have.
#pragma once
#include <time.h>
typedef union {
    char bytes[40];
    long align;
} pthread_mutex_t;
typedef union {
    char bytes[48];
    long align;
} pthread_cond_t;
typedef int pthread_condattr_t;
#define PTHREAD_MUTEX_INITIALIZER {{0}}
int pthread_mutex_lock(pthread_mutex_t *mutex);
int pthread_mutex_unlock(pthread_mutex_t *mutex);
int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *with);
int pthread_cond_destroy(pthread_cond_t *cond);
int pthread_cond_signal(pthread_cond_t *cond);
int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex);
int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *until);
int pthread_condattr_init(pthread_condattr_t *with);
int pthread_condattr_destroy(pthread_condattr_t *with);
int pthread_condattr_setclock(pthread_condattr_t *with, int clock);
