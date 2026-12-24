#pragma once
typedef int sig_atomic_t;
#define SIGINT 2
#define SIG_DFL ((void (*)(int))0)
void (*signal(int number, void (*handler)(int)))(int);
