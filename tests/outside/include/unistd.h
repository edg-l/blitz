#pragma once
#include <sys/types.h>
int fork(void);
int execvp(const char *path, char *const *arguments);
int unlink(const char *path);
int close(int file);
void _exit(int status);
