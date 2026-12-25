#pragma once
#include <stddef.h>
void *memcpy(void *to, const void *from, size_t size);
void *memmove(void *to, const void *from, size_t size);
void *memset(void *to, int byte, size_t size);
int memcmp(const void *a, const void *b, size_t size);
size_t strlen(const char *text);
int strcmp(const char *a, const char *b);
int strncmp(const char *a, const char *b, size_t size);
char *strcpy(char *to, const char *from);
char *strchr(const char *text, int byte);
char *strrchr(const char *text, int byte);
void *memchr(const void *bytes, int byte, size_t size);
char *strstr(const char *text, const char *part);
char *strpbrk(const char *text, const char *bytes);
size_t strspn(const char *text, const char *bytes);
size_t strcspn(const char *text, const char *bytes);
char *strcat(char *to, const char *from);
int strcoll(const char *a, const char *b);
char *strerror(int number);
size_t strnlen(const char *text, size_t size);
char *strdup(const char *text);
char *strndup(const char *text, size_t size);
char *strncpy(char *to, const char *from, size_t size);
char *strncat(char *to, const char *from, size_t size);
char *strtok(char *text, const char *bytes);
