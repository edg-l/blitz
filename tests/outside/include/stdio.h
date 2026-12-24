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
#define EOF (-1)
#define BUFSIZ 8192
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#define _IOFBF 0
#define _IOLBF 1
#define _IONBF 2
extern FILE *stdin, *stdout, *stderr;
int fprintf(FILE *file, const char *format, ...);
size_t fwrite(const void *from, size_t size, size_t count, FILE *file);
int fputs(const char *text, FILE *file);
char *fgets(char *to, int size, FILE *file);
int getc(FILE *file);
int ungetc(int byte, FILE *file);
int feof(FILE *file);
int ferror(FILE *file);
void clearerr(FILE *file);
int fflush(FILE *file);
int setvbuf(FILE *file, char *buffer, int mode, size_t size);
int fseek(FILE *file, long offset, int from);
long ftell(FILE *file);
FILE *freopen(const char *path, const char *mode, FILE *file);
FILE *tmpfile(void);
#define L_tmpnam 20
char *tmpnam(char *to);
int remove(const char *path);
int rename(const char *from, const char *to);
