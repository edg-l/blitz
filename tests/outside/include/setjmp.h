#pragma once
typedef long jmp_buf[25];
int _setjmp(jmp_buf state) __attribute__((returns_twice));
#define setjmp(state) _setjmp(state)
void longjmp(jmp_buf state, int value) __attribute__((noreturn));
