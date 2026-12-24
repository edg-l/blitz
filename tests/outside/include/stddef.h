// What the outside programs need of the C library's headers, in C that tinyc reads. Its
// own headers use far more of gcc's extensions than any of the programs does.
#pragma once
typedef unsigned long size_t;
typedef long ptrdiff_t;
#define NULL ((void *)0)
