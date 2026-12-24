// What CoreMark asks of the system it runs on. The clock stands still, so that what it
// prints depends on nothing but its results.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#define MAIN_FUNC_NAME coremark
#define HAS_FLOAT 0
#define HAS_STDIO 1
#define HAS_PRINTF 1
#define COMPILER_VERSION "any"
#define COMPILER_FLAGS "any"
#define MEM_LOCATION "STACK"
#define SEED_METHOD SEED_VOLATILE
#define MEM_METHOD MEM_STACK
#define MULTITHREAD 1
#define MAIN_HAS_NOARGC 0
#define MAIN_HAS_NORETURN 0
#define align_mem(x) (void *)(4 + (((ee_ptr_int)(x) - 1) & ~3))
typedef int16_t ee_s16;
typedef uint16_t ee_u16;
typedef int32_t ee_s32;
typedef uint8_t ee_u8;
typedef uint32_t ee_u32;
typedef uintptr_t ee_ptr_int;
typedef size_t ee_size_t;
typedef uint32_t CORE_TICKS;
typedef struct {
    ee_u8 portable_id;
} core_portable;
extern ee_u32 default_num_contexts;
void portable_init(core_portable *port, int *argc, char *argv[]);
void portable_fini(core_portable *port);
