// An atomic type is the plain one, which each of these accesses as gcc's built-ins do.
#pragma once
#define _Atomic(type) type
#define atomic_load(from) __atomic_load_n(from, 5)
#define atomic_store(to, value) __atomic_store_n(to, value, 5)
#define atomic_exchange(at, value) __atomic_exchange_n(at, value, 5)
#define atomic_fetch_add(at, value) __atomic_fetch_add(at, value, 5)
#define atomic_fetch_sub(at, value) __atomic_fetch_sub(at, value, 5)
#define atomic_fetch_and(at, value) __atomic_fetch_and(at, value, 5)
#define atomic_fetch_or(at, value) __atomic_fetch_or(at, value, 5)
#define atomic_fetch_xor(at, value) __atomic_fetch_xor(at, value, 5)
#define atomic_compare_exchange_strong(at, from, to) __atomic_compare_exchange_n(at, from, to, 0, 5, 5)
