#pragma once
#include <sys/types.h>
#include <time.h>
struct stat {
    unsigned long st_dev, st_ino, st_nlink;
    unsigned st_mode, st_uid, st_gid, pad;
    long st_rdev, st_size, st_blksize, st_blocks;
    struct timespec st_atim, st_mtim, st_ctim;
    long rest[3];
};
#define st_mtime st_mtim.tv_sec
int stat(const char *path, struct stat *to);
