#pragma once
extern char *optarg;
extern int optind;
int getopt(int count, char *const *arguments, const char *options);
