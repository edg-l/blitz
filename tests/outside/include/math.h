#pragma once
#define NAN (0.0 / 0.0)
#define INFINITY (1.0 / 0.0)
double acos(double x);
double asin(double x);
double atan(double x);
double atan2(double y, double x);
double ceil(double x);
double cos(double x);
double cosh(double x);
double exp(double x);
double fabs(double x);
double floor(double x);
double fmod(double x, double y);
double log(double x);
double log10(double x);
double pow(double x, double y);
double sin(double x);
double sinh(double x);
double sqrt(double x);
double tan(double x);
double tanh(double x);
double frexp(double x, int *exponent);
double ldexp(double x, int exponent);
#define HUGE_VAL INFINITY
double log2(double x);
