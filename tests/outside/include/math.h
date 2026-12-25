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
double trunc(double x);
double round(double x);
double cbrt(double x);
double hypot(double x, double y);
double fmin(double x, double y);
double fmax(double x, double y);
double exp2(double x);
double expm1(double x);
double log1p(double x);
double asinh(double x);
double acosh(double x);
double atanh(double x);
double modf(double x, double *whole);
double rint(double x);
long lrint(double x);
double scalbn(double x, int by);
float sqrtf(float x);
float fabsf(float x);
float floorf(float x);
#define M_PI 3.14159265358979323846
#define isnan(x) ((x) != (x))
#define isinf(x) (fabs(x) == INFINITY)
#define isfinite(x) (fabs(x) < INFINITY)
#define signbit(x) (({ union { double d; long l; } u_ = {(x)}; u_.l < 0; }))
