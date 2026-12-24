// tinyexpr on formulas with functions, closures and variables, and on broken ones.
#include "outside.h"
#include "tinyexpr/tinyexpr.c"

static double sum3(double a, double b, double c) { return a + 10 * b + 100 * c; }
static double scaled(void *context, double x) { return *(double *)context * x; }

static const char *formulas[] = {
    "sqrt(5^2+7^2+11^2+(8-2)^2)", "sin(x)*cos(y)-tan(x/y)", "2^3^2 - -4%3", "fac(6)/ncr(6,2)+npr(5,2)",
    "sum3(1, x, y) + scaled(x)", "atan2(y, x) + pow(x, 1.5) + ln(y) + log(100)", "pi*e", "x, y, x*y",
    "floor(-2.5)+ceil(2.2)+abs(-3)+exp(1)", "1+", "(1", "sum3(1,2)", "nothing(3)", "",
};

int main(int argc, char **argv) {
    double x, y, scale = 2.5;
    te_variable variables[] = {
        {"x", &x},
        {"y", &y},
        {"sum3", sum3, TE_FUNCTION3},
        {"scaled", scaled, TE_CLOSURE1, &scale},
    };
    for (int i = 0; i < (int)(sizeof(formulas) / sizeof(formulas[0])); i++) {
        int error = 0;
        te_expr *formula = te_compile(formulas[i], variables, 4, &error);
        printf("%s: %d\n", formulas[i], error);
        if (!formula) continue;
        double sum = 0;
        for (int round = 0; round < 100 * argc; round++) {
            x = 1 + round * 0.25;
            y = 30 - round * 0.05;
            sum += te_eval(formula);
        }
        printf(" %.12g\n", sum);
        te_free(formula);
    }
    return 0;
}
