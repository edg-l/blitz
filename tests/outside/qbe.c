// QBE: a compiler backend, which compiles its own tests for three processors.
// WITH: parts/qbe_util.c
// WITH: qbe/parse.c
// WITH: qbe/abi.c
// WITH: qbe/cfg.c
// WITH: qbe/mem.c
// WITH: qbe/ssa.c
// WITH: qbe/alias.c
// WITH: qbe/load.c
// WITH: qbe/copy.c
// WITH: qbe/fold.c
// WITH: qbe/gvn.c
// WITH: qbe/gcm.c
// WITH: qbe/simpl.c
// WITH: qbe/ifopt.c
// WITH: qbe/live.c
// WITH: qbe/spill.c
// WITH: qbe/rega.c
// WITH: qbe/emit.c
// WITH: qbe/amd64/targ.c
// WITH: qbe/amd64/sysv.c
// WITH: qbe/amd64/isel.c
// WITH: qbe/amd64/emit.c
// WITH: qbe/amd64/winabi.c
// WITH: qbe/arm64/targ.c
// WITH: qbe/arm64/abi.c
// WITH: qbe/arm64/isel.c
// WITH: qbe/arm64/emit.c
// WITH: qbe/rv64/targ.c
// WITH: qbe/rv64/abi.c
// WITH: qbe/rv64/isel.c
// WITH: qbe/rv64/emit.c
#include "outside.h"
#include <glob.h>
#include <setjmp.h>

static jmp_buf done;
#define exit(status) longjmp(done, 1 + (status))
#define main qbe
#include "qbe/main.c"
#undef main
#undef exit

int main(int argc, char **argv) {
    glob_t tests;
    glob(OUTSIDE "/qbe/test/[a-z]*.ssa", 0, NULL, &tests);
    static char *const targets[] = {"amd64_sysv", "arm64", "rv64"};
    for (int target = 0; target < 3 * outside_rounds(argc, argv); target++) {
        // Where a processor cannot have one of the tests, QBE leaves through `exit`.
        volatile size_t next = 0;
        for (; next < tests.gl_pathc; next = next + 1) {
            char *one[] = {"qbe", "-t", targets[target % 3], tests.gl_pathv[next], NULL};
            optind = 1;
            int status = setjmp(done);
            if (status == 0) qbe(4, one);
            if (status > 1) printf("%s: %d\n", strrchr(one[3], '/'), status - 1);
        }
    }
    return 0;
}
