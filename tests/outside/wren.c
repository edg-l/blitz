// Wren: runs its own tests of the language and its library, and for a timing its benchmarks.
// FLAGS: -I$OUTSIDE/wren/src/include -I$OUTSIDE/wren/src/vm -I$OUTSIDE/wren/src/optional
// WITH: wren/src/vm/wren_compiler.c
// WITH: wren/src/vm/wren_core.c
// WITH: wren/src/vm/wren_debug.c
// WITH: wren/src/vm/wren_primitive.c
// WITH: wren/src/vm/wren_utils.c
// WITH: wren/src/vm/wren_value.c
// WITH: wren/src/vm/wren_vm.c
// WITH: wren/src/optional/wren_opt_meta.c
// WITH: wren/src/optional/wren_opt_random.c
#include "outside.h"
#include <glob.h>
#include <wren.h>

static void write_text(WrenVM *vm, const char *text) {
    // A benchmark says how long it took.
    if (strncmp(text, "elapsed", 7) != 0) fputs(text, stdout);
}

static void write_error(WrenVM *vm, WrenErrorType type, const char *module, int line, const char *message) {
    printf("error %d %d: %s\n", type, line, message);
}

static void run(const char *path) {
    WrenConfiguration configuration;
    wrenInitConfiguration(&configuration);
    configuration.writeFn = write_text;
    configuration.errorFn = write_error;
    configuration.initialHeapSize = 1 << 20;
    WrenVM *vm = wrenNewVM(&configuration);
    size_t size;
    char *text = outside_read(path, &size);
    printf("%s: %d\n", strrchr(path, '/') + 1, wrenInterpret(vm, "main", text));
    free(text);
    wrenFreeVM(vm);
}

int main(int argc, char **argv) {
    static const char *const folders[] = {"core/*/*.wren", "language/*.wren", "language/*/*.wren"};
    for (int i = 0; i < 3; i++) {
        char pattern[300];
        snprintf(pattern, sizeof pattern, OUTSIDE "/wren/test/%s", folders[i]);
        glob_t files;
        glob(pattern, 0, NULL, &files);
        for (size_t j = 0; j < files.gl_pathc; j++) run(files.gl_pathv[j]);
        globfree(&files);
    }
    static const char *const benchmarks[] = {"binary_trees", "delta_blue", "fib", "for", "map_numeric", "method_call"};
    for (int round = argc > 3 ? atoi(argv[3]) : 0; round > 0; round--) {
        char path[300];
        for (int i = 0; i < 6; i++) {
            snprintf(path, sizeof path, OUTSIDE "/wren/test/benchmark/%s.wren", benchmarks[i]);
            run(path);
        }
    }
    return 0;
}
