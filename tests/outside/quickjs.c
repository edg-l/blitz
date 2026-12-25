// QuickJS: runs its own tests of the language, and a few loads of work.
// FLAGS: -D_GNU_SOURCE -DCONFIG_VERSION="any"
// WITH: quickjs/quickjs.c
// WITH: quickjs/dtoa.c
// WITH: quickjs/libregexp.c
// WITH: quickjs/libunicode.c
// WITH: quickjs/cutils.c
#include "outside.h"
#include "quickjs/quickjs.h"

static JSValue print(JSContext *ctx, JSValueConst this, int count, JSValueConst *values) {
    for (int i = 0; i < count; i++) {
        const char *text = JS_ToCString(ctx, values[i]);
        printf("%s%s", i ? " " : "", text ? text : "?");
        JS_FreeCString(ctx, text);
    }
    putchar('\n');
    return JS_UNDEFINED;
}

static JSValue collect(JSContext *ctx, JSValueConst this, int count, JSValueConst *values) {
    JS_RunGC(JS_GetRuntime(ctx));
    return JS_UNDEFINED;
}

static const char before[] =
    "var console = {log: print}, std = {gc: gc}, os = {platform: 'linux', setTimeout: function () {}};\n";
static const char work[] =
    "function sieve(n) { var a = new Uint8Array(n), c = 0; for (var i = 2; i < n; i++) { if (a[i]) continue; c++;"
    " for (var j = i * 2; j < n; j += i) a[j] = 1; } return c; }\n"
    "class V { constructor(x, y) { this.x = x; this.y = y; } add(o) { return new V(this.x + o.x, this.y - o.y); } }\n"
    "function vectors(n) { let v = new V(0.5, 1); for (let i = 0; i < n; i++) v = v.add(new V(i, i / 3)); return v.x + v.y; }\n"
    "function words(n) { const m = new Map(); let s = 7; for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) % 2147483648;"
    " const k = 'w' + s % 500; m.set(k, (m.get(k) || 0) + 1); }"
    " return [...m].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, 5).join(); }\n"
    "function text(n) { let s = ''; for (let i = 0; i < n; i++) s += String.fromCharCode(97 + i * i % 26);"
    " return s.replace(/([aeiou])(.)/g, '$2$1').match(/[^a-m]{2,}/g).length; }\n"
    "function* count(n) { for (let i = 0; i < n; i++) yield i ** 2; }\n"
    "let total = 0; for (const x of count(20000)) total += x;\n"
    "let big = 1n; for (let i = 1n; i < 200n; i++) big *= i;\n"
    "print(sieve(200000), vectors(50000), words(50000), text(30000), total, big % 1000000007n,"
    " JSON.stringify(JSON.parse('{\"a\":[1,2.5e3,null,true,\"\\u00e9\"]}')), Math.sin(1).toFixed(12));\n";

static int run(const char *name, const char *text, size_t size) {
    JSRuntime *runtime = JS_NewRuntime();
    JS_SetMaxStackSize(runtime, 0);
    JSContext *ctx = JS_NewContext(runtime);
    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "print", JS_NewCFunction(ctx, print, "print", 1));
    JS_SetPropertyStr(ctx, global, "gc", JS_NewCFunction(ctx, collect, "gc", 0));
    JS_FreeValue(ctx, global);
    JS_FreeValue(ctx, JS_Eval(ctx, before, sizeof before - 1, "before", JS_EVAL_TYPE_GLOBAL));
    JSValue result = JS_Eval(ctx, text, size, name, JS_EVAL_TYPE_GLOBAL);
    int failed = JS_IsException(result);
    JSContext *other;
    while (!failed && JS_ExecutePendingJob(runtime, &other) > 0) {}
    if (failed) {
        JSValue exception = JS_GetException(ctx);
        JSValue stack = JS_GetPropertyStr(ctx, exception, "stack");
        const char *said = JS_ToCString(ctx, exception), *where = JS_ToCString(ctx, stack);
        printf("%s\n%s", said, where);
        JS_FreeCString(ctx, said);
        JS_FreeCString(ctx, where);
        JS_FreeValue(ctx, stack);
        JS_FreeValue(ctx, exception);
    }
    printf("%s: %s\n", name, failed ? "failed" : "done");
    JS_FreeValue(ctx, result);
    JS_FreeContext(ctx);
    JS_FreeRuntime(runtime);
    return failed;
}

int main(int argc, char **argv) {
    static const char *const tests[] = {"language", "builtin", "closure", "loop", "bigint"};
    int failed = 0;
    for (size_t i = 0; i < sizeof tests / sizeof *tests; i++) {
        char path[300];
        snprintf(path, sizeof path, OUTSIDE "/quickjs/tests/test_%s.js", tests[i]);
        size_t size;
        char *text = outside_read(path, &size);
        failed += run(tests[i], text, size);
        free(text);
    }
    for (int round = outside_rounds(argc, argv); round > 0; round--) failed += run("work", work, sizeof work - 1);
    return failed;
}
