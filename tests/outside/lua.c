// Lua: the interpreter as one file, and its own test suite.
#define MAKE_LIB
#define LUA_CORE
#define LUA_LIB
// The interpreter loop is a `switch`, not gcc's `goto` to a computed label.
#define LUA_USE_JUMPTABLE 0
#include "lua/luaconf.h"
// The original has a `long double`, which tinyc does not.
#undef LUAI_MAXALIGN
#define LUAI_MAXALIGN lua_Number n; void *s; lua_Integer i; long l
#include "lua/onelua.c"

// As `all.lua` runs them: without what depends on the system or takes long, and most of them
// from the bytecode that `string.dump` gives.
static const char *const files[] = {
    "gc",        "db",      "calls",  "strings", "literals", "tpack",   "attrib", "gengc",
    "locals",    "constructs", "code", "cstack", "nextvar",  "pm",      "utf8",   "api",
    "memerr",    "events",  "vararg", "closure", "coroutine", "goto",   "errors", "math",
    "sort",      "bitwise", "verybig", "files",
};
static const char runner[] =
    "local folder, name = ...\n"
    "_soft, _port, _nomsg = true, true, true\n"
    "Message = function () end\n"
    "ARG = {}\n"
    "local write = io.write\n"
    "if name == 'files' then\n"  // It prints the time.
    "  io.write = function (...)\n"
    "    return io.output() == io.stdout and io.stdout or write(...)\n"
    "  end\n"
    "end\n"
    "package.path = folder .. '?.lua'\n"
    "local test = assert(loadfile(folder .. name .. '.lua'))\n"
    "if name ~= 'gc' and name ~= 'strings' and name ~= 'literals' then\n"
    "  test = assert(load(string.dump(test, name == 'code' or name == 'goto' or name == 'sort')))\n"
    "end\n"
    "local result = test()\n"
    "return type(result) == 'number' and result or 'done'\n";

// `print`, which some tests need to be a C function.
static int say_nothing(lua_State *L) { return 0; }

int main(void) {
    int failed = 0;
    for (size_t i = 0; i < sizeof files / sizeof *files; i++) {
        lua_State *L = luaL_newstate();
        luaL_openlibs(L);
        lua_register(L, "print", say_nothing);
        int status = luaL_loadstring(L, runner);
        lua_pushstring(L, OUTSIDE "/lua/testes/");
        lua_pushstring(L, files[i]);
        if (status == LUA_OK) status = lua_pcall(L, 2, 1, 0);
        printf("%s: %s\n", files[i], luaL_tolstring(L, -1, NULL));
        failed += status != LUA_OK;
        lua_close(L);
    }
    return failed;
}
