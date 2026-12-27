#!/usr/bin/env python3
"""Generate programs that use what C has only as extensions, with their answer.

Integers of 128 bits, which are two registers with a carry between them; the overflow
built-ins, which read the flags of the operation itself; the bit built-ins and rotates; arrays
whose length is known at run time, which move the stack pointer; and `goto` to an address from
a table. It goes wrong where a carry is lost or something changes the flags on the way, where a
half of a value is taken for the other, and where a slot is reached from a stack pointer that
has moved. Small copies of memory too, which are loads and stores of whatever width covers them,
through a function that is always inlined and told by a constant what to do.

Free of undefined behavior by construction: arithmetic is on unsigned values, shifts are by less
than the width, divisors have a bit set, a signed division is by a positive number, the scans
get a value with a bit set, and lengths, indices and rounds are masked into bounds. The bytes copied lie in one array, and
only `memmove` is given two places in it.
"""
import random
import swarm

from gen_main import main

# Name in the program, width, whether it is signed.
TYPES = {
    "s8": ("signed char", 8, True), "u8": ("unsigned char", 8, False),
    "s16": ("short", 16, True), "u16": ("unsigned short", 16, False),
    "s32": ("int", 32, True), "u32": ("unsigned int", 32, False),
    "s64": ("long", 64, True), "u64": ("unsigned long", 64, False),
    "s128": ("__int128", 128, True), "u128": ("unsigned __int128", 128, False),
}
WORD = (1 << 64) - 1
# In the array that is copied in.
BYTES = 96


def wrap(value, ty):
    _, width, signed = TYPES[ty]
    value &= (1 << width) - 1
    return value - (1 << width) if signed and value >> (width - 1) else value


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        # Rolled apart from the rest.
        self.library = random.Random(f"library {seed}")
        self.count = 0

    def literal(self, value):
        """A constant of type `u128`."""
        value &= (1 << 128) - 1
        if value <= WORD:
            return f"(u128){value}ul"
        return f"((u128){value >> 64}ul << 64 | {value & WORD}ul)"

    def number(self, width):
        r = self.r
        return r.choice([r.getrandbits(width), r.getrandbits(8), 1 << r.randrange(width), (1 << width) - 1,
                         (1 << width - 1) - 1, r.getrandbits(max(1, width // 2))])

    def operand(self, ty):
        """A value converted to `ty`, as C and as a function of the variables."""
        if self.r.random() < 0.15:
            k = self.number(TYPES[ty][1])
            return f"(({ty}){self.literal(k)})", lambda env: wrap(k, ty)
        name = self.r.choice(self.names)
        return f"(({ty}){name})", lambda env: wrap(env[name], ty)

    def fresh(self, ty):
        name = f"v{len(self.names)}"
        self.names.append(name)
        self.declared.append(f"{ty} {name} = 0;")
        self.types[name] = ty
        return name

    def target(self, ty):
        """A variable to assign to, of type `ty`."""
        same = [n for n in self.names if self.types[n] == ty and n not in self.fixed]
        return self.r.choice(same) if same and self.r.random() < 0.5 else self.fresh(ty)

    def wide(self):
        r = self.r
        ty = r.choice(["u128", "u128", "u128", "u64", "u32"])
        width = TYPES[ty][1]
        signed = "s" + ty[1:]
        (a, x), (b, y) = self.operand(ty), self.operand(ty)
        k = r.randrange(width)
        kind = r.choice(["+", "+", "-", "-", "*", "&", "|", "^", "<<", ">>", "sar", "by", "/", "%", "sdiv", "smod", "neg", "not", "product", "pick", "float"])
        if kind in ("+", "-", "*", "&", "|", "^"):
            f = {"+": int.__add__, "-": int.__sub__, "*": int.__mul__, "&": int.__and__, "|": int.__or__, "^": int.__xor__}[kind]
            text, run = f"{a} {kind} {b}", lambda e: f(x(e), y(e))
        elif kind == "<<":
            text, run = f"{a} << {k}", lambda e: x(e) << k
        elif kind == ">>":
            text, run = f"{a} >> {k}", lambda e: x(e) >> k
        elif kind == "sar":
            text, run = f"({ty})(({signed}){a} >> {k})", lambda e: wrap(x(e), signed) >> k
        elif kind == "by":
            n, by = self.operand("u32")
            op = r.choice(["<<", ">>"])
            text = f"{a} {op} (int)({n} & {width - 1}u)"
            run = lambda e: x(e) << (by(e) & width - 1) if op == "<<" else x(e) >> (by(e) & width - 1)
        elif kind in ("/", "%"):
            text = f"{a} {kind} ({b} | 1)"
            run = lambda e: x(e) // (y(e) | 1) if kind == "/" else x(e) % (y(e) | 1)
        elif kind in ("sdiv", "smod"):
            # The divisor is positive, and C rounds to zero.
            by = f"({signed})({b} >> 1 | 1)"

            def run(e):
                n, d = wrap(x(e), signed), y(e) >> 1 | 1
                q = abs(n) // d * (-1 if n < 0 else 1)
                return q if kind == "sdiv" else n - q * d
            text = f"({ty})(({signed}){a} {'/' if kind == 'sdiv' else '%'} {by})"
        elif kind == "neg":
            text, run = f"-{a}", lambda e: -x(e)
        elif kind == "not":
            text, run = f"~{a}", lambda e: ~x(e)
        elif kind == "product":
            half = r.choice(["u64", "s64", "u32", "s32"])
            full = half[0] + "128"
            (a, x), (b, y) = self.operand(half), self.operand(half)
            text, run = f"({ty})(({full}){a} * {b})", lambda e: x(e) * y(e)
        elif kind == "pick":
            test, holds = self.test()
            text, run = f"{test} ? {a} : {b}", lambda e: x(e) if holds(e) else y(e)
        else:
            # Below 2^53 a double holds every integer.
            text, run = f"({ty})(double)({a} & 1048575u)", lambda e: x(e) & 1048575
        to = self.target(ty)
        return [f"{to} = {text};"], self.sets(to, run)

    def sets(self, to, run):
        ty = self.types[to]

        def step(env):
            env[to] = wrap(run(env), ty)
        return step

    def test(self):
        ty = self.r.choice(["u128", "s128", "s128", "u64", "s64", "s32", "u8"])
        (a, x), (b, y) = self.operand(ty), self.operand(ty)
        op = self.r.choice(["<", "<=", ">", ">=", "==", "!=", "!"])
        if op == "!":
            return f"(!{a})", lambda e: x(e) == 0
        f = {"<": int.__lt__, "<=": int.__le__, ">": int.__gt__, ">=": int.__ge__, "==": int.__eq__, "!=": int.__ne__}[op]
        return f"({a} {op} {b})", lambda e: f(x(e), y(e))

    def overflow(self):
        r = self.r
        narrow = [t for t in TYPES if TYPES[t][1] <= 64]
        ty = r.choice(narrow)
        # Mostly all of one type, which is the case that reads the flags.
        left, right = (ty, ty) if r.random() < 0.7 else (r.choice(narrow), r.choice(narrow))
        (a, x), (b, y) = self.operand(left), self.operand(right)
        name, f = r.choice([("add", int.__add__), ("sub", int.__sub__), ("mul", int.__mul__)])
        to = self.target(ty)
        call = f"__builtin_{name}_overflow({a}, {b}, &{to})"

        def lost(e):
            exact = f(x(e), y(e))
            e[to] = wrap(exact, ty)
            return exact != e[to]
        if r.random() < 0.5:
            def branch(e):
                if lost(e):
                    e["h"] = (e["h"] ^ wrap(e[to], "u64")) + 1 & WORD
            return [f"if ({call}) {{", f"    h = (h ^ (u64){to}) + 1;", "}"], branch

        def count(e):
            e["h"] = e["h"] * 3 + lost(e) & WORD
        return [f"h = h * 3 + (u64){call};"], count

    def bits(self):
        r = self.r
        ty = r.choice(["u32", "u64"])
        width, suffix = TYPES[ty][1], "l" if ty == "u64" else ""
        a, x = self.operand(ty)
        kind = r.choice(["ctz", "clz", "popcount", "parity", "ffs", "bswap", "rotl", "rotr"])
        kind = "abs" if self.library.random() < 0.1 else kind
        if kind in ("ctz", "clz"):
            text = f"__builtin_{kind}{suffix}({a} | {1 if kind == 'clz' else 1 << width - 1}u{suffix})"
            run = (lambda e: width - (x(e) | 1).bit_length()) if kind == "clz" else (lambda e: next(i for i in range(width) if (x(e) | 1 << width - 1) >> i & 1))
        elif kind == "abs":
            # The least number has none.
            text = f"{'l' if suffix else ''}abs(({'s' + ty[1:]}){a} | 1)"
            run = lambda e: abs(wrap(x(e) | 1, "s" + ty[1:]))
        elif kind == "popcount":
            text, run = f"__builtin_popcount{suffix}({a})", lambda e: x(e).bit_count()
        elif kind == "parity":
            text, run = f"__builtin_parity{suffix}({a})", lambda e: x(e).bit_count() & 1
        elif kind == "ffs":
            text = f"__builtin_ffs{suffix}(({'s' + ty[1:]}){a})"
            run = lambda e: (x(e) & -x(e)).bit_length()
        elif kind == "bswap":
            size = r.choice([16, 32, 64])
            a, x = self.operand(f"u{size}")
            text, run = f"__builtin_bswap{size}({a})", lambda e: int.from_bytes(x(e).to_bytes(size // 8, "little"), "big")
        else:
            n, by = self.operand("u32")
            up, down = ("<<", ">>") if kind == "rotl" else (">>", "<<")
            n = f"({n} & {width - 1}u)"
            text = f"({a} {up} {n} | {a} {down} (-{n} & {width - 1}u))"

            def run(e):
                k = by(e) % width
                k = k if kind == "rotl" else -k % width
                return wrap(x(e) << k | x(e) >> (width - k), ty)
        to = self.target(r.choice([ty, ty, "u128", "u8"]))
        return [f"{to} = ({self.types[to]}){text};"], self.sets(to, run)

    def array(self):
        """An array as long as a value says, filled and read back, with a call in between."""
        self.count += 1
        ty, at = self.r.choice(["u8", "u32", "u64", "u128"]), self.count
        n, length = self.operand("u32")
        (a, x), (b, y) = self.operand(ty), self.operand("u64")
        most = self.r.choice([7, 31, 63])
        lines = ["{", f"    int n{at} = (int)({n} & {most}u) + 1;", f"    {ty} a{at}[n{at}];",
                 f"    for (int k = 0; k < n{at}; k++) {{", f"        a{at}[k] = ({ty})({a} + ({ty})k * ({ty})k);", "    }",
                 f"    h = mix(h, (u128)a{at}[(int)({b} % (u64)n{at})] + sizeof a{at});", "}"]

        def run(e):
            size = (length(e) & most) + 1
            k = y(e) % size
            e["h"] = mix(e["h"], wrap(x(e) + k * k, ty) + size * TYPES[ty][1] // 8)
        return lines, run

    def jump(self):
        """One of a few steps, chosen by a value through a table of labels."""
        self.count += 1
        at, n = self.count, self.r.choice([2, 4, 8])
        which, chosen = self.operand("u32")
        lines = ["{", f"    static void *to{at}[{n}] = {{{', '.join(f'&&l{at}_{i}' for i in range(n))}}};", f"    goto *to{at}[{which} & {n - 1}u];"]
        steps = []
        for i in range(n):
            body, run = self.r.choice([self.wide, self.bits, self.overflow])()
            falls = self.r.random() < 0.25 and i + 1 < n
            steps.append((run, falls))
            lines += [f"    l{at}_{i}:;", *["    " + line for line in body]] + ([] if falls else [f"    goto done{at};"])
        lines += [f"    done{at}:;", "}"]

        def run(e):
            for step, falls in steps[chosen(e) & n - 1:]:
                step(e)
                if not falls:
                    break
        return lines, run

    def copy(self):
        """Bytes written, moved, set or read back at any offset."""
        r = self.r
        kind = r.choice(["write", "write", "move", "set", "read", "read", "length"])
        if kind == "length":
            text = "".join(r.choice("abc") for _ in range(r.randrange(12)))
            return [f'h = h * 5 + length("{text}");'], lambda e: e.update(h=e["h"] * 5 + len(text) & WORD)
        if kind in ("write", "read"):
            ty = r.choice(["u8", "s16", "u32", "u64", "s64", "u128"])
            size = TYPES[ty][1] // 8
            at = r.randrange(BYTES - size + 1)
            if kind == "read":
                to = self.target(ty)
                run = self.sets(to, lambda e: int.from_bytes(e["m"][at:at + size], "little"))
                return ["{", f"    {ty} part;", f"    move(&part, m + {at}, sizeof part, 0);", f"    {to} = part;", "}"], run
            a, x = self.operand(ty)

            def write(e):
                e["m"][at:at + size] = (x(e) & (1 << 8 * size) - 1).to_bytes(size, "little")
            return ["{", f"    {ty} part = {a};", f"    move(m + {at}, &part, sizeof part, 0);", "}"], write
        most = r.choice([1, 3, 7, 15, 16, 31, 33, 63, 64, 65])
        to, at = r.randrange(BYTES - most + 1), r.randrange(BYTES - most + 1)
        # Mostly a length that is known.
        size, length = (str(most), lambda e: most)
        if r.random() < 0.25:
            n, count = self.operand("u32")
            size, length = f"(u64)({n} % {most + 1}u)", lambda e: count(e) % (most + 1)
        if kind == "move":
            def move(e):
                e["m"][to:to + length(e)] = e["m"][at:at + length(e)]
            return [f"move(m + {to}, m + {at}, {size}, 1);"], move
        byte = r.randrange(256)

        def fill(e):
            e["m"][to:to + length(e)] = bytes([byte]) * length(e)
        return [f"move(m + {to}, m, {size}, {byte + 2});"], fill

    def program(self):
        r = self.r
        self.names, self.types, self.declared, self.fixed = ["a", "b", "c", "i"], dict(a="u128", b="s128", c="u64", i="u32"), [], {"i"}
        kinds = [self.wide] * 6 + [self.overflow] * 3 + [self.bits] * 3 + [self.copy] * 3 + [self.array, self.jump]
        lines, runs = [], []
        for _ in range(r.randrange(3, 16)):
            body, run = r.choice(kinds)()
            lines += body
            runs.append(run)
        rounds = r.randrange(1, 9)
        calls = [(r.getrandbits(128), self.number(128), self.number(64)) for _ in range(3)]
        answers = []
        for a, b, c in calls:
            env = dict.fromkeys(self.names, 0) | dict(a=a, b=wrap(b, "s128"), c=c, h=0, m=bytearray(BYTES))
            for env["i"] in range(rounds):
                for run in runs:
                    run(env)
                for name in self.names:
                    env["h"] = mix(env["h"], env[name])
            for at in range(0, BYTES, 8):
                env["h"] = mix(env["h"], int.from_bytes(env["m"][at:at + 8], "little"))
            answers.append(env["h"])
        out = ["// OUTPUT: " + " ".join(map(str, answers)), "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "void *memcpy(void *, const void *, unsigned long);",
               "void *memmove(void *, const void *, unsigned long);", "void *memset(void *, int, unsigned long);",
               "unsigned long strlen(const char *);", "int abs(int);", "long labs(long);", "",
               *[f"typedef {c} {name};" for name, (c, _, _) in TYPES.items()], "",
               "__attribute__((noinline)) u64 mix(u64 h, u128 v) {",
               "    h = (h ^ (u64)v) * 0x9e3779b97f4a7c15ul;", "    h = (h ^ (u64)(v >> 64)) * 0x9e3779b97f4a7c15ul;", "    return h ^ h >> 29;", "}", "",
               f"static unsigned char m[{BYTES}];",
               "static inline __attribute__((always_inline)) void move(void *to, const void *from, u64 size, const int how) {",
               "    if (how == 0) memcpy(to, from, size);", "    else if (how == 1) memmove(to, from, size);",
               "    else memset(to, how - 2, size);", "}",
               "static u64 length(const char *of) { return strlen(of); }", "",
               f"{r.choice(['__attribute__((noinline)) ', 'static '])}u64 run(u128 a, s128 b, u64 c) {{", "    u64 h = 0;", "    memset(m, 0, sizeof m);", *["    " + d for d in self.declared],
               f"    for (u32 i = 0; i < {rounds}u; i++) {{", *["        " + line for line in lines],
               *[f"        h = mix(h, (u128){name});" for name in self.names], "    }",
               f"    for (u32 k = 0; k < {BYTES // 8}u; k++) {{", "        u64 word;", "        memcpy(&word, m + 8 * k, 8);", "        h = mix(h, word);", "    }", "    return h;", "}", "",
               "int main(int argc, char** argv) {",
               *[f"    u64 r{i} = run({self.literal(a)}, (s128){self.literal(b)}, {c}ul);" for i, (a, b, c) in enumerate(calls)],
               '    printf("%lu %lu %lu\\n", r0, r1, r2);', "    return 0;", "}"]
        return "\n".join(out) + "\n"


def mix(h, v):
    v &= (1 << 128) - 1
    h = (h ^ v & WORD) * 0x9E3779B97F4A7C15 & WORD
    h = (h ^ v >> 64) * 0x9E3779B97F4A7C15 & WORD
    return h ^ h >> 29


if __name__ == "__main__":
    main(Gen)
