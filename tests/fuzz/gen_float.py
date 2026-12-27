#!/usr/bin/env python3
"""Generate loops over arrays of floats, with their answer to the last bit.

`compile::vectorize` computes these in lanes, which goes wrong first where a comparison
meets a NaN or zeros of both signs, where a choice between two values becomes `minps` or
`maxps`, where a mask is read the wrong way round, and where pointers overlap. So the
inputs hold NaNs, infinities and both zeros; every comparison is made with its operands
either way; a condition chooses values, clamps, stores and integers; and the pointers a
kernel takes point into one buffer, near each other or apart. Some kernels work on a
local copy of what they write, which nothing else can see. Some convert integers, read and
written by the same loop, and some read every second element, so that a kernel's pointers
step differently.

One in ten takes the sine and the cosine of a value.

Free of undefined behavior by construction: every index stays inside the buffer, the bits
of a float are read with `memcpy`, and nothing converts a float to an integer. Which NaN an
operation returns is not C's to say, so the checksum counts them all as one.
"""
import math
import random
import struct

import swarm

from gen_main import main

BUFFER = 320
OWN = 80  # elements of a kernel's own copy, more than any loop reaches
FEW = 24  # elements of a second local array, read at fixed places
COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
           ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def divide(a, b):
    if b != 0:
        return a / b
    if a == 0 or math.isnan(a) or math.isnan(b):
        return math.nan
    return math.copysign(math.inf, math.copysign(1, a) * math.copysign(1, b))


def turned(function, x):
    """The C library's answer, which Python's is too, but for an infinity."""
    return math.nan if math.isinf(x) else function(x)


ARITHMETIC = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": divide}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        # Whether the loop takes the sine and the cosine of something. Rolled apart from the rest.
        self.turns = random.Random(f"turns {seed}").random() < 0.1
        # Which values lose their sign, rolled apart too.
        self.unsigned = random.Random(f"unsigned {seed}")

    def fit(self, x):
        """`x` rounded to the element type. Rounding a double's result to a float is the
        float operation's result."""
        if self.type == "double" or math.isnan(x) or math.isinf(x):
            return x
        try:
            return struct.unpack("f", struct.pack("f", x))[0]
        except OverflowError:
            return math.copysign(math.inf, x)

    def bits(self, x):
        if math.isnan(x):
            return 7
        wide = self.type == "double"
        return struct.unpack("Q" if wide else "I", struct.pack("d" if wide else "f", x))[0]

    def literal(self, x):
        return f"{x}{'' if self.type == 'double' else 'f'}"

    def leaf(self, names):
        text, run = self.plain_leaf(names)
        if self.unsigned.random() < 0.06:
            return f"fabs{'' if self.type == 'double' else 'f'}({text})", lambda e: abs(run(e))
        return text, run

    def plain_leaf(self, names):
        """A value: mostly one already computed where there is one, since lanes load
        nothing under a branch."""
        r = self.r
        if self.ints and r.random() < 0.35:
            return self.converted()
        if r.random() < 0.06:
            p, d = r.choice("bc"), r.choice([0, 0, 1])
            self.meets = True
            return f"{p}[2 * i + {d}]", lambda e: e["buf"][e[p] + 2 * e["i"] + d]
        pick = r.random()
        if names and r.random() < 0.6:
            pick = r.choice([0.1, 0.8, 0.95])
        if pick < 0.35 and names:
            name = r.choice(names)
            return name, lambda e: e[name]
        if pick < 0.75:
            p, d = r.choice("abc"), r.choice([0, 0, 0, 0, 1, -1])
            if self.own and r.random() < 0.3:
                j = r.randrange(FEW)
                return f"few[{j}]", lambda e: e["few"][j]
            if r.random() < 0.1:
                self.meets, at = True, r.choice([d + 1, r.randrange(24)])
                return f"{p}[{at}]", lambda e: e["buf"][e[p] + at]
            text = f"{p}[i{f' + {d}' if d > 0 else f' - {-d}' if d else ''}]"
            return text, lambda e: e["buf"][e[p] + e["i"] + d]
        if pick < 0.9:
            name = r.choice("km")
            return name, lambda e: e[name]
        x = 0.0 if self.zeros else r.choice([0.0, 0.0, 1.0, 0.5, 100.0, 3.25, 0.1])
        x, text = self.fit(x), self.literal(x)
        return text, lambda e: x

    def converted(self):
        """An integer as a float: read, or computed from the counter."""
        r = self.r
        k, d = r.randrange(-9, 10), r.choice([0, 0, 1])
        text, f = r.choice([
            (f"g[i + {d}]", lambda e: e["g"][e["i"] + d]),
            (f"(g[i] + i * {k})", lambda e: e["g"][e["i"]] + e["i"] * k),
            (f"(i * {k} - 7)", lambda e: e["i"] * k - 7),
        ])
        if r.random() < 0.2:
            text = f"(long){text}"
        return f"({self.type}){text}", lambda e: self.fit(float(f(e)))

    def count_up(self):
        k = self.r.randrange(1, 90)

        def run(e):
            i = e["i"]
            e["g"][i] = (e["g"][i] + i * k) & 65535
        return [f"g[i] = (g[i] + i * {k}) & 65535;"], run

    def value(self, names, depth=2):
        r = self.r
        if depth == 0 or r.random() < 0.3:
            return self.leaf(names)
        op = r.choice("++--**/")
        (a, f), (b, g) = self.value(names, depth - 1), self.value(names, depth - 1)
        run = ARITHMETIC[op]
        return f"({a} {op} {b})", lambda e: self.fit(run(f(e), g(e)))

    def condition(self, names):
        r = self.r
        op = r.choice(list(COMPARE))
        (a, f), (b, g) = self.leaf(names), self.leaf(names)
        one = f"{a} {op} {b}", lambda e: COMPARE[op](f(e), g(e))
        if r.random() < 0.8:
            return one
        both, (c, h) = r.choice(["&&", "||"]), self.condition(names)
        if both == "&&":
            return f"({one[0]}) && ({c})", lambda e: one[1](e) and h(e)
        return f"({one[0]}) || ({c})", lambda e: one[1](e) or h(e)

    def clamp(self, names):
        """`if (x > y) { x = y; }` in every order, which one instruction may do."""
        r = self.r
        op, x = r.choice(["<", "<", ">", ">", "<=", ">="]), r.choice(names)
        y, g = self.leaf([n for n in names if n != x])
        swapped, keeps = r.random() < 0.5, r.random() < 0.2
        cond = f"{y} {op} {x}" if swapped else f"{x} {op} {y}"

        def run(e):
            a, b = e[x], g(e)
            holds = COMPARE[op](b, a) if swapped else COMPARE[op](a, b)
            if holds != keeps:
                e[x] = b
        body = [f"if ({cond}) {{", *([f"    {x} = {x};", "} else {"] if keeps else []), f"    {x} = {y};", "}"]
        return body, run

    def choose(self, names):
        cond, holds = self.condition(names)
        x = self.r.choice(names)
        (yes, f), (no, g) = self.value(names, 1), self.value(names, 1)
        one_sided = self.r.random() < 0.5

        def run(e):
            if holds(e):
                e[x] = f(e)
            elif not one_sided:
                e[x] = g(e)
        body = [f"if ({cond}) {{", f"    {x} = {yes};"]
        return body + ([] if one_sided else ["} else {", f"    {x} = {no};"]) + ["}"], run

    def store(self, names):
        r = self.r
        p, x = r.choice("ab"), r.choice(names)
        again, only = r.random() < 0.25, self.own and r.random() < 0.3
        cond, holds = self.condition(names)
        y, g = self.leaf(names)

        def run(e):
            at = e[p] + e["i"]
            if only and not holds(e):
                return
            e["buf"][at] = e[x]
            if again and (only or holds(e)):
                e["buf"][at] = g(e)
        lines = [f"{p}[i] = {x};"]
        if only:
            return [f"if ({cond}) {{", f"    {p}[i] = {x};", *([f"    {p}[i] = {y};"] if again else []), "}"], run
        return lines + ([f"if ({cond}) {{", f"    {p}[i] = {y};", "}"] if again else []), run

    def count(self, names):
        """An integer as wide as the float, chosen by a comparison of floats."""
        cond, holds = self.condition(names)
        yes, no = self.r.randrange(100), self.r.randrange(100)

        def run(e):
            e["mark"][e["i"]] = yes if holds(e) else no
        return [f"if ({cond}) {{", f"    mark[i] = {yes};", "} else {", f"    mark[i] = {no};", "}"], run

    def turn(self, names):
        """The sine and the cosine, mostly of one angle, which are then one call of `sincos`."""
        r = self.r
        first = r.choice(names)
        second = first if r.random() < 0.8 else r.choice(names)
        kinds = [("sin", math.sin, first), ("cos", math.cos, second)]
        if r.random() < 0.5:
            kinds.reverse()

        def run(e):
            for name, function, angle in kinds:
                e[f"{name}e"] = self.fit(turned(function, e[angle]))
        lines = [f"{self.type} {name}e = ({self.type}){name}({angle});" for name, _, angle in kinds]
        return lines, run

    def flat(self):
        r = self.r
        names, parts = [], []
        for i in range(r.randrange(1, 4)):
            text, f = self.value(names)
            name = f"v{i}"

            def let(e, name=name, f=f):
                e[name] = f(e)
            parts.append(([f"{self.type} {name} = {text};"], let))
            names.append(name)
        if self.turns:
            parts.append(self.turn(names))
            names += ["sine", "cose"]
        for _ in range(r.randrange(0, 4)):
            parts.append(r.choice([self.clamp, self.clamp, self.choose])(names))
        parts += [self.store(names) for _ in range(r.randrange(1, 3))]
        if r.random() < 0.2:
            parts.append(self.count(names))
        if self.ints and r.random() < 0.4:
            parts.insert(r.randrange(len(parts) + 1), self.count_up())
        lo, n = r.randrange(1, 4), r.randrange(4, 70)
        down = r.random() < (0.35 if self.meets else 0.15)
        head = (f"for (int i = n - 1; i >= {lo}; i = i - 1) {{" if down
                else f"for (int i = {lo}; i < n; i = i + 1) {{")

        def run(e):
            for i in range(n - 1, lo - 1, -1) if down else range(lo, n):
                e["i"] = i
                for _, part in parts:
                    part(e)
        return [head] + ["    " + x for lines, _ in parts for x in lines] + ["}"], run, n

    def nest(self):
        """A total for each element, which lanes compute without changing its order."""
        r = self.r
        n, rounds, stride = r.randrange(4, 24), r.randrange(1, 6), r.choice(["n", "1", "2"])
        op, by = r.choice("+-*"), r.random() < 0.7
        step = {"n": n, "1": 1, "2": 2}[stride]
        term = f"b[t * {stride} + i]" + (" * c[t]" if by else "")
        start, f = self.leaf([])
        lines = ["for (int i = 1; i < n; i = i + 1) {", f"    {self.type} s = {start};",
                 f"    for (int t = 0; t < {r.choice(['rounds', 'rounds', rounds])}; t = t + 1) {{", f"        s = s {op} ({term});", "    }",
                 "    a[i] = s;", "}"]

        def run(e):
            buf = e["buf"]
            for i in range(1, n):
                e["i"] = i
                s = f(e)
                for t in range(rounds):
                    x = buf[e["b"] + t * step + i]
                    if by:
                        x = self.fit(x * buf[e["c"] + t])
                    s = self.fit(ARITHMETIC[op](s, x))
                buf[e["a"] + i] = s
        self.rounds = rounds
        return lines, run, n

    def program(self):
        r = self.r
        self.type = r.choice(["float", "float", "double"])
        word = "unsigned int" if self.type == "float" else "unsigned long"
        mark = "int" if self.type == "float" else "long"
        # Whether an access steps unlike the stores, which only near pointers put to the test.
        self.meets = False
        self.rounds, self.own, self.ints = 0, r.random() < 0.3, r.random() < 0.35
        self.zeros = r.random() < 0.25  # mostly zeros of both signs, which compare equal
        lines, run, n = self.nest() if r.random() < 0.2 else self.flat()
        near = r.random() < (0.7 if self.meets else 0.3)
        base = r.randrange(0, 40)
        at = [base + r.randrange(0, 12) for _ in "abc"] if near else r.sample([0, 76, 152], 3)
        special = {"zero / zero": math.nan, "1.0 / zero": math.inf, "0.0 - 1.0 / zero": -math.inf,
                   "0.0 * (zero - 1.0)": -0.0, "zero": 0.0}
        scale, mul, add = r.choice([1, 4, 8]), r.randrange(1, 100), r.randrange(100)
        buf = [self.fit(((i * mul + add) % 101 - 50) / scale) for i in range(BUFFER)]
        setup = [f"    for (int i = 0; i < {BUFFER}; i = i + 1) {{",
                 f"        buf[i] = ({self.type})((i * {mul} + {add}) % 101 - 50) / {scale};", "    }"]
        for _ in range(400 if self.zeros else r.choice([0, 4, 12, 30])):
            i, text = r.randrange(BUFFER), r.choice(list(special))
            if self.zeros and r.random() < 0.8:
                text = r.choice(["zero", "0.0 * (zero - 1.0)"])
            buf[i] = special[text]
            setup.append(f"    buf[{i}] = {text};")
        # Up to nearly 2^31, which a float rounds.
        spread, shift = r.randrange(1, 4000), r.randrange(4000)
        ints = [((i * spread + shift) % 4001 - 2000) * 1000003 for i in range(80)]
        e = {"buf": buf, "mark": [0] * 80, "g": ints, **dict(zip("abc", at))}
        given = []
        for name in "km":
            text = r.choice([*special, "2.5", "0.0 - 3.0", "7.0", "7.0"])
            e[name] = special.get(text, {"2.5": 2.5, "0.0 - 3.0": -3.0, "7.0": 7.0}.get(text))
            given.append(text)
        if self.own:
            start = e["a"]
            buf += buf[start:start + OWN]
            e["a"], e["few"] = BUFFER, buf[e["c"]:e["c"] + FEW]
        run(e)
        if self.own:
            buf[start:start + OWN] = buf[BUFFER:]
            del buf[BUFFER:]
            copy = [f"for (int j = 0; j < {OWN}; j = j + 1) {{", "    a[j] = to[j];", "}"]
            back = [copy[0], "    to[j] = a[j];", "}"]
            few = [f"for (int j = 0; j < {FEW}; j = j + 1) {{", "    few[j] = c[j];", "}"]
            lines = [f"{self.type} a[{OWN}];", f"{self.type} few[{FEW}];", *copy, *few, *lines, *back]
        chk = 0
        mask = (1 << 64) - 1
        for x in buf:
            chk = (chk * 31 + self.bits(x)) & mask
        for x in e["mark"] + e["g"]:
            chk = (chk * 31 + x) & mask
        T = self.type
        out = [f"// OUTPUT: {chk}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);",
               "extern void* memcpy(void* to, void* from, unsigned long bytes);",
               "extern double fabs(double x);", "extern float fabsf(float x);",
               *(["extern double sin(double x);", "extern double cos(double x);"] if self.turns else []), "",
               f"__attribute__((noinline)) void kernel({T}* {'to' if self.own else 'a'}, {T}* b, {T}* c, {mark}* mark, int* g, int n, int rounds, {T} k, {T} m) {{"]
        out += ["    " + x for x in lines] + ["}", "",
                f"__attribute__((noinline)) unsigned long bits({T} x) {{", f"    {word} w = 7;",
                "    if (x == x) {", f"        memcpy(&w, &x, {4 if T == 'float' else 8});", "    }",
                "    return w;", "}", "", "int main(int argc, char** argv) {", f"    {T} buf[{BUFFER}];",
                f"    {mark} mark[80];", "    int g[80];", "    double zero = argc - 1;",
                "    for (int i = 0; i < 80; i = i + 1) {", "        mark[i] = 0;",
                f"        g[i] = ((i * {spread} + {shift}) % 4001 - 2000) * 1000003;", "    }"]
        out += setup + [f"    kernel(&buf[{at[0]}], &buf[{at[1]}], &buf[{at[2]}], &mark[0], &g[0], {n}, {self.rounds}, {given[0]}, {given[1]});",
                        "    unsigned long chk = 0;",
                        f"    for (int i = 0; i < {BUFFER}; i = i + 1) {{", "        chk = chk * 31 + bits(buf[i]);", "    }",
                        "    for (int i = 0; i < 80; i = i + 1) {", "        chk = chk * 31 + (unsigned long)mark[i];", "    }",
                        "    for (int i = 0; i < 80; i = i + 1) {", "        chk = chk * 31 + (unsigned long)g[i];", "    }",
                        '    printf("%lu\\n", chk);', "    return 0;", "}"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(Gen)
