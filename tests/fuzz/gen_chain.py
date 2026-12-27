#!/usr/bin/env python3
"""Generate loops whose totals are sums of several terms, with their answer.

`compile::reassociate` takes such a sum apart and puts it together in another order. It
goes wrong where a term under two differences changes its sign, where a product or a mask
in the middle is taken for part of the sum around it, and where something else reads a
partial result. So the sums nest to both sides, subtract sums, mix operations, and some
of their parts are named and read again.

One in eight has a product of numbers of several digits with its carries, as cryptography
has them: a long block of multiplications, which `compile::list_schedule` orders by when the
multiplier is free.

Free of undefined behavior by construction: every value is unsigned, and every index is
the loop's counter.
"""
import random

import swarm

from gen_main import main

GROUPS = [["+", "-"], ["+", "-"], ["+", "-"], ["^"], ["*"], ["&"], ["|"]]


def apply(op, a, b):
    return {"+": a + b, "-": a - b, "^": a ^ b, "*": a * b, "&": a & b, "|": a | b}[op]


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        # Rolled apart from the rest.
        self.digits = random.Random(f"digits {seed}")

    def tree(self, leaves, group):
        """An expression that reads each of `leaves` once, as C and as a function of their values."""
        r = self.r
        if len(leaves) == 1:
            name = leaves[0]
            return name, lambda env: env[name]
        at = r.choice([1, len(leaves) - 1, r.randrange(1, len(leaves))])
        inner = [r.choice(GROUPS) if r.random() < self.mixing else group for _ in range(2)]
        (a, f), (b, g) = self.tree(leaves[:at], inner[0]), self.tree(leaves[at:], inner[1])
        op = r.choice(group)
        return f"({a} {op} {b})", lambda env: apply(op, f(env), g(env)) & self.all

    def product(self):
        """A function that multiplies two numbers of `n` digits, and what it answers."""
        r = self.digits
        n, bits = r.randrange(7, 11), r.choice([20, 25, 26])
        full = (1 << 64) - 1
        a, b = ([r.getrandbits(bits + 1) for _ in range(n)] for _ in "ab")
        twice, factor = r.random() < 0.8, r.choice([5, 19, 38])
        rounding = r.choice([0, 1, 1]) << (bits - 1)
        lines = [f"    unsigned long a{i} = a[{i}]; unsigned long b{i} = b[{i}];" for i in range(n)]
        lines += [f"    unsigned long c{i} = b{i} * {factor}ul;" for i in range(1, n)]
        lines += [f"    unsigned long d{i} = a{i} * 2ul;" for i in range(1, n, 2)]
        total = []
        for k in range(n):
            terms, value = [], 0
            for i in range(n):
                j = (k - i) % n
                double = 2 if twice and i % 2 and k % 2 == 0 else 1
                wraps = i > k
                terms.append(f"{'d' if double == 2 else 'a'}{i} * {'c' if wraps else 'b'}{j}")
                value += a[i] * b[j] * (factor if wraps else 1) * double
            lines.append(f"    unsigned long t{k} = {' + '.join(terms)};")
            total.append(value & full)
        half = n // 2
        order = [x for i in range(half) for x in (i, i + half)] + [half, n - 1, 0]
        lines.append("    unsigned long c;")
        for i in order:
            to = (i + 1) % n
            by = factor if to == 0 else 1
            lines.append(f"    c = (t{i} + {rounding}ul) >> {bits}; t{i} = t{i} - (c << {bits}); t{to} = t{to} + c * {by}ul;")
            c = ((total[i] + rounding) & full) >> bits
            total[i] = (total[i] - (c << bits)) & full
            total[to] = (total[to] + c * by) & full
        lines += [f"    h[{i}] = t{i};" for i in range(n)]
        check = 0
        for x in total:
            check = (check * 31 + x) & full
        head = "__attribute__((noinline)) void product(unsigned long* h, unsigned long* a, unsigned long* b) {"
        fill = [f"    x[{i}] = {a[i]}ul; y[{i}] = {b[i]}ul;" for i in range(n)]
        call = [f"    unsigned long x[{n}]; unsigned long y[{n}]; unsigned long h[{n}];", *fill, "    product(h, x, y);",
                "    unsigned long digits = 0ul;", f"    for (int i = 0; i < {n}; i = i + 1) {{ digits = digits * 31ul + h[i]; }}",
                '    printf("%lu\\n", digits);']
        return [head, *lines, "}", ""], call, check

    def program(self):
        r = self.r
        wide = r.random() < 0.3
        self.type, self.all = ("unsigned long", (1 << 64) - 1) if wide else ("unsigned int", (1 << 32) - 1)
        self.mixing = r.choice([0, 0, 0.15, 0.4])
        T, suffix = self.type, "ul" if wide else "u"
        totals = ["s", "t"][:r.choice([1, 1, 2])]
        env = {name: r.getrandbits(16) for name in ["s", "t", "k", "m"]}
        start = dict(env)
        const = r.choice([1, 2, self.all, r.getrandbits(32)])
        literal = f"{const}{suffix}"
        env[literal] = const
        steps, n = [], r.choice([0, 1, 2, 7, 40, 64])
        for name in totals:
            terms = [name] + [r.choice(["a[i]", "b[i]", "k", "m", literal]) for _ in range(r.randrange(2, 7))]
            if len(totals) == 2 and r.random() < 0.3:
                terms.append(r.choice(totals))
            r.shuffle(terms)
            part = None
            if len(terms) > 3 and r.random() < 0.3:
                part = self.tree(terms[:2], r.choice(GROUPS))
                terms = ["part"] + terms[2:]
            steps.append((name, part, self.tree(terms, r.choice(GROUPS)), r.random() < 0.6))
        stores = r.random() < 0.6
        masks = {name: r.choice([None, None, 1023, 65535]) for name in totals}
        body, seen = [], 0
        for name, part, (text, _), leaks in steps:
            body.append("{")
            if part:
                body.append(f"    {T} part = {part[0]};")
                if leaks:
                    body.append("    seen = seen ^ part;")
            mask = f" & {masks[name]}{suffix}" if masks[name] else ""
            body += [f"    {name} = {text}{mask};", "}"]
        if stores:
            body.append("a[i] = s;")
        mul = {x: (r.randrange(1, 99), r.randrange(99)) for x in "ab"}
        data = {x: [i * mul[x][0] + mul[x][1] for i in range(64)] for x in "ab"}
        for i in range(n):
            env["a[i]"], env["b[i]"] = data["a"][i], data["b"][i]
            for name, part, (_, run), leaks in steps:
                if part:
                    env["part"] = part[1](env)
                    seen ^= env["part"] if leaks else 0
                env[name] = run(env) & (masks[name] or self.all)
            if stores:
                data["a"][i] = env["s"]
        check = 0
        for x in data["a"]:
            check = (check * 31 + x) & self.all
        fill = [f"        {x}[i] = ({T})(i * {mul[x][0]} + {mul[x][1]});" for x in "ab"]
        product, call, expected = self.product() if self.digits.random() < 0.125 else ([], [], None)
        printed = [f"// OUTPUT: {expected}"] if product else []
        out = [f"// OUTPUT: {env['s']} {env['t']} {seen} {check}", *printed, "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "",
               f"__attribute__((noinline)) {T} run({T}* a, {T}* b, int n, {T} k, {T} m, {T}* to) {{",
               f"    {T} s = {start['s']}{suffix};", f"    {T} t = {start['t']}{suffix};", f"    {T} seen = 0{suffix};",
               "    for (int i = 0; i < n; i = i + 1) {", *["        " + x for x in body], "    }",
               "    to[0] = t;", "    to[1] = seen;", "    return s;", "}", "", *product,
               "int main(int argc, char** argv) {", f"    {T} a[64];", f"    {T} b[64];", f"    {T} to[2];",
               "    for (int i = 0; i < 64; i = i + 1) {", *fill, "    }",
               f"    {T} s = run(a, b, {n}, {start['k']}{suffix}, {start['m']}{suffix}, to);",
               f"    {T} check = 0{suffix};", "    for (int i = 0; i < 64; i = i + 1) {", f"        check = check * 31{suffix} + a[i];", "    }",
               '    printf("%lu %lu %lu %lu\\n", (unsigned long)s, (unsigned long)to[0], (unsigned long)to[1], (unsigned long)check);',
               *call, "    return 0;", "}"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(Gen)
