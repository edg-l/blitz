#!/usr/bin/env python3
"""Generate array loops whose subscripts run every way, with their answer.

What `gen_c.py` seldom builds and the vectorizer has to get right: arrays read
and written against the loop's counter as well as with it, at strides, from
counters of three widths that go up or down between ends that are constants or
known only when the program runs, in place and between arrays, as copies and as
reductions. The arrays are locals, and functions hand them on in tail position,
where the callee must not outlive the frame it was given a pointer into.

Free of undefined behavior by construction: a subscript is chosen from forms
whose range over the loop is computed here and rejected unless it lies inside the
array, every element is written before it is read, and stored values are masked
to 12 bits, so no sum or product of them overflows. No value is negative except
through `-`, which is only ever masked: `&` on a negative means the same in C's
two's complement and in Python. The program is run here to get its answer.
"""
import argparse, random

N = 32
TYPES = ["int", "int", "int", "long", "short", "unsigned char"]
WIDTH_MASK = {"int": 4095, "long": 4095, "short": 4095, "unsigned char": 255}


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def loop(self):
        """(C header, the counter's values)."""
        r = self.r
        step = r.choice([1, 1, 1, 1, 2, 3])
        lo = r.choice([0, 0, 1, 3])
        hi = lo + step * r.choice([3, 4, 7, 8, 9, 12, 15, 16, 24])
        hi = min(hi, N)
        ty = r.choice(["int", "int", "int", "long", "long", "short"])
        # `zero` is a global loaded at the top of the function, so an end that
        # adds it is a value the compiler cannot know.
        end = lambda k: f"{k} + zero0" if r.random() < 0.5 else f"{k}"
        if r.random() < 0.65:
            if r.random() < 0.2:
                # No iterations, down to a limit where subtracting from it wraps.
                lowest = {"long": "(0 - 9223372036854775807) - 1"}.get(
                    ty, "(0 - 2147483647) - 1")
                hi, limit = lo, r.choice([f"{lo}", "0 - 5", lowest, f"{lowest} + 2"]) + " + zero0"
            elif r.random() < 0.25:
                return (f"for ({ty} i = {end(lo)}; i <= {end(hi - 1)}; i = i + {step})",
                        range(lo, hi, step))
            else:
                limit = end(hi)
            test = f"i < {limit}" if r.random() < 0.7 else f"{limit} > i"
            return (f"for ({ty} i = {end(lo)}; {test}; i = i + {step})",
                    range(lo, hi, step))
        return (f"for ({ty} i = {end(hi - 1)}; i >= {end(lo)}; i = i - {step})",
                range(hi - 1, lo - 1, -step))

    def subscript(self, values):
        """(C text, function) for an index in bounds over all of `values`."""
        r = self.r
        while True:
            k, m = r.choice([1, 1, 1, 2, 4]), r.randrange(0, N)
            text, f = r.choice([
                ("i", lambda i: i),
                (f"i + {m}", lambda i, m=m: i + m),
                (f"{m} - i", lambda i, m=m: m - i),
                (f"{m} - i", lambda i, m=m: m - i),
                (f"i * {k}", lambda i, k=k: i * k),
                (f"{m} - i * {k}", lambda i, k=k, m=m: m - i * k),
                (f"{k} * ({m} - i)", lambda i, k=k, m=m: k * (m - i)),
                (f"i * {k} + {m & 3}", lambda i, k=k, m=m: i * k + (m & 3)),
            ])
            if all(0 <= f(i) < N for i in values):
                return text, f

    def value(self, values, arrays):
        """(C text, function of (i, env)) reading up to three elements."""
        r = self.r

        def leaf():
            if r.random() < 0.75:
                a = r.choice(arrays)
                text, f = self.subscript(values)
                return f"{a}[{text}]", lambda i, e, a=a, f=f: e[a][f(i)]
            k = r.choice([3, 6, 7, 11, 23])
            return r.choice([
                ("i", lambda i, e: i),
                (f"i * {k}", lambda i, e: i * k),
                ("x", lambda i, e: e["x"]),
                ("7", lambda i, e: 7),
            ])

        text, f = leaf()
        for _ in range(r.randrange(3)):
            t2, g = leaf()
            op = r.choice(["+", "+", "-", "*", "^", "&", "|"])
            ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
                   "*": lambda a, b: (a & 63) * (b & 63), "^": lambda a, b: a ^ b,
                   "&": lambda a, b: a & b, "|": lambda a, b: a | b}
            text = (f"(({text}) & 63) * (({t2}) & 63)" if op == "*"
                    else f"({text}) {op} ({t2})")
            f = lambda i, e, f=f, g=g, h=ops[op]: h(f(i, e), g(i, e))
        return text, f

    def statement(self, ty, arrays, env, out):
        r = self.r
        header, values = self.loop()
        body, run = [], []
        for _ in range(r.choice([1, 1, 1, 2])):
            text, f = self.value(values, arrays)
            if r.random() < 0.25:
                # Masked every step, from a start that may not fit the mask: the
                # start is kept whole when no iteration runs.
                op, keep = r.choice(["+", "^"]), r.choice([63, 255, 4095])
                body.append(f"s = (s {op} (({text}) & 4095)) & {keep};")

                def fold(i, f=f, op=op, keep=keep):
                    v = f(i, env) & 4095
                    env["s"] = (env["s"] + v if op == "+" else env["s"] ^ v) & keep
                run.append(fold)
            elif r.random() < 0.4:
                body.append(f"s = s + (({text}) & 4095);")
                run.append(lambda i, f=f: env.__setitem__("s", env["s"] + (f(i, env) & 4095)))
            else:
                a, (sub, g) = r.choice(arrays), self.subscript(values)
                mask = WIDTH_MASK[ty]
                body.append(f"{a}[{sub}] = ({text}) & {mask};")

                def store(i, a=a, g=g, f=f, mask=mask):
                    env[a][g(i)] = f(i, env) & mask
                run.append(store)
        out.append("    s = s + 5000;")
        env["s"] += 5000
        out.append(f"    {header} {{")
        out.extend("        " + line for line in body)
        out.append("    }")
        for i in values:
            for step in run:
                step(i)
        out.append("    s = s & 65535;")
        env["s"] &= 65535

    def program(self):
        """A chain of functions, each handing arrays to the next in tail position."""
        r = self.r
        ty = r.choice(TYPES)
        mask = WIDTH_MASK[ty]
        count = r.randrange(1, 4)
        functions = []
        env = {"p": None, "x": 0, "s": 0}

        # Outermost first, since each call's arguments are the caller's values.
        main_mul, main_add = r.randrange(1, 9), r.randrange(0, 50)
        env["p"] = [(i * main_mul + main_add) & mask for i in range(N)]
        env["x"] = r.randrange(1, 9)
        x0 = env["x"]
        for depth in range(count):
            out = []
            env["s"] = env["x"]
            locals_ = ["a", "b"][: r.randrange(1, 3)]
            for a in locals_:
                out.append(f"    {ty} {a}[{N}];")
            out.append("    int s = x;")
            out.append("    int zero0 = zero;")
            for a in locals_:
                k, m = r.randrange(1, 9), r.randrange(0, 40)
                src = "i" if r.random() < 0.5 else f"{N - 1} - i"
                out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
                out.append(f"        {a}[{src}] = (i * {k} + x + {m}) & {mask};")
                out.append("    }")
                env[a] = [0] * N
                for i in range(N):
                    env[a][i if src == "i" else N - 1 - i] = (i * k + env["x"] + m) & mask
            for _ in range(r.randrange(1, 4)):
                self.statement(ty, ["p"] + locals_, env, out)
            if depth + 1 == count:
                sub = r.randrange(N)
                out.append(f"    return s + p[{sub}] * 3 + a[{sub}];")
                env["result"] = env["s"] + env["p"][sub] * 3 + env["a"][sub]
            else:
                given = r.choice(["p"] + locals_)
                extra = r.choice(["s & 7", "(s & 7) + (x + 1) / (x + 1)", "x"])
                out.append(f"    return f{depth + 1}({given}, {extra});")
                nx = {"s & 7": env["s"] & 7, "x": env["x"]}.get(extra, (env["s"] & 7) + 1)
                env = {"p": list(env[given]), "x": nx, "s": 0}
            attr = "__attribute__((noinline)) " if r.random() < 0.7 else ""
            functions.append(f"{attr}int f{depth}({ty}* p, int x) {{\n" + "\n".join(out) + "\n}\n")
        protos = "".join(f"int f{d}({ty}* p, int x);\n" for d in range(count))
        return (
            f"// OUTPUT: {env['result']}\n// EXIT: 0\n\n"
            "extern int printf(char* fmt, ...);\n\nint zero = 0;\n" + protos + "\n" + "\n".join(functions)
            + f"\nint main(int argc, char** argv) {{\n    {ty} z[{N}];\n"
            + f"    for (int i = 0; i < {N}; i = i + 1) {{\n"
            + f"        z[i] = (i * {main_mul} + {main_add}) & {mask};\n    }}\n"
            + f'    printf("%d\\n", f0(z, {x0}));\n    return 0;\n}}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.out, "w") as f:
        f.write(Gen(args.seed).program())


if __name__ == "__main__":
    main()
