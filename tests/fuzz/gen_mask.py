#!/usr/bin/env python3
"""Generate loops over masked running totals, with their answer.

`t = (t + x) & 1023` on every iteration may be masked once instead, where `t` is
read, and only as far as the reader needs its high bits. What decides whether
that is right is who reads the total and from where, so that is what varies:
several totals a loop, stepping from each other; masks of low bits, of others and
none; a start above the mask; steps under a condition, sometimes on a total;
totals read whole or in part inside the loop, after it, and after a `break` or
past a `continue`; one loop in another, with a total carried through both.

Free of undefined behavior by construction. A total is never negative: every step
is masked, or adds a non-negative value to a total nothing multiplies. A masked
one is under 2^20 and a step multiplies it by 7 at most or shifts it by 3, so an
`int` step stays under 2^31. The program is run here to get its answer.
"""
import argparse, random

WRAP = {"int": None, "long": None, "unsigned int": (1 << 32) - 1}


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.count = self.r.randrange(2, 5)
        self.types, self.masks, self.starts = [], [], []
        for _ in range(self.count):
            self.types.append(self.r.choice(["int", "int", "int", "unsigned int", "long"]))
            bits = self.r.choice([3, 7, 8, 10, 13, 16, 20])
            mask = (1 << bits) - 1
            kind = self.r.random()
            if kind < 0.08:
                mask = None
            elif kind < 0.16:
                mask &= ~5
            self.masks.append(mask)
            self.starts.append(self.r.choice(["0", "0", "0", "x & 7", "(x & 15) + 1", "x"]))

    def small(self, counters):
        """(C text, function of env): 0 to 4095, reading a counter, the data or a total."""
        r = self.r
        c = r.choice(counters)
        t = r.randrange(self.count)
        low = r.choice([1, 7, 15, 127, 1023, 4095])
        k = r.choice([3, 5, 9])
        return r.choice([
            (f"d[{c} & 15]", lambda e: e["d"][e[c] & 15]),
            (f"d[{c} & 15]", lambda e: e["d"][e[c] & 15]),
            (f"d[(int)(t{t} & 15)]", lambda e: e["d"][e["t"][t] & 15]),
            (f"{c} * {k}", lambda e: e[c] * k),
            (f"(int)(t{t} & {low})", lambda e: e["t"][t] & low),
            (f"(int)((t{t} * 3) & {low})", lambda e: (e["t"][t] * 3) & low),
            (f"(int)((t{t} >> 2) & {low})", lambda e: (e["t"][t] >> 2) & low),
            (str(k), lambda e: k),
        ])

    def step(self, t, counters):
        """`t = (t op x) & mask;` and its effect."""
        r = self.r
        ty, mask = self.types[t], self.masks[t]
        text, f = self.small(counters)
        x = f"({ty})({text})"
        k, s = r.choice([3, 5, 7]), r.randrange(1, 4)
        if mask is None:
            body, g = f"t{t} + {x}", lambda a, b: a + b
        else:
            body, g = r.choice([
                (f"t{t} + {x}", lambda a, b: a + b),
                (f"t{t} + {x}", lambda a, b: a + b),
                (f"t{t} - {x}", lambda a, b: a - b),
                (f"t{t} * {k} + {x}", lambda a, b: a * k + b),
                (f"(t{t} << {s}) ^ {x}", lambda a, b: (a << s) ^ b),
                (f"t{t} | {x}", lambda a, b: a | b),
                (f"{x} - t{t}", lambda a, b: b - a),
            ])

        def run(e):
            v = g(e["t"][t], f(e))
            wrap = WRAP[ty]
            v = v if wrap is None else v & wrap
            e["t"][t] = v if mask is None else v & mask
        if mask is None:
            return [f"t{t} = {body};"], run
        if r.random() < 0.3:
            return [f"t{t} = {body};", f"t{t} = t{t} & {mask};"], run
        return [f"t{t} = ({body}) & {mask};"], run

    def condition(self, counters):
        r = self.r
        t, n = r.randrange(self.count), r.choice([3, 50, 700])
        a, b = self.small(counters), r.choice([1, 2, 4])
        return r.choice([
            (f"(({a[0]}) & {b}) != 0", lambda e: (a[1](e) & b) != 0),
            (f"(({a[0]}) & {b}) != 0", lambda e: (a[1](e) & b) != 0),
            (f"t{t} > {n}", lambda e: e["t"][t] > n),
        ])

    def body(self, counters, depth):
        """(C lines, runner returning "break", "continue" or None)."""
        r = self.r
        lines, runs = [], []
        for _ in range(r.randrange(1, 4)):
            kind = r.random()
            if depth and kind < 0.3:
                text, run = self.loop("ji"[len(counters) - 1], counters, 0)
            elif kind < 0.55:
                cond, c = self.condition(counters)
                then, f = self.step(r.randrange(self.count), counters)
                text = [f"if ({cond}) {{"] + ["    " + x for x in then]
                g = None
                if r.random() < 0.4:
                    other, g = self.step(r.randrange(self.count), counters)
                    text += ["} else {"] + ["    " + x for x in other]
                text.append("}")

                def run(e, c=c, f=f, g=g):
                    if c(e):
                        f(e)
                    elif g:
                        g(e)
            elif kind < 0.65:
                cond, c = self.condition(counters)
                how = r.choice(["break", "break", "continue"])
                text = [f"if ({cond}) {{", f"    {how};", "}"]
                run = lambda e, c=c, how=how: how if c(e) else None
            else:
                text, run = self.step(r.randrange(self.count), counters)
            lines += text
            runs.append(run)

        def run_all(e):
            for run in runs:
                how = run(e)
                if how:
                    return how
            return None
        return lines, run_all

    def loop(self, name, counters, depth):
        n = self.r.choice([0, 1, 5, 16, 23])
        lines, run = self.body(counters + [name], depth)
        text = [f"for (int {name} = 0; {name} < {n}; {name} = {name} + 1) {{"]
        text += ["    " + x for x in lines] + ["}"]

        def run_loop(e):
            for i in range(n):
                e[name] = i
                if run(e) == "break":
                    break
        return text, run_loop

    def program(self):
        r = self.r
        out, xs = [], [r.randrange(0, 5000) for _ in range(3)]
        start = {"0": lambda x: 0, "x & 7": lambda x: x & 7,
                 "(x & 15) + 1": lambda x: (x & 15) + 1, "x": lambda x: x}
        for t in range(self.count):
            out.append(f"{self.types[t]} t{t} = ({self.types[t]})({self.starts[t]});")
        runs = []
        for k in range(r.randrange(1, 3)):
            text, run = self.loop("k", [], 1)
            out += text
            runs.append(run)
        low = [r.choice([None, None, 7, 255]) for _ in range(self.count)]
        reads = [f"t{t}" if m is None else f"(t{t} & {m})" for t, m in enumerate(low)]
        fmt = " ".join({"int": "%d", "long": "%ld", "unsigned int": "%u"}[ty] for ty in self.types)
        out.append(f'printf("{fmt}\\n", {", ".join(reads)});')

        answers = []
        for x in xs:
            e = {"d": [(i * 797 + x) & 4095 for i in range(16)],
                 "t": [start[s](x) for s in self.starts]}
            for run in runs:
                run(e)
            answers.append(" ".join(str(v if m is None else v & m)
                                    for v, m in zip(e["t"], low)))
        expect = "".join(f"// OUTPUT: {a}\n" for a in answers)
        attr = "__attribute__((noinline)) " if r.random() < 0.7 else ""
        calls = "".join(f"    f({x});\n" for x in xs)
        return (f"{expect}// EXIT: 0\n\nextern int printf(char* fmt, ...);\n\n"
                f"{attr}void f(int x) {{\n    int d[16];\n"
                "    for (int i = 0; i < 16; i = i + 1) {\n"
                "        d[i] = (i * 797 + x) & 4095;\n    }\n"
                + "".join(f"    {line}\n" for line in out)
                + f"}}\n\nint main(int argc, char** argv) {{\n{calls}    return 0;\n}}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.out, "w") as f:
        f.write(Gen(args.seed).program())


if __name__ == "__main__":
    main()
