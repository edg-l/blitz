#!/usr/bin/env python3
"""Generate divisions by variables behind something that keeps them from trapping, with
their answer.

A division is a pure value to the compiler, and what keeps it from dividing by zero is no
operand of it: a branch, a loop that may not run, a call that exits. So every pass that
computes a value earlier than the program does can break one. The programs share a guarded
quotient between branches, use it in loops it does not change in, and make calls between the
guard and the use.

Free of undefined behavior by construction: a division is only written inside a branch, or
behind a call, that excludes 0 and -1, by a variable that nothing assigns. Every value is
kept below 1000 in size, so no sum or product overflows.
"""
import swarm

from gen_main import main

DIVISORS = ["a", "b", "c"]
VALUES = ["x", "y", "s", "t"]


class Exit(Exception):
    """The program has called `exit`."""


def cut(x, d):
    """C's remainder, with the sign of the dividend."""
    return abs(x) % d * (1 if x >= 0 else -1)


def divide(x, d):
    return abs(x) // abs(d) * (1 if (x >= 0) == (d >= 0) else -1)


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        self.quotients = []
        self.loops = 0

    def term(self, safe, names):
        r = self.r
        if safe and r.random() < 0.6:
            shared = [q for q in self.quotients if q[2][1] in safe and (q[1][0] == "k" or q[1][1] in names)]
            if shared and r.random() < 0.6:
                return r.choice(shared)
            top = r.choice([("k", r.choice([100, 999, 1000])), ("v", r.choice(["x", "y"])), ("v", r.choice(names))])
            quotient = (r.choice(["/", "/", "%"]), top, ("v", r.choice(safe)))
            self.quotients.append(quotient)
            return quotient
        return r.choice([("v", r.choice(names)), ("v", r.choice(names)), ("k", r.randrange(-50, 100))])

    def value(self, safe, names):
        r, e = self.r, self.term(safe, names)
        for _ in range(r.randrange(3)):
            e = (r.choice(["+", "-", "*", "^"]), e, self.term(safe, names))
            if e[0] == "*":
                e = ("cut", e)
        return ("cut", e)

    def block(self, depth, safe, names):
        return [self.statement(depth, safe, names) for _ in range(self.r.randrange(1, 4))]

    def statement(self, depth, safe, names):
        r = self.r
        kind = r.choice(["set", "set", "if", "guard", "guard", "loop", "check", "note"]) if depth else "set"
        if kind == "set":
            return ("set", r.choice(["s", "t"]), self.value(safe, names))
        if kind == "note":
            return ("note", self.value(safe, names))
        if kind == "loop":
            self.loops += 1
            i = f"i{self.loops}"
            limit = r.choice([("v", "n"), ("v", "n"), ("k", r.randrange(1, 9))])
            return ("loop", i, limit, self.block(depth - 1, safe, names + [i]))
        if kind == "check":
            # The rest of the statement is behind the call.
            d = r.choice(DIVISORS)
            return ("check", d, self.block(depth - 1, safe + [d], names))
        if kind == "guard":
            d = r.choice(DIVISORS)
            return ("guard", d, self.block(depth - 1, safe + [d], names),
                    self.block(depth - 1, safe, names) if r.random() < 0.4 else [])
        test = (r.choice(["<", ">", "=="]), ("v", r.choice(names)), ("k", r.randrange(-20, 60)))
        return ("if", test, self.block(depth - 1, safe, names), self.block(depth - 1, safe, names))

    def text(self, e):
        if e[0] == "v":
            return e[1]
        if e[0] == "k":
            return f"({e[1]})"
        if e[0] == "cut":
            return f"({self.text(e[1])} % 1000)"
        return f"({self.text(e[1])} {e[0]} {self.text(e[2])})"

    def lines(self, body, pad):
        out = []
        for st in body:
            kind = st[0]
            if kind == "set":
                out.append(f"{pad}{st[1]} = {self.text(st[2])};")
            elif kind == "note":
                out.append(f"{pad}note({self.text(st[1])});")
            elif kind == "loop":
                out += [f"{pad}for (int {st[1]} = 0; {st[1]} < {self.text(st[2])}; {st[1]} = {st[1]} + 1) {{",
                        *self.lines(st[3], pad + "    "), f"{pad}}}"]
            elif kind == "check":
                out += [f"{pad}check({st[1]});", *self.lines(st[2], pad)]
            else:
                test = f"{st[1]} != 0 && {st[1]} != -1" if kind == "guard" else self.text(st[1])[1:-1]
                out += [f"{pad}if ({test}) {{", *self.lines(st[2], pad + "    ")]
                if st[3]:
                    out += [f"{pad}}} else {{", *self.lines(st[3], pad + "    ")]
                out.append(f"{pad}}}")
        return out

    def eval(self, e, env):
        op = e[0]
        if op == "v":
            return env[e[1]]
        if op == "k":
            return e[1]
        x = self.eval(e[1], env)
        if op == "cut":
            return cut(x, 1000)
        y = self.eval(e[2], env)
        return {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y, "^": lambda: x ^ y,
                "<": lambda: x < y, ">": lambda: x > y, "==": lambda: x == y,
                "/": lambda: divide(x, y), "%": lambda: x - y * divide(x, y)}[op]()

    def run(self, body, env, out):
        for st in body:
            kind = st[0]
            if kind == "set":
                env[st[1]] = self.eval(st[2], env)
            elif kind == "note":
                env["#"][0] = (env["#"][0] * 31 + self.eval(st[1], env)) % (1 << 32)
            elif kind == "loop":
                for i in range(self.eval(st[2], env)):
                    env[st[1]] = i
                    self.run(st[3], env, out)
            elif kind == "check":
                if env[st[1]] in (0, -1):
                    out.append(f"stopped {env['#'][0]}")
                    raise Exit
                self.run(st[2], env, out)
            else:
                d = env.get(st[1]) if kind == "guard" else None
                taken = d not in (0, -1) if kind == "guard" else self.eval(st[1], env)
                self.run(st[2] if taken else st[3], env, out)

    def program(self):
        r, functions, calls = self.r, [], []
        for f in range(r.randrange(1, 4)):
            self.quotients = []
            body = self.block(3, [], VALUES)
            functions.append((f, body))
            for _ in range(5):
                divisors = [r.choice([0, 0, -1, 1, 3, 7, -5, r.randrange(-99, 99)]) for _ in DIVISORS]
                calls.append((f, body, divisors + [r.randrange(-99, 999), r.randrange(-99, 99), r.choice([0, 0, 1, 2, 5, 9])]))
        r.shuffle(calls)
        out, noted, main_lines = [], [0], []
        try:
            for f, body, args in calls:
                env = dict(zip([*DIVISORS, "x", "y", "n"], args), s=1, t=2)
                env["#"] = noted
                main_lines.append(f'    printf("%d\\n", f{f}({", ".join(map(str, args))}));')
                self.run(body, env, out)
                out.append(str(cut(env["s"], 1000) * 3 + cut(env["t"], 1000)))
            out.append(str(noted[0]))
        except Exit:
            pass
        text = ["extern int printf(char* fmt, ...);", "extern void exit(int code);", "", "unsigned int noted = 0;", "",
                "__attribute__((noinline)) void note(int x) {", "    noted = noted * 31 + (unsigned int)x;", "}", "",
                "__attribute__((noinline)) void check(int d) {", "    if (d == 0 || d == -1) {",
                '        printf("stopped %u\\n", noted);', "        exit(0);", "    }", "}", ""]
        for f, body in functions:
            text += [f"__attribute__((noinline)) int f{f}(int a, int b, int c, int x, int y, int n) {{", "    int s = 1;",
                     "    int t = 2;", *self.lines(body, "    "), "    return (s % 1000) * 3 + t % 1000;", "}", ""]
        text += ["int main() {", *main_lines, '    printf("%u\\n", noted);', "    return 0;", "}"]
        out = [f"// OUTPUT: {line}" for line in out] + ["// EXIT: 0", ""]
        return "\n".join(out + text) + "\n"


if __name__ == "__main__":
    main(Gen)
