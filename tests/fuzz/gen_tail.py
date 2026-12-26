#!/usr/bin/env python3
"""Generate functions that call themselves or each other in tail position, with their answer.

`return f(n - 1, b, a + x)` is a jump back to the top with every parameter replaced
at once. What can go wrong is a parameter read after its replacement, state of one
invocation seen by the next, and a call taken for a tail call that is not one. So
these vary: how many parameters, past the six that travel in registers, and their
widths; arguments swapped, shifted along, and computed from each other; one to three
tail calls and which arm holds them; one to three functions, each calling any of them;
loops before the calls; a local
array, sometimes handed to the next invocation, which reads it after filling its own;
stores through a pointer parameter; a second call whose result is used; and `musttail` on the
calls that hand over no local array.

Beside them stands a web of small functions that call each other anywhere but in tail position, which the
inliner may expand around a cycle as long as that ends (`inline::callgraph::CallFacts`).

Free of undefined behavior by construction. `n` falls by at least one a call and the
function returns at zero. Every other argument is masked to its parameter's range,
at most 4095, so no `int` sum of the few terms here comes near 2^31. A local array is
filled before it is read, and the caller whose array is read has not returned. The program is run here to get its answer.
"""
import swarm

from gen_main import main

RANGE = {"int": 4095, "long": 4095, "unsigned int": 4095,
         "short": 4095, "unsigned char": 255}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        r = self.r
        self.count = r.choice([1, 2, 2, 3, 3, 4, 6, 8])
        self.types = [r.choice(["int", "int", "int", "long", "unsigned int", "short",
                                "unsigned char"]) for _ in range(self.count)]
        self.local = r.random() < 0.4
        self.filled = False
        self.escapes = self.local and r.random() < 0.4
        self.memory = r.random() < 0.5
        self.twice = r.random() < 0.2
        self.must = r.random() < 0.5
        self.names = ["f", "g", "h"][:r.choice([1, 1, 2, 2, 3])]

    def value(self):
        """(C text of type int, function of env): 0 to 2^16."""
        r = self.r
        p, q = r.randrange(self.count), r.randrange(self.count)
        k = r.choice([1, 2, 3, 5, 7])
        options = [
            (f"(int)p{p}", lambda e: e["p"][p]),
            (f"(int)p{p}", lambda e: e["p"][p]),
            (f"((int)p{p} + (int)p{q})", lambda e: e["p"][p] + e["p"][q]),
            (f"((int)p{p} * {k})", lambda e: e["p"][p] * k),
            (f"((int)p{p} ^ {k})", lambda e: e["p"][p] ^ k),
            (f"(n * {k})", lambda e: e["n"] * k),
            ("s", lambda e: e["s"]),
        ]
        if self.filled:
            options.append((f"a[(int)p{p} & 3]", lambda e: e["a"][e["p"][p] & 3]))
        if self.escapes:
            options += [(f"q[(int)p{p} & 3]", lambda e: e["q"][e["p"][p] & 3])] * 2
        if self.memory:
            options.append((f"m[(int)p{p} & 7]", lambda e: e["m"][e["p"][p] & 7]))
        return r.choice(options)

    def argument(self, i):
        """The next value of parameter `i`, in its type."""
        r = self.r
        ty, top = self.types[i], RANGE[self.types[i]]
        if r.random() < 0.4:
            same = [j for j in range(self.count) if RANGE[self.types[j]] <= top]
            j = r.choice(same)
            return f"({ty})p{j}", lambda e: e["p"][j]
        a, b = self.value(), self.value()
        return (f"({ty})(({a[0]} + {b[0]}) & {top})",
                lambda e: (a[1](e) + b[1](e)) & top)

    def call(self):
        """(C text, function of env giving whom it calls, its n, parameters and q, and the
        `return` of the call)."""
        r = self.r
        to = r.choice(self.names)
        k = r.choice([1, 1, 1, 2, 3])
        args = [self.argument(i) for i in range(self.count)]
        q = r.choice(["a", "a", "q"]) if self.escapes else None
        text = ", ".join([f"n - {k}"] + (["m"] if self.memory else [])
                         + ([q] if q else []) + [a for a, _ in args])
        # The array of a caller that has jumped is gone.
        must = self.must and q != "a" and r.random() < 0.7
        leave = "__attribute__((musttail)) return" if must else "return"
        return (f"{to}({text})", lambda e: (to, e["n"] - k, [g(e) for _, g in args], e.get(q)),
                leave)

    def condition(self):
        a, b = self.value(), self.r.choice([1, 2, 4])
        return f"(({a[0]}) & {b}) != 0", lambda e: (a[1](e) & b) != 0

    def before(self):
        """What an invocation does before it calls again."""
        r = self.r
        lines, runs = [], []
        if self.local:
            v = self.value()
            lines += ["int a[4];", "for (int i = 0; i < 4; i = i + 1) {",
                      f"    a[i] = ({v[0]} & 4095) + i;", "}"]
            self.filled = True

            def fill(e, v=v):
                x = v[1](e) & 4095
                e["a"] = [x + i for i in range(4)]
            runs.append(fill)
        for _ in range(r.randrange(0, 4)):
            kind, v = r.random(), self.value()
            if kind < 0.3 and self.memory:
                at = r.randrange(8)
                lines.append(f"m[{at}] = {v[0]} & 4095;")

                def run(e, v=v, at=at):
                    e["m"][at] = v[1](e) & 4095
            elif kind < 0.5:
                times = r.choice([1, 3, 8])
                lines += [f"for (int j = 0; j < {times}; j = j + 1) {{",
                          f"    s = (s + {v[0]} + j) & 4095;", "}"]

                def run(e, v=v, times=times):
                    for j in range(times):
                        e["s"] = (e["s"] + v[1](e) + j) & 4095
            else:
                lines.append(f"s = (s ^ {v[0]}) & 4095;")

                def run(e, v=v):
                    e["s"] = (e["s"] ^ v[1](e)) & 4095
            runs.append(run)
        return lines, runs

    def function(self):
        """(C lines of a body, function of an invocation's state giving either its answer
        or the call it ends with). `call` runs a function to its end."""
        r = self.r
        self.filled = False
        lines, runs = self.before()
        result = self.value()
        calls = [(self.condition(), self.call()) for _ in range(r.randrange(0, 3))]
        last = self.call()
        nested = self.call()

        def step(call, n, p, q, m):
            e = {"n": n, "p": p, "m": m, "s": 0, "q": q}
            if n <= 0:
                return (e["p"][0] + (m[3] if self.memory else 0)) & 65535, None
            for run in runs:
                run(e)
            if self.twice and n < 5:
                return (call(*nested[1](e), m) + result[1](e)) & 65535, None
            return None, next((g for (_, c), (_, g, _) in calls if c(e)), last[1])(e)

        body = ["if (n <= 0) {",
                "    return ((int)p0" + (" + m[3]" if self.memory else "") + ") & 65535;",
                "}", "int s = 0;"] + lines
        if self.twice:
            body += ["if (n < 5) {", f"    return ({nested[0]} + {result[0]}) & 65535;", "}"]
        for (cond, _), (text, _, leave) in calls:
            body += [f"if ({cond}) {{", f"    {leave} {text};", "}"]
        body.append(f"{last[2]} {last[0]};")
        return body, step

    def web(self):
        """(C text of functions w0 to wk, function of (which, n, x, state) giving what a call returns)."""
        r = self.r
        count = r.randrange(2, 7)
        heads, bodies, runs = [], [], []
        for i in range(count):
            base, k, large = r.randrange(9), r.choice([1, 3, 5, 9]), r.random() < 0.25
            calls = [(r.randrange(count), r.choice([1, 1, 2, 3]), r.choice([0, 1, 6, 511]))
                     for _ in range(r.choice([1, 1, 2, 2]))]
            op = r.choice(["+", "^", "-"])
            attr = r.choice(["static ", "static ", "static inline ", "", "static __attribute__((noinline)) "])
            head = f"{attr}int w{i}(int n, int x)"
            text = [f"    if (n <= 0) return x + {base};", f"    seen = (seen * 3 + x + {i}) & 65535;"]
            if large:
                text += ["    int t[4];", f"    for (int i = 0; i < 4; i = i + 1) t[i] = (x * {k} + i) & 1023;",
                         "    x = t[x & 3] + t[seen & 3];"]
            terms = [f"w{to}(n - {less}, (x ^ {mix}) & 1023)" for to, less, mix in calls]
            # Each call is a statement: the order of two in one expression is not said.
            text += [f"    int r{j} = {term};" for j, term in enumerate(terms)]
            text.append(f"    return (r0 * {k}" + (f" {op} r1" if len(terms) == 2 else "") + " + x) & 4095;")
            heads.append(head + ";")
            bodies.append(head + " {\n" + "\n".join(text) + "\n}\n")

            def run(n, x, state, i=i, base=base, k=k, large=large, calls=calls, op=op):
                if n <= 0:
                    return x + base
                state[0] = (state[0] * 3 + x + i) & 65535
                if large:
                    t = [(x * k + j) & 1023 for j in range(4)]
                    x = t[x & 3] + t[state[0] & 3]
                got = [runs[to](n - less, (x ^ mix) & 1023, state) for to, less, mix in calls]
                total = got[0] * k + x
                if len(got) == 2:
                    total = {"+": got[0] * k + got[1], "-": got[0] * k - got[1], "^": (got[0] * k) ^ (got[1] + x)}[op]
                    total += 0 if op == "^" else x
                return total & 4095
            runs.append(run)
        return "int seen;\n" + "\n".join(heads) + "\n" + "\n".join(bodies), runs

    def program(self):
        r = self.r
        functions = {name: self.function() for name in self.names}

        def call(name, n, p, q, m):
            while True:
                answer, following = functions[name][1](call, n, p, q, m)
                if following is None:
                    return answer
                name, n, p, q = following

        params = ", ".join(["int n"] + (["int* m"] if self.memory else [])
                           + (["int* q"] if self.escapes else [])
                           + [f"{ty} p{i}" for i, ty in enumerate(self.types)])
        main_body, answers = [], []
        first = [11, 22, 33, 44]
        memory = [(i * 37) & 255 for i in range(8)]
        for _ in range(3):
            n = r.choice([0, 1, 2, 7, 40, 200])
            p = [r.randrange(0, RANGE[ty] + 1) for ty in self.types]
            args = ", ".join([str(n)] + (["m"] if self.memory else [])
                             + (["q"] if self.escapes else []) + [str(v) for v in p])
            main_body.append(f'printf("%d\\n", f({args}));')
            answers.append(call("f", n, p, first, memory))
        if self.memory:
            main_body.append('printf("%d %d\\n", m[0], m[5]);')
            answers.append(f"{memory[0]} {memory[5]}")
            main_body = ["int m[8];", "for (int i = 0; i < 8; i = i + 1) {",
                         "    m[i] = (i * 37) & 255;", "}"] + main_body
        if self.escapes:
            main_body = ["int q[4];"] + [f"q[{i}] = {v};" for i, v in enumerate(first)] + main_body
        web, runs = self.web()
        state = [0]
        for _ in range(3):
            which, n, x = r.randrange(len(runs)), r.choice([0, 1, 4, 9]), r.randrange(1024)
            main_body.append(f'printf("%d ", w{which}({n} + argc, {x}));')
            main_body.append('printf("%d\\n", seen);')
            answers.append(f"{runs[which](n + 1, x, state)} {state[0]}")
        expect = "".join(f"// OUTPUT: {a}\n" for a in answers)
        text = web + "\n" + "".join(f"int {name}({params});\n" for name in self.names[1:])
        for name, (body, _) in functions.items():
            attr = "__attribute__((noinline)) " if r.random() < 0.3 else ""
            text += (f"{attr}int {name}({params}) {{\n"
                     + "".join(f"    {x}\n" for x in body) + "}\n\n")
        return (f"{expect}// EXIT: 0\n\nextern int printf(char* fmt, ...);\n\n{text}"
                + "int main(int argc, char** argv) {\n"
                + "".join(f"    {x}\n" for x in main_body) + "    return 0;\n}\n")


if __name__ == "__main__":
    main(Gen)
