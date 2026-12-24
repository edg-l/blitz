#!/usr/bin/env python3
"""Generate loops that carry more values than there are registers, with their answer.

A value a loop carries can live in a stack slot, which every way back to the loop's start
fills with the next round's. It goes wrong where something still needs this round's: code
after the loop, reached from the same branch, that computes its result from it, or a
second way back that leaves the value alone. So the loops have several ways out and back,
an inner loop, updates that read one another, and every value is read at the end.

Free of undefined behavior by construction: the integers are unsigned, indices are masked
into bounds, every loop counts its rounds, and the doubles stay whole and far below 2^53.
"""
import swarm

from gen_main import main

ALL = (1 << 64) - 1


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def term(self, names):
        """An operand of an integer update, as C and as a function of the values."""
        r = self.r
        if r.random() < 0.3:
            k = r.randrange(1, 100)
            return f"{k}ul", lambda env: k
        name = r.choice([n for n in names if n[0] == "v"])
        return name, lambda env: env[name]

    def updates(self, names, share):
        """Assignments to some of `names`, in C and as steps to run."""
        r, steps = self.r, []
        for name in names:
            if r.random() >= share:
                continue
            text, get = self.term(names)
            op = r.choice("+++-^") if name[0] == "v" else "+"
            if name[0] == "d":
                k = r.randrange(1, 50)
                text, get = f"{k}.0", lambda env, k=k: k
            fold = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "^": lambda a, b: a ^ b}[op]
            steps.append((f"{name} = {name} {op} {text};", name, get, fold))
        r.shuffle(steps)
        return steps

    def condition(self, names):
        r = self.r
        name, mask = r.choice([n for n in names if n[0] == "v"]), r.choice([1, 3, 7, 15])
        want = r.randrange(mask + 1)
        return f"({name} & {mask}ul) == {want}ul", lambda env: env[name] & mask == want

    @staticmethod
    def apply(env, steps):
        for _, name, get, fold in steps:
            value = fold(env[name], get(env))
            env[name] = value & ALL if name[0] == "v" else value

    def program(self):
        r = self.r
        names = [f"v{i}" for i in range(r.choice([5, 9, 13, 18, 26]))]
        names += [f"d{i}" for i in range(r.choice([0, 0, 3, 17]))]
        start = {n: r.randrange(1, 1000) for n in names}
        table = [r.randrange(1 << 16) for _ in range(16)]
        rounds = r.choice([1, 2, 5, 12])
        first, second = self.updates(names, 0.5), self.updates(names, r.choice([0.2, 0.8, 1]))
        inner = self.updates(names, 0.3) if r.random() < 0.6 else []
        skip = self.condition(names) if r.random() < 0.5 else None
        leave = self.condition(names) if r.random() < 0.6 else None
        stay = self.condition(names) if r.random() < 0.6 else None
        call = r.random() < 0.3

        env, left, seen = dict(start), rounds, 0
        while True:
            left -= 1
            self.apply(env, first)
            env["v0"] = (env["v0"] + table[env["v1"] & 15]) & ALL
            for _ in range(3 if inner else 0):
                self.apply(env, inner)
            seen += call
            if leave and leave[1](env):
                break
            if skip and skip[1](env):
                if left > 0:
                    continue
                break
            self.apply(env, second)
            if not (left > 0 and not (stay and stay[1](env))):
                break
        total = 0
        for n in names:
            total = (total * 31 + env[n]) & ALL

        text = lambda steps, depth: ["    " * depth + s[0] for s in steps]
        declare = [f"    {'unsigned long' if n[0] == 'v' else 'double'} {n} = "
                   f"{'(unsigned long)' if n[0] == 'v' else '(double)'}start[{i}];" for i, n in enumerate(names)]
        body = ["        left = left - 1;", *text(first, 2), "        v0 = v0 + table[v1 & 15ul];"]
        if inner:
            body += ["        for (int i = 0; i < 3; i = i + 1) {", *text(inner, 3), "        }"]
        if call:
            body.append("        note();")
        if leave:
            body.append(f"        if ({leave[0]}) break;")
        if skip:
            body.append(f"        if ({skip[0]}) continue;")
        body += text(second, 2)
        again = "left > 0" + (f" && !({stay[0]})" if stay else "")
        # `continue` goes to the condition, which a skipped round asks without `stay`.
        if skip and stay:
            body.append(f"        if ({stay[0]}) break;")
            again = "left > 0"
        out = [f"// OUTPUT: {total} {seen}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "", "int seen;",
               "__attribute__((noinline)) void note(void) { seen = seen + 1; }", "",
               "__attribute__((noinline)) unsigned long run(int* start, unsigned int* table, int left) {",
               *declare, "    do {", *body, f"    }} while ({again});", "    unsigned long total = 0ul;",
               *[f"    total = total * 31ul + (unsigned long){n};" for n in names], "    return total;", "}", "",
               "int main(void) {", f"    int start[{len(names)}];", "    unsigned int table[16];",
               *[f"    start[{i}] = {start[n]};" for i, n in enumerate(names)],
               *[f"    table[{i}] = {x}u;" for i, x in enumerate(table)],
               f"    unsigned long total = run(start, table, {rounds});",
               '    printf("%lu %d\\n", total, seen);', "    return 0;", "}"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(Gen)
