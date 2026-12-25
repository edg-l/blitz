#!/usr/bin/env python3
"""Generate programs of `switch`, `goto` and initializers, with their answer.

The other shapes have loops and `if`s, whose blocks nest. Here control enters a block from
several places and leaves it for any other: cases that fall through, share a body or stand
in another order than their values, `default` anywhere, a `switch` in a loop whose cases
`break` out of the one and `continue` the other, labels jumped to forwards out of nested
loops and backwards as a loop of their own. The operand is an `int`, a byte or a `long`,
with cases next to each other, far apart and negative.

The initializers are of nested structs and arrays, global and local: with braces and
without, with designators that go back or skip, and with less than there is to set.

Free of undefined behavior by construction. What is computed is unsigned, loops and jumps
back count to a small bound, every variable is set where it is declared at the top of the
function, and no jump passes a declaration.
"""
import itertools

import swarm

from gen_main import main

M = 0xFFFFFFFF


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Goto(Exception):
    pass


class Return(Exception):
    pass


class Leaf:
    TYPES = {"int": 2**31, "long": 2**62, "short": 2**15, "unsigned char": 256, "unsigned int": 2**32}

    def __init__(self, name):
        self.name, self.count = name, 1


class Array:
    def __init__(self, elem, count):
        self.elem, self.count = elem, count


class Struct:
    def __init__(self, name, members):
        self.name, self.members, self.count = name, members, len(members)


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        self.names = itertools.count()
        self.counters = []

    # Statements. Each is its lines and a function that does the same to the variables.

    def update(self):
        r = self.r
        name, k = r.choice("ab"), r.randrange(1, 1000)
        other = r.choice(["a", "b", "x", "y"])
        op = r.choice(["+", "^", "*"])

        def run(e):
            v = e[name]
            v = v + e[other] if op == "+" else v ^ e[other] if op == "^" else v * 31 + e[other]
            e[name] = (v + k) & M
        first = f"{name} * 31 + (unsigned int){other}" if op == "*" else f"({name} {op} (unsigned int){other})"
        return [f"{name} = {first} + {k}u;"], run

    def condition(self):
        r = self.r
        if r.random() < 0.5:
            name, k = r.choice("xy"), r.randrange(-6, 20)
            return f"{name} < {k}", lambda e: e[name] < k
        name, mask = r.choice("ab"), r.choice([1, 2, 3, 8, 64])
        return f"({name} & {mask}u) != 0u", lambda e: e[name] & mask != 0

    def leave(self, inside):
        """An `if` around a way out."""
        r = self.r
        text, test = self.condition()
        ways = [("return a ^ b;", Return())]
        if "loop" in inside:
            ways += [("continue;", Continue())] * 3
        if "loop" in inside or "switch" in inside:
            ways += [("break;", Break())] * 3
        ways += [(f"goto {label};", Goto(label)) for label in inside if label.startswith("L")] * 3
        line, way = r.choice(ways)

        def run(e):
            if test(e):
                raise way
        return ([f"if ({text})", f"    {line}"] if r.random() < 0.7 else [f"if ({text}) {{ {line} }}"]), run

    def switch(self, inside, depth):
        r = self.r
        scale, text, value = r.choice([
            (1, "x", lambda e: e["x"]),
            (1, "y", lambda e: e["y"]),
            (1, "x & 7", lambda e: e["x"] & 7),
            (1, "(unsigned char)(x * 3)", lambda e: e["x"] * 3 & 255),
            (1, "(int)(a & 15u) - 4", lambda e: (e["a"] & 15) - 4),
            (2**33, "(long)x * 8589934592l", lambda e: e["x"] * 2**33),
            (1, "(unsigned int)x", lambda e: e["x"] & M),
        ])
        pool = list(range(-4, 14)) if r.random() < 0.6 else [-2000000, -5, 0, 3, 9, 250, 255, 70000, 2000000000]
        if text == "(unsigned int)x" and r.random() < 0.5:
            pool = [k for k in pool if k >= 0] + [M, M - 2]
        pool = [k for k in pool if k * scale < 2**63]
        # Enough of them close together, and they go through a table.
        labels = r.sample(pool, r.randrange(1, min(len(pool), 10 if r.random() < 0.6 else 18)))
        if r.random() < 0.6:
            labels.insert(r.randrange(len(labels) + 1), None)
        wrap = (lambda k: k & M) if text == "(unsigned int)x" else (lambda k: k)
        lines, bodies, starts = [f"switch ({text}) {{"], [], {}
        for k in labels:
            starts[None if k is None else wrap(k * scale)] = len(bodies)
            suffix = "l" if scale != 1 else "u" if k is not None and k > 2**31 else ""
            lines.append("default:" if k is None else f"case {k * scale}{suffix}:")
            if r.random() < 0.25:
                continue
            block, run = self.block([*inside, "switch"], depth - 1, r.randrange(1, 3) if len(labels) < 10 else 1)
            lines += ["    " + x for x in block]
            bodies.append(run)
            if r.random() < 0.6:
                lines.append("    break;")
                bodies.append(None)
        lines += ["    a = a + 1u;", "}"]

        def last(e):
            e["a"] = (e["a"] + 1) & M
        bodies.append(last)

        def run(e):
            at = starts.get(value(e), starts.get(None))
            if at is None:
                return
            try:
                for body in bodies[at:]:
                    if body is None:
                        return
                    body(e)
            except Break:
                pass
        return lines, run

    def loop(self, inside, depth):
        r = self.r
        n, count = f"n{next(self.names)}", r.randrange(1, 6)
        self.counters.append(n)
        block, body = self.block([*inside, "loop"], depth - 1, r.randrange(1, 4))
        kind = r.choice(["for", "while", "do"])
        block = ["    " + x for x in block]
        if kind == "for":
            lines = [f"for ({n} = 0; {n} < {count}; {n}++) {{", *block, "}"]
        elif kind == "while":
            lines = [f"{n} = 0;", f"while ({n}++ < {count}) {{", *block, "}"]
        else:
            lines = [f"{n} = 0;", "do {", *block, f"}} while (++{n} < {count});"]

        def run(e):
            for _ in range(count):
                try:
                    body(e)
                except Continue:
                    pass
                except Break:
                    break
        return lines, run

    def labelled(self, inside, depth):
        """Statements some of which jump to the label after them, or before them."""
        r = self.r
        label = f"L{next(self.names)}"
        if r.random() < 0.7:
            block, body = self.block([*inside, label], depth - 1, r.randrange(2, 5))

            def run(e):
                try:
                    body(e)
                except Goto as jump:
                    if jump.args[0] != label:
                        raise
            return [*block, f"{label}:", "b = b + 3u;"], lambda e: (run(e), e.update(b=(e["b"] + 3) & M))
        n, count = f"n{next(self.names)}", r.randrange(1, 5)
        self.counters.append(n)
        block, body = self.block(inside, depth - 1, r.randrange(1, 4))

        def again(e):
            for _ in range(count):
                body(e)
        return [f"{n} = 0;", f"{label}:", *(block or [";"]), f"if (++{n} < {count}) goto {label};"], again

    def block(self, inside, depth, count):
        r = self.r
        parts = []
        for _ in range(count):
            roll = r.random()
            if roll < 0.35 or depth <= 0 and roll < 0.7:
                parts.append(self.update())
            elif depth <= 0 or roll < 0.5:
                parts.append(self.leave(inside))
            else:
                parts.append(r.choice([self.switch, self.switch, self.loop, self.labelled])(inside, depth))

        def run(e):
            for _, part in parts:
                part(e)
        return [x for lines, _ in parts for x in lines], run

    # Initializers.

    def type(self, depth):
        r = self.r
        roll = r.random()
        if depth == 0 or roll < 0.4:
            return Leaf(r.choice(list(Leaf.TYPES)))
        if roll < 0.65:
            return Array(self.type(depth - 1), r.randrange(1, 5))
        ty = Struct(f"S{next(self.names)}", [self.type(depth - 1) for _ in range(r.randrange(1, 4))])
        self.structs.append(ty)
        return ty

    def declare(self, ty, name):
        lengths = ""
        while isinstance(ty, Array):
            lengths += f"[{ty.count}]"
            ty = ty.elem
        return f"{'struct ' if isinstance(ty, Struct) else ''}{ty.name} {name}{lengths}"

    def value(self, ty, is_local):
        """A value the type holds: its text, and what it is given x."""
        r = self.r
        if is_local and r.random() < 0.3:
            k = r.randrange(50, 100)
            return f"x + {k}", lambda x: x + k
        k = r.randrange(Leaf.TYPES[ty.name] if r.random() < 0.3 else 100)
        return f"{k}{'l' if k >= 2**31 else ''}", lambda x: k

    def initializer(self, ty, is_local):
        """A braced list for `ty`: its text, and the value of each path it sets."""
        r = self.r
        if isinstance(ty, Leaf):
            text, value = self.value(ty, is_local)
            return text, {"": value}
        leaves = [(p, leaf) for p, leaf in self.leaves(ty)]
        parts = [f"[{i}]" if isinstance(ty, Array) else f".m{i}" for i in range(ty.count)]
        entries, sets, at = [], {}, 0
        for _ in range(r.randrange(1, len(leaves) + 3)):
            jumps = r.random() < 0.25
            if jumps:
                at = r.randrange(len(leaves))
            if at >= len(leaves):
                break
            path, leaf = leaves[at]
            part = next(p for p in parts if path == p or path.startswith((p + "[", p + ".")))
            of_part = [i for i, (p, _) in enumerate(leaves) if p == part or p.startswith((part + "[", part + "."))]
            inner = ty.elem if isinstance(ty, Array) else ty.members[parts.index(part)]
            if at == of_part[0] and not isinstance(inner, Leaf) and r.random() < 0.6:
                text, within = self.initializer(inner, is_local)
                # Its braces set all of the part, also what an earlier entry did.
                sets = {p: v for p, v in sets.items() if p not in [leaves[i][0] for i in of_part]}
                sets.update({part + p: v for p, v in within.items()})
                at = of_part[-1] + 1
                path = part
            else:
                text, sets[path] = self.value(leaf, is_local)
                at += 1
            entries.append(f"{path} = {text}" if jumps else text)
        return "{" + ", ".join(entries) + r.choice(["", ","]) + "}", sets

    def leaves(self, ty):
        if isinstance(ty, Leaf):
            return [("", ty)]
        inner = [ty.elem] * ty.count if isinstance(ty, Array) else ty.members
        names = [f"[{i}]" if isinstance(ty, Array) else f".m{i}" for i in range(ty.count)]
        return [(n + p, leaf) for n, t in zip(names, inner) for p, leaf in self.leaves(t)]

    def object(self, name, is_local):
        ty = self.type(3)
        while isinstance(ty, Leaf):
            ty = self.type(3)
        text, sets = self.initializer(ty, is_local)
        paths = [p for p, _ in self.leaves(ty)]
        reads = [f"a = a * 31u + (unsigned int){name}{p};" for p in paths]

        def run(e):
            for p in paths:
                e["a"] = (e["a"] * 31 + sets.get(p, lambda x: 0)(e["x"])) & M
        return f"{self.declare(ty, name)} = {text};", reads, run

    def program(self):
        r = self.r
        self.structs = []
        objects = [self.object("g0", False), self.object("l0", True), self.object("l1", True)]
        body, run = self.block([], 4, r.randrange(2, 6))
        inputs = [(r.randrange(-6, 16), r.randrange(-6, 16)) for _ in range(12)]
        out = []
        for x, y in inputs:
            e = {"a": 1, "b": 2, "x": x, "y": y}
            for _, _, read in objects:
                read(e)
            try:
                run(e)
            except Return:
                pass
            out.append(e["a"] ^ e["b"])
        lines = [f"// OUTPUT: {k}" for k in out] + ["// EXIT: 0", "", "extern int printf(char *fmt, ...);", ""]
        for ty in self.structs:
            members = [f"    {self.declare(m, f'm{i}')};" for i, m in enumerate(ty.members)]
            lines += [f"struct {ty.name} {{", *members, "};"]
        lines += [objects[0][0], "", "__attribute__((noinline)) unsigned int run(int x, int y) {",
                  "    unsigned int a = 1u;", "    unsigned int b = 2u;"]
        lines += [f"    int {n} = 0;" for n in self.counters]
        lines += [f"    {o[0]}" for o in objects[1:]]
        lines += ["    " + x for o in objects for x in o[1]]
        lines += ["    " + x for x in body] + ["    return a ^ b;", "}", "", "int main(void) {"]
        lines += [f'    printf("%u\\n", run({x}, {y}));' for x, y in inputs] + ["    return 0;", "}"]
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(Gen)
