#!/usr/bin/env python3
"""Generate loops whose `if`s choose what a total adds or an element becomes, with
their answer.

`vectorize::flatten` runs both arms in every lane and picks with a mask, which is
wrong first where a comparison's order, sign or width is, or where an arm that
leaves the total alone is forgotten. So these vary: the element type; every
comparison, against constants at, around and past the type's ends, another array and the
counter; `if`, `if`/`else`, `else if` chains, nested `if`s, `&&` and `||`, an element between two
constants or outside them, one end read without its sign now and then, with divisions
and widenings of it on either side; `?:`;
one to three totals under add, subtract, and, or, xor, or keeping the largest or the
smallest, spelled with the comparison either way round; a largest or smallest kept with
the counter where it was first or last found; counters running either way; right
shifts, and short loops over an element's bits inside the loop; a condition or an arm that
reads a value an earlier `if` chose; elements stored from a choice; lengths around a
vector's; elements read once into a variable or again at each use, in the arms too; a
cell read, stored to under a branch or in a short loop, and read again; elements stored
in one arm, in both, along a chain or two to an arm, in an array the caller sees and in a
local one, where a store the program does not make may be added; and near misses, which are a total used as a condition, one reset in an
arm, a store in an arm, a way out, and a division in an arm.

Free of undefined behavior by construction. Signed values stay under 2^20 wherever
they are added or multiplied and loops run at most 70 times; the ends of the type only
meet comparisons, bitwise operations and unsigned arithmetic. The program is run here
to get its answer.
"""
import re

import swarm

from gen_main import main

BITS = {"char": 8, "unsigned char": 8, "short": 16, "unsigned short": 16,
        "int": 32, "unsigned int": 32}
COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
           ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
COMBINE = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "&": lambda a, b: a & b,
           "|": lambda a, b: a | b, "^": lambda a, b: a ^ b, "max": max, "min": min}


def signed(ty):
    return not ty.startswith("unsigned")


def fit(ty, v):
    v &= (1 << BITS[ty]) - 1
    return v - (1 << BITS[ty]) if signed(ty) and v >> (BITS[ty] - 1) else v


def literal(v):
    return "(-2147483647 - 1)" if v == -(1 << 31) else f"({v})"


class Leave(Exception):
    pass


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    # A value or statement is a pair: its C text and a function of the environment.

    def constant(self, compared):
        """One the element may meet: near the ends of its type where only compared."""
        r = self.r
        top = 1 << (BITS[self.ty] - 1)
        if compared and BITS[self.ty] < 32 and r.random() < 0.25:
            # Past the type's ends, where a comparison is decided before it runs.
            k = r.choice([top, 2 * top - 1, 2 * top, 2 * top + 3, -1, -top - 1, -2 * top + 5])
            return literal(k), lambda e: k
        ends = [0, 1, 2, top - 1, top - 2]
        ends += [-1, -top, 1 - top] if signed(self.ty) else [top, top + 1, 2 * top - 1]
        k = r.choice(ends) if compared and r.random() < 0.5 else r.randrange(-90 if signed(self.ty) else 0, 100)
        if self.ty == "unsigned int":
            return f"(unsigned int){k}u" if k >= 1 << 31 else f"(unsigned int){k}", lambda e: k
        return literal(k), lambda e: k

    def element(self):
        name = self.r.choice(["v", "v", "w"])
        return name, lambda e: e[name]

    def comparison(self):
        r = self.r
        op = r.choice(list(COMPARE))
        a = self.element()
        kind = r.random()
        if kind < 0.6:
            b = self.constant(True)
        elif kind < 0.9 or BITS[self.ty] < 32:
            b = self.element()
        else:
            b = f"({self.ty})i", lambda e: e["i"]
        if self.chosen and r.random() < 0.2:
            a = "c", lambda e: e["c"]
        if r.random() < 0.2:
            a, b = b, a
        return f"{a[0]} {op} {b[0]}", lambda e: COMPARE[op](a[1](e), b[1](e))

    def in_range(self):
        """Whether an element lies between two constants, or outside them, with the ends
        among the values elements have. Now and then one end is read without a sign."""
        return self.range_of(self.element())

    def range_of(self, x):
        r = self.r
        base = r.randrange(-50 if signed(self.ty) else 0, 60)
        if signed(self.ty) and r.random() < 0.7:
            base = r.choice([-2, -1, -1, 0, 0, 1])
        low, high = base, base + r.choice([0, 1, 5, 9, 30, 90])
        inside = r.random() < 0.6
        ends = [(r.choice([">=", ">"]) if inside else r.choice(["<", "<="]), low),
                (r.choice(["<=", "<"]) if inside else r.choice([">", ">="]), high)]
        # The one whose operands lose their sign.
        bare = r.randrange(0, 2) if signed(self.ty) and r.random() < 0.25 else None
        texts, tests = [], []
        for at, (op, k) in enumerate(ends):
            if at == bare:
                left, right = f"(unsigned int){x[0]}", f"(unsigned int){literal(k)}"
                tests.append(lambda e, op=op, k=k: COMPARE[op](x[1](e) & 0xFFFFFFFF, k & 0xFFFFFFFF))
            else:
                left, right = x[0], f"(unsigned int){k}" if self.ty == "unsigned int" else literal(k)
                tests.append(lambda e, op=op, k=k: COMPARE[op](x[1](e), k))
            turned = {">": "<", ">=": "<=", "<": ">", "<=": ">="}[op]
            texts.append(f"{left} {op} {right}" if r.random() < 0.7 else f"{right} {turned} {left}")
        if r.random() < 0.5:
            texts.reverse()
        join = all if inside else any
        return f" {'&&' if inside else '||'} ".join(texts), lambda e: join(t(e) for t in tests)

    def ranged(self, t):
        """A range that guards a division, which keeps the branch a branch. What is computed
        from the element there may use what the range says of its sign, and the other arm may
        want the same value without it."""
        r = self.r
        x, by, name = self.element(), r.randrange(1, 9), f"t{t}"
        cond = self.range_of(x)
        k = r.choice([2, 3, 7, 8, 10, 16, 100, 641, 1 << 20])
        divided = lambda a, d: abs(a) // d * (1 if a >= 0 else -1)
        # Computed as 32 bits in C too: an unsigned element is divided as one.
        reads = [
            (f"{x[0]} / {k}", lambda e: divided(x[1](e), k)),
            (f"{x[0]} % {k}", lambda e: x[1](e) - divided(x[1](e), k) * k),
            (f"((long){x[0]} * 5 >> 3)", lambda e: x[1](e) * 5 >> 3),
            (f"(long){x[0]} / {k}", lambda e: divided(x[1](e), k)),
        ]
        yes = r.choice(reads)
        no = yes if r.random() < 0.3 else r.choice(reads)
        other = r.random() < 0.4

        def run(e):
            if cond[1](e):
                e[name] = fit(self.sum, e[name] ^ (1000 // ((e["i"] & 7) + by)) ^ yes[1](e))
            elif other:
                e[name] = fit(self.sum, e[name] ^ no[1](e))
        lines = [f"if ({cond[0]}) {{",
                 f"    {name} = {name} ^ ({self.sum})(1000 / ((i & 7) + {by})) ^ ({self.sum})({yes[0]});"]
        if other:
            lines += ["} else {", f"    {name} = {name} ^ ({self.sum})({no[0]});"]
        return lines + ["}"], run

    def merged(self, t):
        """A small value that one side of a branch changes, read as an index is once both sides
        have met. What it can be there is what each way in proves. The changed one may be a
        long cut short, which leaves its register's upper half set."""
        r = self.r
        x, by, name, q = self.element(), r.randrange(1, 9), f"t{t}", f"q{t}"
        mask, end = r.choice([15, 63, 255]), r.choice([3, 9, 12])
        less = end + r.choice([-2, 0, 1, 2, 5])
        k = r.choice([2, 3, 7, 8, 10, 100])
        divided = lambda a, d: abs(a) // d * (1 if a >= 0 else -1)
        text, change = r.choice([
            (f"{q} - {less}", lambda v, e: v - less),
            (f"{q} - {less}", lambda v, e: v - less),
            (f"(int)((long){x[0]} * 1103515245)", lambda v, e: fit("int", x[1](e) * 1103515245)),
        ])
        read, f = r.choice([
            (f"{q} / {k}", lambda v: divided(v, k)),
            (f"{q} % {k}", lambda v: v - divided(v, k) * k),
            (f"((long){q} * 5 >> 3)", lambda v: v * 5 >> 3),
            (f"((long)(unsigned int){q} * 5 >> 3)", lambda v: (v & 0xFFFFFFFF) * 5 >> 3),
        ])

        def run(e):
            v = x[1](e) & mask
            if v > end:
                e[name] = fit(self.sum, e[name] ^ (1000 // ((e["i"] & 7) + by)))
                v = change(v, e)
            e[name] = fit(self.sum, e[name] ^ f(v))
        return [f"int {q} = (int){x[0]} & {mask};",
                f"if ({q} > {end}) {{",
                f"    {name} = {name} ^ ({self.sum})(1000 / ((i & 7) + {by}));",
                f"    {q} = {text};",
                "}",
                f"{name} = {name} ^ ({self.sum})({read});"], run

    def condition(self):
        if self.r.random() < 0.12:
            return self.in_range()
        a = self.comparison()
        k = self.r.random()
        if k < 0.8:
            return a
        b = self.comparison()
        if k < 0.9:
            return f"{a[0]} && {b[0]}", lambda e: a[1](e) and b[1](e)
        return f"{a[0]} || {b[0]}", lambda e: a[1](e) or b[1](e)

    def value(self):
        """What a total combines: in range for a sum of 70 of them."""
        r = self.r
        k = r.choice([1, 2, 3, 5, 8])
        options = [
            self.constant(False),
            (f"({self.sum}){k}", lambda e: k),
            ("i", lambda e: e["i"]),
            (f"({self.sum})s * {k}", lambda e: e["s"] * k),
        ]
        if BITS[self.ty] < 32 or not signed(self.ty):
            options += [(f"v * {k}", lambda e: e["v"] * k), ("w", lambda e: e["w"]),
                        ("(v + w)", lambda e: e["v"] + e["w"])]
        else:
            options += [("(v & 65535)", lambda e: e["v"] & 65535), ("(w & 4095)", lambda e: e["w"] & 4095)]
        if self.chosen and (BITS[self.ty] < 32 or not signed(self.ty)):
            options.append(("c", lambda e: e["c"]))
        by = r.randrange(0, BITS[self.ty])
        # A shifted 32-bit element is masked: one at an end of its type is still large.
        if BITS[self.ty] < 32:
            options += [(f"(v >> {by})", lambda e: e["v"] >> by)] * 2
        options.append((f"((w >> {by}) & 1023)", lambda e: (e["w"] >> by) & 1023))
        if self.sum == "int":
            # Never positive, so a largest that starts too high shows.
            options += [("0 - (w & 4095) - 1", lambda e: -(e["w"] & 4095) - 1)] * 2
        text, f = r.choice(options)
        return f"({self.sum})({text})", f

    def operation(self, t):
        return self.r.choice("+-") if self.kind[t] == "+" else self.kind[t]

    def combined(self, op, total, value):
        """What `step` leaves in the total: the value is converted before it is compared."""
        return fit(self.sum, COMBINE[op](total, fit(self.sum, value)))

    def step(self, t, op, value):
        """The statement that combines `value` into the total `t`."""
        name = f"t{t}"
        if op not in ("max", "min"):
            return f"{name} = {name} {op} {value};"
        r = self.r
        order = r.choice([">", ">="] if op == "max" else ["<", "<="])
        turned = {">": "<", ">=": "<=", "<": ">", "<=": ">="}[order]
        return r.choice([
            f"{name} = {value} {order} {name} ? {value} : {name};",
            f"{name} = {name} {turned} {value} ? {value} : {name};",
            f"{name} = {name} {order} {value} ? {name} : {value};",
            f"if ({value} {order} {name}) {{ {name} = {value}; }}",
        ])

    def update(self, t):
        op = self.operation(t)
        value = self.value()
        name = f"t{t}"

        def run(e):
            e[name] = self.combined(op, e[name], value[1](e))
        return [self.step(t, op, value[0])], run

    def position(self, t):
        """The total `t` kept with the counter where it was found, the first or the last
        time, or something near the counter."""
        r = self.r
        value, name = self.value(), f"t{t}"
        order = r.choice(([">", ">", ">="] if self.kind[t] == "max" else ["<", "<", "<="]))
        turned = {">": "<", ">=": "<=", "<": ">", "<=": ">="}[order]
        refused = {">": "<=", ">=": "<", "<": ">=", "<=": ">"}[order]
        at, where = r.choice([("i", lambda i: i)] * 6 + [("i + 1", lambda i: i + 1), ("7 - i", lambda i: 7 - i)])

        def run(e):
            x = fit(self.sum, value[1](e))
            if COMPARE[order](x, e[name]):
                e[name], e["at"] = x, where(e["i"])
        x = value[0]
        return r.choice([
            [f"if ({x} {order} {name}) {{", f"    {name} = {x};", f"    at = {at};", "}"],
            [f"if ({name} {turned} {x}) {{", f"    at = {at};", f"    {name} = {x};", "}"],
            [f"at = {x} {refused} {name} ? at : {at};", f"{name} = {x} {order} {name} ? {x} : {name};"],
        ]), run

    def arm(self, targets, depth):
        """A sequence of statements for one side."""
        r = self.r
        parts = []
        for _ in range(r.choice([0, 1, 1, 1, 2])):
            if depth < 2 and r.random() < 0.3:
                parts.append(self.choice(targets, depth + 1))
            else:
                parts.append(self.update(r.choice(targets)))
        return self.sequence(parts)

    def sequence(self, parts):
        def run(e):
            for _, f in parts:
                f(e)
        return [line for lines, _ in parts for line in lines], run

    def choice(self, targets, depth=0):
        r = self.r
        cond = self.condition()
        yes = self.arm(targets, depth)
        if not yes[0]:
            yes = self.update(r.choice(targets))
        no = self.arm(targets, depth) if r.random() < 0.6 else ([], lambda e: None)
        lines = [f"if ({cond[0]}) {{"] + ["    " + x for x in yes[0]]
        if no[0]:
            lines += ["} else {"] + ["    " + x for x in no[0]]
        lines.append("}")
        return lines, lambda e: yes[1](e) if cond[1](e) else no[1](e)

    def pick(self):
        """An element or a constant: ((condition, yes, no), the value as an element)."""
        cond, yes = self.comparison(), self.element()
        no = self.r.choice([self.element(), self.constant(False)])
        return (cond[0], yes[0], no[0]), lambda e: fit(self.ty, (yes if cond[1](e) else no)[1](e))

    def bits(self, t):
        """A short loop over the bits of the element, inside the loop."""
        r = self.r
        first, rounds = r.randrange(0, 3), r.choice([1, 2, 4, 8, 15, 16, 17])
        step = r.choice([1, 1, 1, 2])
        values = [first + k * step for k in range(rounds) if first + k * step < 32]
        mask, name = r.choice([1, 1, 3, 255]), f"t{t}"
        op = self.operation(t)
        text, f = r.choice([
            (f"((v >> k) & {mask})", lambda e, k: (e["v"] >> k) & mask),
            (f"((w >> k) & {mask}) * k", lambda e, k: ((e["w"] >> k) & mask) * k),
            (f"(((v ^ i) >> k) & {mask})", lambda e, k: (((e["v"] & 0xFFFFFFFF) ^ e["i"]) >> k) & mask
             if self.ty == "unsigned int" else ((e["v"] ^ e["i"]) >> k) & mask),
        ])
        guard = r.random() < 0.3

        def run(e):
            for k in values:
                if not guard or e["v"] > k:
                    e[name] = self.combined(op, e[name], f(e, k))
        body = [self.step(t, op, f"({self.sum})({text})")]
        if guard:
            body = [f"if (v > ({self.ty})k) {{", f"    {body[0]}", "}"]
        lines = [f"for (int k = {first}; k < {values[-1] + 1}; k = k + {step}) {{"]
        return lines + ["    " + x for x in body] + ["}"], run

    def reread(self, t):
        """A cell read, perhaps stored to, and read again: the second read may only reuse
        the first where nothing was stored between them on any path."""
        r = self.r
        at = r.choice([None, None, r.randrange(0, 70)])
        cell, name = f"b[{'i' if at is None else at}]", f"t{t}"
        to = r.choice([None, r.randrange(0, 70)])
        target = f"b[{'i' if to is None else to}]"
        read = self.step(t, self.kind[t], f"({self.sum})({cell} & 1023)")
        k, cond, shape = r.randrange(0, 100), self.comparison(), r.choice(["arm", "arms", "loop", "none"])
        rounds = r.choice([1, 2, 5])

        def load(e):
            v = e["b"][e["i"] if at is None else at] & 1023
            e[name] = self.combined(self.kind[t], e[name], v)

        def put(e, v):
            e["b"][e["i"] if to is None else to] = v

        def run(e):
            load(e)
            if shape in ("arm", "arms"):
                if cond[1](e):
                    put(e, k)
                elif shape == "arms":
                    load(e)
            elif shape == "loop":
                for j in range(rounds):
                    load(e)
                    put(e, j * 3 + 1)
            load(e)
        middle = {
            "arm": [f"if ({cond[0]}) {{", f"    {target} = {k};", "}"],
            "arms": [f"if ({cond[0]}) {{", f"    {target} = {k};", "} else {", f"    {read}", "}"],
            "loop": [f"for (int j = 0; j < {rounds}; j = j + 1) {{", f"    {read}",
                     f"    {target} = j * 3 + 1;", "}"],
            "none": [],
        }[shape]
        return [read] + middle + [read], run

    def arm_stores(self):
        """Stores in the arms of a branch, to this round's element or the next one's, after
        a read of the element, a store to it, both or neither. An index is now and then
        spelled another way, which the compiler has to see may be the same element."""
        r = self.r

        respelled = r.choice([0, 0.2, 0.8])

        def index(at):
            by = r.choice([1, 2, 3])
            return f"i + {by + at} - {by}" if r.random() < respelled else "i + 1" if at else "i"

        def put(cells):
            """Stores to the given cells, as text and effect."""
            stores = [(at, *r.choice([self.element(), self.constant(False)])) for at in cells]

            def run(e):
                for at, _, f in stores:
                    e["b"][e["i"] + at] = fit(self.ty, f(e))
            return [f"b[{index(at)}] = {text};" for at, text, _ in stores], run

        shape = r.choice(["one", "one", "both", "both", "chain", "pairs", "apart"])
        cells = {"pairs": r.choice([[0, 1], [1, 0], [0, 0]])}.get(shape, [0])
        yes = put(cells)
        no = {"one": lambda: None, "apart": lambda: put([1]), "chain": lambda: put([0]),
              "both": lambda: put([0]), "pairs": lambda: put(cells)}[shape]()
        middle = put([0]) if shape == "chain" and r.random() < 0.7 else None
        first, second = self.condition(), self.condition()
        if r.random() < 0.6:
            op, x = r.choice(list(COMPARE)), self.element()
            first = f"{x[0]} {op} b[i]", lambda e: COMPARE[op](x[1](e), e["b"][e["i"]])
        # What the early read found is out of date after the store that follows it.
        early = self.kind and r.random() < 0.5
        before = put([0]) if r.random() < (0.6 if early else 0.3) else None
        flip = shape == "one" and r.random() < 0.3
        after = self.kind and r.random() < 0.6

        def total(e):
            e["t0"] = self.combined(self.kind[0], e["t0"], e["b"][e["i"]] & 1023)
        read = self.step(0, self.kind[0], f"({self.sum})(b[i] & 1023)") if self.kind else ""

        def run(e):
            if early:
                total(e)
            if before:
                before[1](e)
            taken = first[1](e)
            if shape == "one":
                if taken != flip:
                    yes[1](e)
            elif taken:
                yes[1](e)
            elif shape == "chain" and second[1](e):
                if middle:
                    middle[1](e)
            else:
                no[1](e)
            if after:
                total(e)
        indent = lambda lines: ["    " + x for x in lines]
        lines = ([read] if early else []) + (before[0] if before else [])
        lines.append(f"if ({first[0]}) {{")
        # An arm the frontend is given empty is still an arm.
        lines += (["} else {"] + indent(yes[0])) if flip else indent(yes[0])
        if shape == "chain":
            lines += [f"}} else if ({second[0]}) {{"] + indent(middle[0] if middle else [])
        if no:
            lines += ["} else {"] + indent(no[0])
        lines.append("}")
        if after:
            lines.append(read)
        return lines, run

    def near_miss(self):
        r = self.r
        k = r.randrange(0, 60)
        kind = r.choice(["reads", "reset", "store", "leave", "divide"])

        def run(e):
            if kind == "reads" and e["t0"] > k:
                e["t0"] = fit(self.sum, e["t0"] - k)
            elif kind == "reset" and e["v"] > k:
                e["t0"] = k
            elif kind == "store" and e["v"] > k:
                e["b"][e["i"]] = 7
            elif kind == "leave" and e["v"] == k:
                raise Leave
            elif kind == "divide" and e["v"] != 0:
                e["t0"] = fit(self.sum, e["t0"] ^ (100 // abs(e["v"]) * (1 if e["v"] > 0 else -1)))
        text = {
            "reads": (f"t0 > {k}", f"t0 = t0 - {k};"),
            "reset": (f"v > {k}", f"t0 = {k};"),
            "store": (f"v > {k}", "b[i] = 7;"),
            "leave": (f"v == {k}", "break;"),
            "divide": ("v != 0", f"t0 = t0 ^ ({self.sum})(100 / v);"),
        }[kind]
        return [f"if ({text[0]}) {{", f"    {text[1]}", "}"], run

    def program(self):
        r = self.r
        self.ty = r.choice(["int"] * 4 + ["unsigned int"] * 3 + list(BITS) * 2)
        self.sum = "unsigned int" if self.ty == "unsigned int" or r.random() < 0.3 else "int"
        self.chosen = False
        n = r.choice([0, 1, 3, 4, 5, 8, 15, 16, 17, 33, 64, 67])
        totals = r.randrange(1, 4) if BITS[self.ty] == 32 or r.random() < 0.3 else 0
        self.kind = [r.choice([*"++++&|^", "max", "min", "max"]) for _ in range(totals)]
        s = r.randrange(0, 100)
        parts = []
        stores = totals == 0 or r.random() < 0.3
        if r.random() < 0.4:
            (cond, yes, no), picked = self.pick()

            def choose(e):
                e["c"] = picked(e)
            parts.append(([f"{self.ty} c = {no};", f"if ({cond}) {{", f"    c = {yes};", "}"]
                          if r.random() < 0.5 else
                          [f"{self.ty} c = {cond} ? {yes} : {no};"], choose))
            self.chosen = True
        if totals:
            for _ in range(r.randrange(1, 4)):
                targets = r.sample(range(totals), r.randrange(1, totals + 1))
                k = r.random()
                parts.append(self.choice(targets) if k < 0.7 else
                             self.update(targets[0]) if k < 0.85 else self.bits(targets[0]))
            if r.random() < 0.15:
                parts.append(self.near_miss())
            if r.random() < 0.4:
                parts.append(self.ranged(r.randrange(totals)))
            if r.random() < 0.3:
                parts.append(self.merged(r.randrange(totals)))
            if r.random() < 0.25:
                # After the choice of `c`, which its condition may read.
                parts.insert(r.randrange(int(self.chosen), len(parts) + 1), self.reread(r.randrange(totals)))
        searches = totals > 0 and r.random() < 0.2
        if searches:
            # Any other total is updated beside it and none reads it.
            t = r.randrange(totals)
            self.kind[t] = r.choice(["max", "min"])
            parts = parts[:int(self.chosen)] + [self.position(t)]
            parts += [self.update(o) for o in range(totals) if o != t]
            stores = stores and r.random() < 0.3
        if r.random() < (0.1 if searches else 0.4):
            parts.insert(r.randrange(int(self.chosen), len(parts) + 1), self.arm_stores())
            stores = stores and r.random() < 0.3
        if stores:
            (cond, yes, no), stored = self.pick()
            value = f"{cond} ? {yes} : {no}"
            if r.random() < 0.5:
                by, x = r.randrange(0, BITS[self.ty]), r.choice("vw")
                value, stored = f"{x} >> {by}", lambda e: e[x] >> by
                if r.random() < 0.3:
                    value = f"(unsigned int){x} >> {by}"
                    stored = lambda e: (e[x] & 0xFFFFFFFF) >> by

            def store(e):
                e["b"][e["i"]] = fit(self.ty, stored(e))
            parts.append(([f"b[i] = {value};"], store))
        body = self.sequence(parts)

        top = 1 << (BITS[self.ty] - 1)
        k1, k2, k3 = (r.randrange(1, 60) | 1 for _ in range(3))
        # Small values, with one in eight at an end of the type, the lowest and the highest in turn,
        # and one at zero or just below it, where a sign is decided. Or all on one side of zero,
        # which is where a largest or smallest that starts at zero is wrong.
        extreme = [k for k in self.kind if k in ("max", "min")]
        one_sign = r.random() < (0.25 if extreme else 0.1)
        below = r.random() < {"max": 0.8, "min": 0.2}.get(extreme[0] if extreme else None, 0.5)
        least = ((-130 if below else 5) if one_sign else -50) if signed(self.ty) else 0
        def cell(i, k):
            if one_sign:
                return fit(self.ty, (i * k + k3) % 120 + least)
            if i % 8 == k % 8:
                return fit(self.ty, top - (i // 8 & 1))
            if i % 8 == (k + 3) % 8:
                return fit(self.ty, 0 - (i // 8 & 1))
            return fit(self.ty, (i * k + k3) % 120 + least)
        def fill(name, k):
            low = f"- {-least}" if least < 0 else f"+ {least}"
            end = f"({self.ty})({'2147483648u' if BITS[self.ty] == 32 else top} - (i / 8 & 1))"
            small = f"    {name}[i] = (i * {k} + {k3}) % 120 {low};"
            if one_sign:
                return [small]
            return [small,
                    f"    if (i % 8 == {k % 8}) {{", f"        {name}[i] = {end};", "    }",
                    f"    if (i % 8 == {(k + 3) % 8}) {{", f"        {name}[i] = ({self.ty})(0 - (i / 8 & 1));", "    }"]
        a, w, b = [cell(i, k1) for i in range(70)], [cell(i, k2) for i in range(70)], list(range(70))
        starts = [r.choice([0, 1, 1000, -1 if self.sum == "int" else 77]) for _ in range(totals)]
        # Mostly one the first elements beat.
        far = {"max": -9000 if self.sum == "int" else 0, "min": 9000}
        starts = [far[k] if k in far and r.random() < 0.7 else v for k, v in zip(self.kind, starts)]
        none, down = r.choice([-1, 0, 500]), r.random() < 0.2
        e = {"s": s, "b": b, "at": none, **{f"t{t}": v for t, v in enumerate(starts)}}
        try:
            for i in reversed(range(n)) if down else range(n):
                e.update(i=i, v=a[i], w=w[i])
                body[1](e)
        except Leave:
            pass
        check = 0
        for v in b:
            check = (check * 31 + v) & 0xFFFFFFFF

        fmt = "%d" if self.sum == "int" else "%u"
        expect = "".join(f"// OUTPUT: {e[f't{t}']}\n" for t in range(totals))
        expect += f"// OUTPUT: {e['at']}\n" * searches + f"// OUTPUT: {check}\n"
        out = [f'    printf("{fmt}\\n", t{t});' for t in range(totals)]
        out += ['    printf("%d\\n", at);'] * searches
        limit = str(n) if r.random() < 0.5 else "n"
        ty = self.ty
        local = r.random() < 0.5
        lines = [f"__attribute__((noinline)) void f({ty}* a, {ty}* w0, {ty}* {'out' if local else 'b'}, int n, int s) {{"]
        if local:
            lines += [f"    {ty} b[70];", "    for (int i = 0; i < 70; i = i + 1) {", "        b[i] = out[i];", "    }"]
            out += ["    for (int i = 0; i < 70; i = i + 1) {", "        out[i] = b[i];", "    }"]
        lines += [f"    {self.sum} t{t} = {v};" for t, v in enumerate(starts)]
        lines += [f"    int at = {none};"] * searches
        lines.append(f"    for (int i = {limit} - 1; i >= 0; i = i - 1) {{" if down else
                     f"    for (int i = 0; i < {limit}; i = i + 1) {{")
        text = body[0]
        for name, array in ("v", "a"), ("w", "w0"):
            # How many of the uses read the array again. Where all do, nothing reads it first.
            again = r.choice([0, 0, 0.5, 1])
            text = [re.sub(rf"\b{name}\b", lambda m: f"{array}[i]" if r.random() < again else m[0], x)
                    for x in text]
            if again < 1:
                lines.append(f"        {ty} {name} = {array}[i];")
        lines += ["        " + x for x in text] + ["    }"] + out + ["}", ""]
        lines += ["int main(int argc, char** argv) {", f"    {ty} a[70];", f"    {ty} w[70];", f"    {ty} b[70];",
                  "    for (int i = 0; i < 70; i = i + 1) {"]
        lines += ["    " + x for x in fill("a", k1) + fill("w", k2)] + ["        b[i] = i;", "    }"]
        lines += [f"    f(a, w, b, {n}, {s});", "    unsigned int check = 0;",
                  "    for (int i = 0; i < 70; i = i + 1) {",
                  "        check = check * 31 + (unsigned int)b[i];", "    }",
                  '    printf("%u\\n", check);', "    return 0;", "}"]
        return f"{expect}// EXIT: 0\n\nextern int printf(char* fmt, ...);\n\n" + "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(Gen)
