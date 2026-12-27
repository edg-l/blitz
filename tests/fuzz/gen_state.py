#!/usr/bin/env python3
"""Generate a loop driven by a state variable, with its answer.

The shape `compile::specialize` copies loops for and `gen_c.py` seldom builds: a
variable that only ever holds a few constants, assigned in the arms of a chain
that tests it. Around it goes everything a copy of the loop has to carry
correctly -- loads, stores and calls in the arms, one condition that picks an argument
and is branched on after the call, accumulators that cross from
one state to another, volatile and atomic accesses, `asm` statements, stores of a byte
inside an int, arrays that are global or thread-local, a second constant-valued flag,
ways out of the middle of the loop, and values read after it.

Free of undefined behavior by construction: every value is masked to 16 bits
after each step, so no expression overflows; indices are masked into bounds;
every loop has a constant trip count or counts up to one; everything is
initialized. Because no value is ever negative, each statement means the same in
C and in Python, and the program is run here to get the answer it predicts.
"""
import swarm

from gen_main import main

ACCS = ["a", "b", "k"]
MASK = 65535


class Gen:
    """Writes one body twice, as C and as Python, a line at a time."""

    def __init__(self, seed):
        self.r = swarm.source(seed)
        self.c, self.py = [], []
        self.names = 0

    def line(self, depth, c, py=None):
        self.c.append("    " * depth + c)
        self.py.append("    " * depth + (py if py is not None else c.rstrip(";")))

    def block(self, depth, cond, body, orelse=None):
        # What is expected changes where the code goes, never what it computes.
        expected = self.r.choice([None, None, 0, 1])
        test = cond if expected is None else f"__builtin_expect({cond}, {expected})"
        self.c.append("    " * depth + f"if ({test}) {{")
        self.py.append("    " * depth + f"if {cond}:")
        self.py.append("    " * (depth + 1) + "pass")
        body(depth + 1)
        if orelse:
            self.c.append("    " * depth + "} else {")
            self.py.append("    " * depth + "else:")
            self.py.append("    " * (depth + 1) + "pass")
            orelse(depth + 1)
        self.c.append("    " * depth + "}")

    def condition(self):
        r = self.r
        return r.choice([
            lambda: f"(c & {r.choice([1, 2, 4, 6, 8])}) != 0",
            lambda: f"c > {r.randrange(20, 230)}",
            lambda: f"(c & 7) == {r.randrange(8)}",
            lambda: f"({r.choice(ACCS)} & {r.choice([1, 3, 5])}) == 0",
            lambda: f"i > {r.randrange(1, 60)}",
        ])()

    def effect(self, depth):
        r = self.r
        x, y = r.choice(ACCS), r.choice(ACCS)
        kind = r.randrange(11)
        if kind == 0:
            self.line(depth, f"{x} = ({x} + c * {r.randrange(1, 9)}) & {MASK};")
        elif kind == 1:
            self.line(depth, f"{x} = ({x} ^ ({y} + {r.randrange(1, 99)})) & {MASK};")
        elif kind == 2:
            self.line(depth, f"out[{x} & 63] = (unsigned char)(c & 127);",
                      f"out[{x} & 63] = c & 127")
        elif kind == 3:
            at = f"(i + {r.randrange(64)}) & 63"
            self.line(depth, f"{x} = ({x} + (int)out[{at}]) & {MASK};",
                      f"{x} = ({x} + out[{at}]) & {MASK}")
        elif kind == 4:
            self.line(depth, f"{x} = step({y}, c);")
        elif kind in (6, 7):
            self.sync(depth, x, y)
        elif kind == 8:
            self.overlap(depth, x, y)
        elif kind == 9:
            self.assembly(depth)
        elif kind == 10:
            self.told(depth, x, y)
        else:
            self.line(depth, f"{x} = ({x} + 1) & {MASK};")

    def told(self, depth, x, y):
        """A call that returns nothing between two uses of one condition.

        The call overwrites the flags, so the condition has to be computed again after it.
        """
        r = self.r
        cond, yes, no = self.condition(), r.randrange(99), r.randrange(99)
        self.line(depth, f"tell(&cell[{y} & 7], {cond} ? {yes} : {no});",
                  f"tell(cell, {y} & 7, {yes} if {cond} else {no})")
        self.block(depth, cond,
                   lambda d: self.line(d, f"{x} = ({x} + {r.randrange(1, 99)}) & {MASK};"),
                   (lambda d: self.line(d, f"{x} = ({x} ^ {r.randrange(1, 99)}) & {MASK};"))
                   if r.random() < 0.5 else None)

    def sync(self, depth, x, y):
        """A volatile or atomic access between plain ones to the same cell.

        The plain store before it and the plain load after it are what a pass that
        does not see the access would drop or answer from the stored value.
        """
        r = self.r
        self.names += 1
        n = self.names
        array, ty, at, mask = r.choice([
            ("out", "unsigned char", f"{y} & 63", 255),
            ("cell", "int", f"{y} & 7", 65535),
        ])
        self.line(depth, f"int at{n} = {at};", f"at{n} = {at}")
        cell = f"{array}[at{n}]"
        if r.random() < 0.5:
            self.line(depth, f"{cell} = ({ty})(c & 127);", f"{cell} = c & 127")
        val = f"(({x} + {r.randrange(99)}) & {mask})"
        old = f"was{n}"
        op = r.randrange(8)
        if op == 0:
            self.line(depth, f"{ty} {old} = __atomic_exchange_n(&{cell}, {val}, 5);",
                      f"{old} = {cell}; {cell} = {val}")
        elif op == 1:
            # The sum of an int cell stays far below overflow: every operand is under
            # 2**16 and a program runs a few thousand rounds at most.
            add = f"(c & {r.choice([1, 15, 255])})"
            wrap = " & 255" if array == "out" else ""
            self.line(depth, f"{ty} {old} = __atomic_fetch_add(&{cell}, {add}, 5);",
                      f"{old} = {cell}; {cell} = ({cell} + {add}){wrap}")
        elif op == 2:
            want = r.choice(["(c & 127)", "0", f"({y} & 127)"])
            self.line(depth, f"{ty} {old} = {want};", f"{old} = {want}")
            self.line(depth, f"int won{n} = __atomic_compare_exchange_n"
                             f"(&{cell}, &{old}, {val}, 0, 5, 5);",
                      f"won{n} = int({cell} == {old}); {old} = {cell}; "
                      f"{cell} = {val} if won{n} else {cell}")
            self.line(depth, f"{y} = ({y} + won{n}) & {MASK};")
        elif op == 3:
            self.line(depth, f"volatile {ty}* p{n} = &{cell};", "pass")
            self.line(depth, f"*p{n} = {val};", f"{cell} = {val}")
            self.line(depth, f"{ty} {old} = *p{n};", f"{old} = {cell}")
        elif op in (6, 7):
            # `sub` of what the cell may not hold would wrap an int below zero.
            name, sign = r.choice([("and", "&"), ("or", "|"), ("xor", "^")])
            by = f"(c & {r.choice([1, 15, 255])})"
            new = f"{cell} {sign} {by}"
            if op == 6:
                self.line(depth, f"{ty} {old} = __atomic_fetch_{name}(&{cell}, {by}, 5);",
                          f"{old} = {cell}; {cell} = {new}")
            else:
                # Nobody reads what this returns.
                self.line(depth, f"__atomic_{name}_fetch(&{cell}, {by}, {r.choice([0, 3, 5])});",
                          f"{cell} = {new}")
                self.line(depth, f"{ty} {old} = {cell};", f"{old} = {cell}")
        elif op == 4:
            self.line(depth, f"__atomic_store_n(&{cell}, {val}, {r.choice([0, 3, 5])});", f"{cell} = {val}")
            self.line(depth, f"{ty} {old} = __atomic_load_n(&{cell}, 5);", f"{old} = {cell}")
        else:
            self.line(depth, f"__atomic_thread_fence({r.choice([0, 2, 3, 5])});", "pass")
            self.line(depth, f"{ty} {old} = {cell};", f"{old} = {cell}")
        if r.random() < 0.4:
            # Nothing but the access reads the store before it, which this one covers.
            self.line(depth, f"{cell} = ({ty})({y} & 127);", f"{cell} = {y} & 127")
            self.line(depth, f"{x} = ({x} + {old} * 3) & {MASK};")
        else:
            self.line(depth, f"{x} = ({x} + {old} * 3 + {cell}) & {MASK};")

    def assembly(self, depth):
        """An `asm` statement whose outputs are sums of its inputs.

        It fills every register it says it overwrites, so a value the compiler left in
        one comes out wrong. No more registers are named than the machine has: at most
        three outputs, four inputs and one the compiler takes for itself, of thirteen.
        """
        r = self.r
        self.names += 1
        n = self.names
        letters = dict(a="eax", b="ebx", c="ecx", d="edx", S="esi", D="edi")
        free = r.sample(list(letters), len(letters))
        registers = list(letters.values()) + [f"r{i}d" for i in range(8, 16)]

        def place():
            return free.pop() if free and r.random() < 0.4 else "r"

        inputs = r.sample(ACCS + ["i", "c"], r.randrange(5))
        outputs = []
        for x in r.sample(ACCS, r.randrange(4)):
            sign = r.choice(["=&", "+"])
            outputs.append((x, sign, place()))
        reads = [(x, "m" if x in ACCS and r.random() < 0.15 else place()) for x in inputs]
        named = {letters[at] for *_, at in outputs + reads if at in letters}
        spare = [reg for reg in registers if reg not in named]
        # The operands that may be anywhere need registers too.
        most = 13 - 8 if outputs or reads else len(spare)
        trashed = r.sample(spare, r.randrange(most + 1))

        text = [f"movl $-{7 + i}, %%{reg}" for i, reg in enumerate(trashed)]
        vectors = r.random() < 0.3
        if vectors:
            text.append("pcmpeqd %%xmm0, %%xmm0; pcmpeqd %%xmm3, %%xmm3")
        if r.random() < 0.3:
            text.append("pushq $-1; pushq $-1; addq $16, %%rsp")
        results = []
        for i, (x, sign, _) in enumerate(outputs):
            addend = r.randrange(99)
            text.append(f"{'movl' if sign == '=&' else 'addl'} ${addend}, %{i}")
            terms = [str(addend)] + ([x] if sign == "+" else [])
            for j, name in enumerate(inputs):
                if r.random() < 0.7:
                    text.append(f"addl %{len(outputs) + j}, %{i}")
                    terms.append(name)
            text.append(f"andl ${MASK}, %{i}")
            results.append(f"({' + '.join(terms)}) & {MASK}")
        clobbers = [f'"{"r" + reg[1:] if reg[0] == "e" else reg[:-1]}"' for reg in trashed]
        clobbers += ['"xmm0"', '"xmm3"'] if vectors else []
        clobbers += ['"cc"', '"memory"']
        self.line(depth,
                  f'asm volatile("{"; ".join(text)}" : '
                  + ", ".join(f'"{sign}{at}"({x})' for x, sign, at in outputs) + " : "
                  + ", ".join(f'"{at}"({x})' for x, at in reads) + " : "
                  + ", ".join(clobbers) + ");",
                  ", ".join(x for x, *_ in outputs) + " = " + ", ".join(results)
                  if outputs else "pass")

    def overlap(self, depth, x, y):
        """A store of an int and one of a byte inside it, then a read of either.

        What the int's other bytes hold afterwards is what a pass that takes the second
        store for a cover of the first, or the first for the answer to the read, loses.
        """
        r = self.r
        self.names += 1
        n = self.names
        byte = r.randrange(2)
        shift = 8 * byte
        self.line(depth, f"int at{n} = {y} & 7;", f"at{n} = {y} & 7")
        cell = f"cell[at{n}]"
        self.line(depth, f"unsigned char* p{n} = (unsigned char*)&{cell};", "pass")
        self.line(depth, f"{cell} = {x};")
        # `*p`, since the passes that look for one address see `p[0]` as another.
        first, second = f"*p{n}", f"p{n}[1]"
        self.line(depth, f"{second if byte else first} = (unsigned char)({y} & 127);",
                  f"{cell} = ({cell} & {MASK ^ (255 << shift)}) | (({y} & 127) << {shift})")
        if r.random() < 0.7:
            self.line(depth, f"{x} = ({x} + {cell}) & {MASK};")
        else:
            other = r.randrange(2)
            self.line(depth, f"{x} = ({x} + (int){second if other else first}) & {MASK};",
                      f"{x} = ({x} + (({cell} >> {8 * other}) & 255)) & {MASK}")

    def go(self, depth, states, codes, flag):
        """Assign the next state: outright, by a choice, or not at all."""
        r = self.r

        def assign(d):
            if r.random() < 0.85:
                self.line(d, f"s = {codes[r.randrange(states)]};")
            if flag and r.random() < 0.4:
                self.line(d, f"f = {r.randrange(2)};")

        if r.random() < 0.65:
            self.block(depth, self.condition(), assign, assign if r.random() < 0.8 else None)
        else:
            assign(depth)

    def machine(self, depth):
        r = self.r
        states = r.randrange(2, 6)
        codes = r.sample(range(0, 12), states)
        flag = r.random() < 0.4
        n = r.randrange(1, 64)
        self.line(depth, f"s = {codes[0]};")
        self.line(depth, "f = 0;")
        self.line(depth, "i = 0;")
        self.c.append("    " * depth + f"while (i < {n}) {{")
        self.py.append("    " * depth + f"while i < {n}:")
        d = depth + 1
        self.line(d, "c = (int)in[i];", "c = inp[i]")

        def arm(k):
            def body(d):
                for _ in range(r.randrange(0, 3)):
                    self.effect(d)
                if r.random() < 0.15:
                    def leave(d):
                        if r.random() < 0.5:
                            self.effect(d)
                        self.line(d, "break;")
                    self.block(d, self.condition(), leave)
                if flag and r.random() < 0.5:
                    self.block(d, f"f == {r.randrange(2)}", self.effect)
                self.go(d, states, codes, flag)
            return body

        def chain(k):
            if k == states - 1:
                return arm(k)
            return lambda d: self.block(d, f"s == {codes[k]}", arm(k), chain(k + 1))

        chain(0)(d)
        if r.random() < 0.3:
            self.effect(d)
        self.line(d, "i = i + 1;")
        self.c.append("    " * depth + "}")
        # Read after the loop: the counter, the state and the accumulators.
        self.line(depth, f"a = (a + i * 3 + s) & {MASK};")
        if r.random() < 0.5:
            self.block(depth, f"s == {r.choice(codes)}", self.effect)

    def program(self):
        r = self.r
        mul, add = r.randrange(3, 99, 2), r.randrange(256)
        if r.random() < 0.5:
            trips = r.randrange(2, 5)
            self.c.append(f"    for (int r = 0; r < {trips}; r = r + 1) {{")
            self.py.append(f"    for r in range({trips}):")
            self.line(2, "b = (b + r) & 65535;")
            self.machine(2)
            self.c.append("    }")
        else:
            self.machine(1)

        env = {}
        exec("def step(x, y):\n    return ((x * 3) ^ y) & 65535\n"
             "def tell(cell, at, x):\n    cell[at] = (cell[at] * 3 + x) & 65535\n"
             "def run(inp, out, cell):\n    a = b = k = s = f = c = i = 0\n"
             + "\n".join(self.py) + "\n    return a, b, k, s, i\n", env)
        inp = [(j * mul + add) & 255 for j in range(64)]
        out = [0] * 64
        cell = [0] * 8
        a, b, k, s, i = env["run"](inp, out, cell)
        total = sum(v * (j + 1) for j, v in enumerate(out)) + sum(v & MASK for v in cell)
        total &= MASK
        body = "\n".join(self.c)
        # Where each array is: in the frame, the module's, or the thread's.
        inside, outside = [], []
        for array in ["unsigned char in[64];", "unsigned char out[64];", "int cell[8];"]:
            place = r.randrange(6)
            if place < 2:
                outside.append(["_Thread_local ", ""][place] + array)
            else:
                inside.append("    " + array)
        inside, outside = "\n".join(inside), "\n".join(outside)
        return f"""// EXIT: 0
// OUTPUT: {a} {b} {k} {s} {i} {total}
// GENERATED by tests/fuzz/gen_state.py -- do not edit by hand.

extern int printf(char* fmt, ...);
{outside}

__attribute__((noinline))
int step(int x, int y) {{
    return ((x * 3) ^ y) & 65535;
}}

__attribute__((noinline))
void tell(int* at, int x) {{
    *at = (*at * 3 + x) & 65535;
}}

int main(int argc, char** argv) {{
{inside}
    for (int j = 0; j < 64; j = j + 1) {{
        in[j] = (unsigned char)((j * {mul} + {add}) & 255);
        out[j] = (unsigned char)0;
    }}
    for (int j = 0; j < 8; j = j + 1) {{
        cell[j] = 0;
    }}
    int a = 0;
    int b = 0;
    int k = 0;
    int s = 0;
    int f = 0;
    int c = 0;
    int i = 0;
{body}
    int total = 0;
    for (int j = 0; j < 64; j = j + 1) {{
        total = (total + (int)out[j] * (j + 1)) & 65535;
    }}
    for (int j = 0; j < 8; j = j + 1) {{
        total = (total + (cell[j] & 65535)) & 65535;
    }}
    printf("%d %d %d %d %d %d\\n", a, b, k, s, i, total);
    return 0;
}}
"""


if __name__ == "__main__":
    main(Gen)
