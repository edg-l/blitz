#!/usr/bin/env python3
"""Generate loops that shift and xor a value a bit at a time, with their answer.

`compile::xor_tables` reads such a chain from tables once it has shown that every bit of
the result is an xor of bits of one value. It goes wrong where a step is taken for linear
and is not, where a constant or a bit at the edge of the type is lost, and where something
else reads a step in between. So the same step is written every way C has for it, to the
left and to the right, in every width; and some programs add a carry, a second varying value
or a reader of the steps, which has to keep the chain as it is.

Some programs shift the byte along beside the value in a function of its own, which
`compile::linear_loop` computes at once where the two act alike.

Free of undefined behavior by construction: every value is unsigned but where a sign bit is
tested, every shift is by less than the width, and `short` and `char` are cast back after
each step.
"""
import swarm

from gen_main import main

TYPES = {8: "unsigned char", 16: "unsigned short", 32: "unsigned int", 64: "unsigned long"}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def poly(self):
        r = self.r
        return r.choice([r.getrandbits(self.w), r.getrandbits(self.w), 1 << r.randrange(self.w), self.all])

    def literal(self, x):
        return f"{x}ul" if self.w == 64 else f"{x}u"

    def back(self, text):
        """`text` as the type of the value, which C computes narrower types wider than."""
        return f"({self.type})({text})" if self.w < 32 else text

    def crc_step(self):
        """A shift by one, and a constant where the bit shifted out was set."""
        r, w, p = self.r, self.w, self.poly()
        left = r.random() < 0.4
        out = 1 << (w - 1) if left else 1
        shift = "(c << 1)" if left else "(c >> 1)"
        lit, bit = self.literal(p), self.literal(out)
        flipped = r.random() < 0.2
        forms = ["if", "if", "else", "mask"]
        forms += ["sign"] if left and w >= 32 else []
        forms += ["product"]
        form = r.choice(forms)
        one = f"((c >> {w - 1}) & {self.literal(1)})" if left else f"(c & {self.literal(1)})"

        def run(c):
            moved = (c << 1 if left else c >> 1) & self.all
            return moved ^ (p if bool(c & out) != flipped else 0)
        if form == "if":
            test = f"(c & {bit}) == 0" if flipped else r.choice([f"c & {bit}", f"(c & {bit}) != 0", f"(c & {bit}) == {bit}"])
            lines = [f"if ({test}) {{", f"    c = {self.back(f'{shift} ^ {lit}')};", "} else {", f"    c = {self.back(shift)};", "}"]
        elif form == "else":
            word = self.type
            test = f"(c & {bit}) != 0" if flipped else f"(c & {bit}) == 0"
            lines = [f"{word} out = {self.back(shift)};", f"if ({test}) {{", "    c = out;", "} else {", f"    c = {self.back(f'out ^ {lit}')};", "}"]
        elif form == "sign":
            signed = "int" if w == 32 else "long"
            test = f"({signed})c {'>=' if flipped else '<'} 0"
            lines = [f"if ({test}) {{", f"    c = {shift} ^ {lit};", "} else {", f"    c = {shift};", "}"]
        else:
            if flipped:
                one = f"({one} ^ {self.literal(1)})"
            term = f"(({self.literal(0)} - {one}) & {lit})" if form == "mask" else f"({one} * {lit})"
            lines = [f"c = {self.back(f'{shift} ^ {term}')};"]
        return lines, run

    def mix_step(self):
        """One of the other linear steps."""
        r, w = self.r, self.w
        by, x = r.randrange(1, w), self.poly()
        lit = self.literal(x)
        rot = lambda c: (c << by | c >> (w - by)) & self.all
        lines, run = r.choice([
            (f"c = {self.back(f'c ^ (c << {by})')};", lambda c: (c ^ c << by) & self.all),
            (f"c = c ^ (c >> {by});", lambda c: c ^ c >> by),
            (f"c = c ^ {lit};", lambda c: c ^ x),
            (f"c = c & {lit};", lambda c: c & x),
            (f"c = {self.back(f'(c << {by}) | (c >> {w - by})')};", rot),
            (f"c = {self.back(f'(c << {by}) + (c >> {w - by})')};", rot),
        ])
        return [lines], run

    def spoiler(self):
        """A step that is not linear."""
        x = self.poly() | 1
        lit = self.literal(x)
        two = 0
        while two.bit_count() < 2:
            two = self.r.getrandbits(self.w)
        both, one = self.literal(two), self.literal(two & -two)
        by = self.r.randrange(1, self.w)
        near = [
            # Several bits decide.
            ([f"if (c & {both}) {{", f"    c = c ^ {lit};", "}"], lambda c: c ^ x if c & two else c),
            ([f"if ((c & {both}) == {both}) {{", f"    c = c ^ {lit};", "}"], lambda c: c ^ x if c & two == two else c),
            # One does, between values more than a constant apart.
            ([f"if (c & {one}) {{", f"    c = c ^ (c >> {by});", "}"], lambda c: c ^ c >> by if c & two & -two else c),
        ]
        return self.r.choice(near * 2 + [
            ([f"c = {self.back(f'c + {lit}')};"], lambda c: (c + x) & self.all),
            ([f"c = {self.back(f'c * {lit}')};"], lambda c: (c * x) & self.all),
            ([f"c = c | {lit};"], lambda c: c | x),
            ([f"if (c > {lit}) {{", f"    c = c ^ {lit};", "}"], lambda c: c ^ x if c > x else c),
        ])

    def beside(self):
        """A loop that carries two values, with no loop around it."""
        r = self.r
        w, vw = r.choice([8, 16, 16, 32, 32, 64]), r.choice([8, 8, 16, 32])
        self.w, self.type, self.all = w, TYPES[w], (1 << w) - 1
        T, V, vall = TYPES[w], TYPES[vw], (1 << vw) - 1
        p, left = self.poly(), r.random() < 0.4
        # Which bit of each decides: the one that leaves, or now and then another.
        ends = (w - 1, vw - 1) if left else (0, 0)
        a, b = [end if r.random() < 0.85 else r.randrange(size) for end, size in zip(ends, (w, vw))]
        rounds = r.choice([1, 2, 3, 4, 5, 8, 8, 8, 8, 16])
        other = self.poly() if r.random() < 0.2 else p  # what the bit of `v` adds
        carry = r.random() < 0.12
        flip = r.random() < 0.2
        sign = "<<" if left else ">>"
        one, two = f"(({T})(c >> {a}) & 1)", f"(({T})(v >> {b}) & 1)"
        lit, zero = self.literal(p), self.literal(0)
        join = "+" if carry else "^"
        if other != p:
            lines = [f"{T} x = ({T})(({zero} - {one}) & {lit});", f"{T} y = ({T})(({zero} - {two}) & {self.literal(other)});",
                     f"c = ({T})(((c {sign} 1) {join} x) ^ y);"]
            flip = False
        elif r.random() < 0.5:
            lines = [f"{T} bit = ({T})({one} ^ {two});", f"c = ({T})(c {sign} 1);",
                     f"if (bit {'!=' if flip else '=='} 1) {{", f"    c = ({T})(c {join} {lit});", "}"]
        else:
            lines = [f"{T} bit = ({T})({one} ^ {two}{' ^ 1' if flip else ''});",
                     f"c = ({T})((c {sign} 1) {join} (({zero} - bit) & {lit}));"]
        step = f"v = ({V})(v {sign} 1);"
        lines = [step.replace("v = ", f"{V} next = ")] + lines + ["v = next;"]
        count = r.choice([f"unsigned char i = 0; i < {rounds}; i++", f"int i = 0; i < {rounds}; i = i + 1",
                          f"int i = {rounds}; i > 0; i = i - 1", f"unsigned short i = 3; i != {3 + rounds}; i++"])
        rest = r.random() < 0.4  # what is left of `v` counts too

        def run(v, c):
            for _ in range(rounds):
                x, y = c >> a & 1, v >> b & 1
                c = (c << 1 if left else c >> 1) & self.all
                v = (v << 1 if left else v >> 1) & vall
                if other != p:
                    x, y = p if x else 0, other if y else 0
                    c = ((c + x if carry else c ^ x) ^ y) & self.all
                elif (x ^ y) != flip:
                    c = (c + p if carry else c ^ p) & self.all
            return c ^ v & self.all if rest else c

        mul, start, n = r.getrandbits(31) | 1, r.getrandbits(w), r.randrange(1, 60)
        c = start
        for i in range(n):
            c = run(i * mul & vall, (c + i) & self.all)
        out = f"c ^ ({T})v" if rest else "c"
        return "\n".join([
            f"// OUTPUT: {c}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "",
            f"__attribute__((noinline)) {T} step({V} v, {T} c) {{", f"    for ({count}) {{",
            *["        " + x for x in lines], "    }", f"    return ({T})({out});", "}", "",
            "int main(int argc, char** argv) {", f"    {T} c = {self.literal(start)};",
            f"    for (int k = 0; k < {n}; k = k + 1) {{",
            f"        c = step(({V})((unsigned long)k * {mul}ul), ({T})(c + ({T})k));", "    }",
            '    printf("%lu\\n", (unsigned long)c);', "    return 0;", "}"]) + "\n"

    def program(self):
        r = self.r
        if r.random() < 0.3:
            return self.beside()
        self.w = r.choice([8, 16, 16, 32, 32, 32, 64])
        self.type, self.all = TYPES[self.w], (1 << self.w) - 1
        body, runs = [], []
        for _ in range(r.choice([1, 1, 1, 2])):
            lines, run = self.crc_step() if r.random() < 0.8 else self.mix_step()
            body += ["{"] + ["    " + x for x in lines] + ["}"]
            runs.append(run)
        if r.random() < 0.25:
            lines, run = self.spoiler()
            body += lines
            runs.append(run)
        steps, n = r.choice([2, 3, 4, 4, 5, 6, 7, 8, 8, 8, 8, 12, 16]), r.randrange(1, 40)
        leak = r.random() < 0.12
        if leak:
            body.append("seen = seen + c;")
        at = r.choice([0, 0, max(0, self.w - 8)])
        start, last = r.choice([0, self.all, r.getrandbits(self.w)]), r.choice([0, 0, self.all])
        mul, add = r.randrange(1, 200) | 1, r.randrange(256)
        data = [(i * mul + add) & 255 for i in range(64)]
        take = f"data[i] << {at}" if at else "data[i]"
        if self.w == 64:
            take = take.replace("data[i]", "(unsigned long)data[i]")
        elif at == 24:
            take = take.replace("data[i]", "(unsigned int)data[i]")
        alone = r.random() < 0.15  # steps over the byte by itself, as when a table is filled
        T = self.type
        enter = f"{T} old = c;\n        c = {self.back(take)};" if alone else f"c = {self.back(f'c ^ ({take})')};"
        leave = ["        c = c ^ old;"] if alone else []
        c, seen = start, 0
        for i in range(n):
            old = c
            c = data[i] << at & self.all if alone else (c ^ data[i] << at) & self.all
            for _ in range(steps):
                for run in runs:
                    c = run(c)
                if leak:
                    seen = (seen + c) & (1 << 64) - 1
            c = c ^ old if alone else c
        c ^= last
        out = [f"// OUTPUT: {c} {seen}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "",
               f"__attribute__((noinline)) {T} run(unsigned char* data, int n, unsigned long* to) {{",
               f"    {T} c = {self.literal(start)};", "    unsigned long seen = 0;",
               "    for (int i = 0; i < n; i = i + 1) {", f"        {enter}",
               f"        for (int k = 0; k < {steps}; k = k + 1) {{",
               *["            " + x for x in body], "        }", *leave, "    }", "    *to = seen;",
               f"    return {self.back(f'c ^ {self.literal(last)}')};", "}", "",
               "int main(int argc, char** argv) {", "    unsigned char data[64];", "    unsigned long seen = 0;",
               "    for (int i = 0; i < 64; i = i + 1) {", f"        data[i] = (unsigned char)((i * {mul} + {add}) & 255);", "    }",
               f"    unsigned long c = (unsigned long)run(data, {n}, &seen);",
               '    printf("%lu %lu\\n", c, seen);', "    return 0;", "}"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(Gen)
