#!/usr/bin/env python3
"""Generate programs that look at the bits of floats, and at floats made of bits.

A union written through one member and read through another moves bits between the register
files, whole or in part: a double made of two words, the high half of a double, a struct of
two floats copied as eight bytes. The forwarding of stores to loads takes those bits from
what was stored, and stores of parts go into the whole. So these vary: the members written and read,
the width and place of each, branches and calls between them, and whether the union is a
local one, one behind a pointer, or an element of an array.

There is no predicted answer: cc gives it.

Free of undefined behavior by construction: C lets a union be read through any member, every
byte is set first, and shifts are by constants below the width. A float whose bits may be those of a NaN
is moved, compared and stored but never computed with, since which NaN comes out is not C's
to say. What is computed with comes from an integer of at most 16 bits.
"""
import swarm

from gen_main import main

# Each member, the unsigned type of its value or None for a float, and its C type.
MEMBERS = {
    "d": None, "f[0]": None, "f[1]": None, "pair.a": None, "pair.b": None,
    "l": "unsigned long", "i[0]": "unsigned int", "i[1]": "unsigned int",
    "s[0]": "unsigned short", "s[1]": "unsigned short", "s[3]": "unsigned short",
    "c[0]": "unsigned char", "c[5]": "unsigned char", "c[7]": "unsigned char",
}
UNION = """typedef union {
    double d;
    float f[2];
    struct { float a; float b; } pair;
    unsigned long l;
    unsigned int i[2];
    unsigned short s[4];
    unsigned char c[8];
} U;"""
FLOATS = {"d": "double", "f[0]": "float", "f[1]": "float", "pair.a": "float", "pair.b": "float"}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def constant(self):
        r = self.r
        return r.choice([0, 1, 0x7FF, 0x80000000, 0x3FF0000000000000, 0x7FF8000000000000, 0x7F800001,
                         0xFFFFFFFF, r.getrandbits(32), r.getrandbits(64)])

    def integer(self):
        r = self.r
        roll = r.random()
        if roll < 0.4:
            at = r.choice([m for m, ty in MEMBERS.items() if ty])
            return f"(unsigned long){r.choice(self.unions)}{at}"
        if roll < 0.7:
            return r.choice(["x", "y", "x + y", "sum", "(x >> 12)", "(y << 20)"])
        return f"{self.constant()}ul"

    def number(self):
        """A float that is a number."""
        r = self.r
        small = f"(double)(int)(({self.integer()}) & {r.choice([1, 255, 65535])}ul)"
        return r.choice([small, f"{small} * 0.5", f"{small} - 3.0", f"-({small} + 1.0)", "0.0", "1.5", "-2.25"])

    def write(self):
        r = self.r
        to, member = r.choice(self.unions), r.choice(list(MEMBERS))
        if MEMBERS[member]:
            op = r.choice(["=", "=", "=", "^=", "|=", "+="])
            return f"{to}{member} {op} {self.integer()};"
        if r.random() < 0.4:
            # Bits moved as a float, which may be a NaN's.
            ty = FLOATS[member]
            same = [m for m, of in FLOATS.items() if of == ty]
            return f"{to}{member} = {r.choice(self.unions)}{r.choice(same)};"
        return f"{to}{member} = ({FLOATS[member]})({self.number()});"

    def step(self, depth=1):
        r = self.r
        roll = r.random()
        if roll < 0.5:
            return [self.write()]
        if roll < 0.6:
            a, b = r.sample(self.unions, 2)
            return [f"{a[:-1]} = {b[:-1]};"]
        if roll < 0.75 and depth:
            compare = f"{r.choice(self.unions)}d {r.choice(['<', '==', '>='])} {self.number()}"
            test = r.choice([compare, f"({self.integer()}) & 1ul"])
            inside = [x for _ in range(r.randrange(1, 4)) for x in self.step(depth - 1)]
            return [f"if ({test}) {{", *("    " + x for x in inside), "}"]
        if roll < 0.8:
            return ["touch();"]
        return [f"sum = sum * 31ul + ({self.integer()});"]

    def function(self, name):
        r = self.r
        self.unions = ["a.", "b.", "v[0].", "v[1].", "p[0].", "p[1]."]
        steps = [x for _ in range(r.randrange(4, 14)) for x in self.step()]
        if r.random() < 0.3:
            steps = [f"for (int n = 0; n < {r.randrange(1, 6)}; n++) {{", *("    " + x for x in steps), "}"]
        hashed = [f"sum = sum * 31ul + {u}l;" for u in self.unions[:4]]
        return [f"__attribute__((noinline)) unsigned long {name}(U* p, unsigned long x, unsigned long y) {{",
                "    unsigned long sum = 1ul;", "    U a; U b; U v[2];",
                f"    a.{r.choice(['l = x', 'd = p[0].d'])};", "    b.i[0] = (unsigned int)y; b.i[1] = (unsigned int)x;",
                "    v[0].f[0] = p[1].f[1]; v[0].i[1] = 5u; v[1] = a;",
                *("    " + x for x in steps), *("    " + x for x in hashed), "    return sum;", "}", ""]

    def program(self):
        r = self.r
        lines = ["// EXIT: 0", "", "extern int printf(char *fmt, ...);", "", *UNION.split("\n"), "", "U all[2];",
                 "int calls;", "", "__attribute__((noinline)) void touch(void) { calls = calls + 1; all[0].i[1] ^= 9u; }", ""]
        names = [f"f{i}" for i in range(3)]
        for name in names:
            lines += self.function(name)
        lines += ["int main(void) {"]
        for name in names * 2:
            x, y = r.getrandbits(64), r.choice([0, 1, r.getrandbits(32)])
            lines.append(f'    printf("%lx ", {name}(all, {x}ul, {y}ul));')
            lines.append('    printf("%lx %lx\\n", all[0].l, all[1].l);')
        lines += ["    return calls & 0;", "}"]
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(Gen)
