#!/usr/bin/env python3
"""Generate programs that read and write bit-fields.

A bit-field shares its bytes with others, so a write is a read, two masks and a store, of
one to eight bytes, and a read is shifts of what several stores left. The memory passes,
the known bits and the narrowing of operations all meet there. So these vary: the types,
widths and order of the fields, ordinary members and bit-fields without a name between
them, structs and unions around them; assignments, `op=`, `++` and copies of the whole
struct, through a pointer, in loops, on globals and on arrays; and initializers.

There is no predicted answer: cc gives it. Where each field lies is checked too, by printing
the bytes of a global that only its members were stored to.

Free of undefined behavior by construction. What is computed is unsigned, a value stored is
cut to the field by the conversion, which gcc and clang define for signed fields too, and
no result of an assignment is used where its type matters, since compilers differ on that.
They also differ on arithmetic with a bit-field of 32 to 63 bits of a `long`, which is
converted first, as is a signed value that could overflow.
"""
import swarm

from gen_main import main

TYPES = {"int": 32, "unsigned int": 32, "short": 16, "unsigned short": 16, "char": 8, "unsigned char": 8,
         "long": 64, "unsigned long": 64}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def members(self, depth):
        """The declarations of a struct's members, and the path of each that has a name. A
        name is in `self.plain` if its value can be computed with as it is."""
        r = self.r
        lines, paths = [], []
        few = r.sample(list(TYPES), r.randrange(1, 5))
        for _ in range(r.randrange(2, 9)):
            ty = r.choice(few)
            roll = r.random()
            name = f"m{self.count}"
            self.count += 1
            if roll < 0.7:
                bits = TYPES[ty]
                width = r.choice([1, 2, 3, 5, 7, 8, 9, 12, 16, 17, 24, 31, 32, 33, 40, 63, 64, bits])
                width = min(width, bits)
                lines.append(f"{ty} {name} : {width};")
                paths.append(name)
                if width < 31 or "unsigned" in ty and width == bits:
                    self.plain.add(name)
            elif roll < 0.8:
                lines.append(f"{ty} : {r.choice([0, 0, 1, 5, TYPES[ty]])};")
            elif roll < 0.92 or depth == 0:
                lines.append(f"{ty} {name};")
                paths.append(name)
                if TYPES[ty] < 32 or "unsigned" in ty:
                    self.plain.add(name)
            else:
                inner, of_inner = self.members(depth - 1)
                kind = r.choice(["struct", "struct", "union"])
                if r.random() < 0.4:
                    lines += [f"{kind} {{", *("    " + x for x in inner), "};"]
                    paths += of_inner
                else:
                    lines += [f"{kind} {{", *("    " + x for x in inner), f"}} {name};"]
                    paths += [f"{name}.{p}" for p in of_inner]
        if not paths:
            lines.append(f"int m{self.count} : 3;")
            paths.append(f"m{self.count}")
            self.plain.add(f"m{self.count}")
            self.count += 1
        return lines, paths

    def constant(self):
        r = self.r
        return r.choice([0, 1, 2, 3, 7, 100, 255, 256, 65535, 0x7FFFFFFF, r.getrandbits(32), r.getrandbits(62)])

    def value(self, of):
        """An unsigned long made of a field, a parameter or a constant."""
        r = self.r
        roll = r.random()
        if roll < 0.5:
            return f"(unsigned long){of}{r.choice(self.paths)}"
        if roll < 0.75:
            return r.choice(["x", "y", "x + y", "(x >> 7)"])
        return f"{self.constant()}ul"

    def step(self, of):
        r = self.r
        path = r.choice(self.paths)
        to, is_plain = of + path, path.split(".")[-1] in self.plain
        roll = r.random()
        if roll < 0.35:
            return [f"{to} = {self.value(of)};"]
        if roll < 0.5:
            return [f"{to} {r.choice(['+=', '-=', '^=', '|=', '&=', '*='])} {self.value(of)};"]
        if roll < 0.6 and is_plain:
            return [r.choice([f"{to}++;", f"--{to};", f"{to} ^= 1u;"])]
        if roll < 0.7 and is_plain:
            # What the result of these holds is not in doubt, only its type.
            return [f"sum = sum * 31ul + (unsigned long)(long)({to}{r.choice(['++', '--'])});"]
        if roll < 0.8:
            limit = r.choice(["-1", "0", "1", "5"] if is_plain else ["0", "1", "5"])
            return [f"if ({to} {r.choice(['<', '>', '==', '!='])} {limit}) {{",
                    *("    " + x for x in self.step(of)), "}"]
        if roll < 0.9:
            return [f"sum = sum * 31ul + (unsigned long)({to}{r.choice(['', ' + 1', ' + 1']) if is_plain else ''});"]
        return [f"sum = sum ^ (unsigned long){of}{r.choice(self.paths)} << {r.randrange(8)};"]

    def initializer(self):
        """Braces with a designator for each of some members, in any order."""
        r = self.r
        some = r.sample(self.paths, r.randrange(1, len(self.paths) + 1))
        return "{" + ", ".join(f".{p} = {r.choice(['', '-'])}{self.constant()}" for p in some) + "}"

    def program(self):
        r = self.r
        self.count, self.plain = 0, set()
        members, self.paths = self.members(2)
        steps = [x for _ in range(r.randrange(3, 12)) for x in self.step("p->")]
        looped = [x for _ in range(r.randrange(1, 5)) for x in self.step("p[i].")]
        inlined = [x for _ in range(r.randrange(1, 5)) for x in self.step("p->")]
        hash_of = [f"    sum = sum * 31ul + (unsigned long)p->{p};" for p in self.paths]
        head = "(struct S* p, unsigned long x, unsigned long y, unsigned long sum) {"

        def function(name, lines, inline=False):
            kind = "static inline " if inline else "__attribute__((noinline)) "
            return [f"{kind}unsigned long {name}{head}", *("    " + x for x in lines), "    return sum;", "}", ""]
        # A union's initializer in a list with others may set members that overlap, in an
        # order compilers do not agree on.
        has_union = any("union" in x for x in members)
        init = " = {0}" if has_union else f" = {self.initializer()}"
        lines = ["// EXIT: 0", "", "extern int printf(char *fmt, ...);", "", "struct S {",
                 *("    " + x for x in members), "};", "", "struct S zero;", f"struct S set{init};",
                 "struct S many[4];", "",
                 *function("all", [x.strip() for x in hash_of]),
                 *function("some", inlined, inline=True),
                 *function("change", steps),
                 *function("each", ["for (int i = 0; i < 4; i++) {", *("    " + x for x in looped), "}"])]
        lines += ["void bytes(struct S* p) {", "    unsigned char* at = (unsigned char*)p;",
                  "    for (int i = 0; i < (int)sizeof(struct S); i++) printf(\"%d \", (int)at[i]);",
                  '    printf("\\n");', "}", "", "int main(void) {",
                  f"    struct S local{init};", "    struct S copy = local;",
                  '    printf("%d\\n", (int)sizeof(struct S));', "    bytes(&set);",
                  '    printf("%lx %lx\\n", all(&set, 0ul, 0ul, 1ul), all(&copy, 0ul, 0ul, 1ul));']
        for _ in range(4):
            x, y = r.getrandbits(62), r.choice([0, 1, r.getrandbits(20)])
            args = f"{x}ul, {y}ul, 1ul"
            lines += [f'    printf("%lx ", change(&zero, {args}));', "    bytes(&zero);",
                      f'    printf("%lx ", change(&local, {args}));',
                      '    printf("%lx\\n", all(&local, 0ul, 0ul, 1ul));',
                      f'    printf("%lx ", each(many, {args}));',
                      f'    printf("%lx\\n", some(&copy, {args}));',
                      "    copy = zero;", "    many[1] = local;"]
        lines += ["    for (int i = 0; i < 4; i++) printf(\"%lx\\n\", all(&many[i], 0ul, 0ul, 1ul));",
                  '    printf("%lx\\n", all(&copy, 0ul, 0ul, 1ul));', "    return 0;", "}"]
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(Gen)
