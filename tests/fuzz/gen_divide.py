#!/usr/bin/env python3
"""Generate divisions and remainders by constants, with their answer.

`egraph::divide` turns them into multiplies and shifts, exact only for the multiplier, the
shift and the sign fix it picks per divisor, and `MulHi` takes fixed registers the way a
division does. A wrong one is off by one near a multiple of the divisor or at the ends of
the type, so that is where the dividends are. Some dividends are masked first, since a
smaller bound picks another form.

Free of undefined behavior by construction: no divisor is 0 or -1, and sums are unsigned.
"""
import swarm

from gen_main import main

WIDTHS = {"char": 8, "short": 16, "int": 32, "long": 64}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def divisor(self, w, signed):
        r = self.r
        top = w - 1 if signed else w
        d = r.choice([
            r.randrange(2, 130), r.randrange(2, 130), r.choice([3, 5, 7, 10, 11, 100, 1000, 641]),
            1 << r.randrange(1, top), (1 << r.randrange(2, top)) + r.choice([-1, 1]),
            r.getrandbits(top), (1 << top) - r.randrange(1, 4),
        ]) & ((1 << top) - 1)
        d = max(d, 2)
        if signed and r.random() < 0.3:
            return -(1 << top) if r.random() < 0.1 else -d
        return d

    def dividends(self, w, signed, d):
        r, out = self.r, []
        lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
        size = abs(d)
        most = max(1, hi // size)
        for _ in range(12):
            x = r.choice([r.randrange(-3, 4), lo + r.randrange(3), hi - r.randrange(3), r.randrange(lo, hi + 1),
                          (1 << r.randrange(w)) + r.randrange(-1, 2),
                          size * r.choice([1, most, r.randrange(most) + 1]) + r.randrange(-1, 2)])
            if signed and r.random() < 0.5:
                x = -x
            out.append(min(max(x, lo), hi))
        return out

    def program(self):
        r, functions, tables, calls, total = self.r, [], [], [], 0
        everything = (1 << 64) - 1
        for f in range(r.randrange(2, 6)):
            name = r.choice(["char", "short", "int", "int", "int", "long", "long"])
            signed, w = r.random() < 0.55, WIDTHS[name]
            T = ("signed char" if name == "char" else name) if signed else f"unsigned {name}"
            suffix = {(True, 64): "l", (False, 64): "ul", (False, 32): "u"}.get((signed, w), "")
            body, runs = [], []
            for k in range(r.randrange(1, 5)):
                d = self.divisor(w, signed)
                if w >= 32 and d == -(1 << (w - 1)):
                    text = f"({d + 1}{suffix} - 1)"
                else:
                    text = f"({d}{suffix})" if d < 0 else f"{d}{suffix}"
                mask = r.choice([None, None, None, (1 << r.randrange(1, w)) - 1])
                op, weight = r.choice(["/", "%", "both"]), r.randrange(1, 1000) | 1
                x = f"(x & {mask}{suffix})" if mask is not None else "x"
                parts = {"/": [f"{x} / {text}"], "%": [f"{x} % {text}"], "both": [f"{x} / {text}", f"{x} % {text}"]}[op]
                for i, part in enumerate(parts):
                    body.append(f"s = s + (unsigned long)(long)({part}) * {weight + 2 * i}ul;")
                runs.append((d, mask, op, weight))
            xs = self.dividends(w, signed, runs[0][0])
            for x0 in xs:
                for d, mask, op, weight in runs:
                    x = x0 & mask if mask is not None else x0
                    q = abs(x) // abs(d) * (1 if (x < 0) == (d < 0) else -1)
                    wanted = {"/": [q], "%": [x - q * d], "both": [q, x - q * d]}[op]
                    for i, v in enumerate(wanted):
                        total = (total + v * (weight + 2 * i)) & everything
            functions += [f"__attribute__((noinline)) unsigned long f{f}({T}* at, int n) {{", "    unsigned long s = 0;",
                          "    for (int i = 0; i < n; i = i + 1) {", f"        {T} x = at[i];",
                          *["        " + b for b in body], "    }", "    return s;", "}", ""]
            tables.append(f"    {T} v{f}[{len(xs)}];")
            for i, x in enumerate(xs):
                as_text = f"({x + 1}{suffix} - 1)" if signed and w >= 32 and x == -(1 << (w - 1)) else f"({x}{suffix})"
                tables.append(f"    v{f}[{i}] = {as_text};")
            calls.append(f"    s = s + f{f}(v{f}, {len(xs)});")
        return "\n".join([f"// OUTPUT: {total}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "",
                          *functions, "int main(void) {", "    unsigned long s = 0;", *tables, *calls,
                          '    printf("%lu\\n", s);', "    return 0;", "}"]) + "\n"


if __name__ == "__main__":
    main(Gen)
