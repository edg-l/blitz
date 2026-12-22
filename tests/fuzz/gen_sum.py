#!/usr/bin/env python3
"""Generate loops that only count and sum, with their answer.

Such a loop has a formula, and the formula is wrong at the edges first: a loop that
does not run, one that runs once, a counter that ends at the last value of its type or
passes zero as an unsigned number, a trip count whose square does not fit, a total
narrower or wider than the counter. So these vary: the counter's type, direction, test, and how
near its ends are to the type's; which side of the comparison it is on; one to four
totals of each type, stepping by the counter, by values the loop leaves alone, by a
second counter, by constants and mixtures; totals read after the loop beside the
counter; and near misses, which are a store, a second way out, a step that is not
linear, and a counter that steps by two.

Free of undefined behavior by construction. A signed counter never steps past its
type. Loops run at most 100 times, or 70000 where every
total is unsigned. An `int` step is a sum of at most three terms under
2^20 and an `int` total holds 100 of them; a counter near the ends of its type is only
added to unsigned totals. The program is run here to get its answer.
"""
import swarm

from gen_main import main

BITS = {"int": 32, "unsigned int": 32, "long": 64, "unsigned long": 64}
FORMAT = {"int": "%d", "unsigned int": "%u", "long": "%ld", "unsigned long": "%lu"}


def signed(ty):
    return not ty.startswith("unsigned")


def fit(ty, v):
    v &= (1 << BITS[ty]) - 1
    return v - (1 << BITS[ty]) if signed(ty) and v >> (BITS[ty] - 1) else v


def literal(ty, v):
    """`v` in type `ty`, written without a literal that does not fit an `int`."""
    if -(1 << 31) < v < (1 << 31):
        return f"({ty})({v})"
    if v < 0:
        # The lowest value has no positive counterpart.
        return f"(-{literal(ty, -(v + 1))} - 1)"
    return f"(({ty}){v >> 32} * 65536 * 65536 + ({ty}){(v >> 16) & 65535} * 65536 + ({ty}){v & 65535})"


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def range(self, ty, long):
        """(first, limit, test, step, far)."""
        r = self.r
        low = -(1 << (BITS[ty] - 1)) if signed(ty) else 0
        high = low + (1 << BITS[ty]) - 1
        trips = r.choice([66000, 70000]) if long else r.choice([0, 1, 2, 3, 7, 40, 99])
        up = r.random() < 0.6
        test = r.choice(["<", "<", "<=", "!="])
        far = r.random() < 0.3
        if far and not signed(ty) and r.random() < 0.6:
            test = "!="
        # Values the counter takes: first .. last, and `end` is one past them.
        if far:
            first = r.choice([high - trips - 1, high - trips, low + 1, low]) if up else \
                r.choice([low + trips + 1, low + trips, high - 1, high])
        else:
            first = r.randrange(0, 50) if up or not signed(ty) else r.randrange(-60, 60)
            if not up and not signed(ty):
                first += 120 + trips
        step = 1 if up else -1
        end = first + step * trips
        if test == "!=" and not signed(ty) and far:
            # An unsigned counter may pass the end of its type on the way.
            first = r.choice([high - 3, 2])
            end = fit(ty, first + step * trips)
        if not low <= end <= high:
            trips, end = 0, first
        if test == "<=":
            limit = end - step
            if not low <= limit <= high:
                test, limit = "<", end
        else:
            limit = end
            # A loop that never runs may start well past its limit.
            if trips == 0 and test == "<" and not far and signed(ty):
                limit -= step * r.choice([0, 5])
        if not up:
            test = {"<": ">", "<=": ">=", "!=": "!="}[test]
        return first, limit, test, step, far

    def step(self, ty, counter, small):
        """(C text in type `ty`, function of env): one total's step."""
        r = self.r
        terms, fs = [], []
        for _ in range(r.randrange(1, 4)):
            k = r.choice([1, 1, 2, 3, 7, 8, 100])
            options = [
                (f"({ty})({k})", lambda e, k=k: k),
                (f"({ty})x * {k}", lambda e, k=k: e["x"] * k),
                (f"({ty})(x * x)", lambda e: e["x"] * e["x"]),
                (f"({ty})j * {k}", lambda e, k=k: e["j"] * k),
            ]
            if small or not signed(ty):
                options += [
                    (f"({ty})i * {k}", lambda e, k=k: e["i"] * k),
                    (f"({ty})i", lambda e: e["i"]),
                ] * 2
            if not signed(ty):
                options.append((f"(({ty})i << 3)", lambda e: e["i"] << 3))
            text, f = r.choice(options)
            sign = r.choice(["+", "+", "-"])
            terms.append((sign, text))
            fs.append((1 if sign == "+" else -1, f))
        text = "".join(f" {s} {t}" for s, t in terms)
        return text, lambda e: sum(s * f(e) for s, f in fs)

    def program(self):
        r = self.r
        ty = r.choice(["int", "int", "unsigned int", "unsigned int", "long", "unsigned long"])
        long = r.random() < 0.06
        first, limit, test, by, far = self.range(ty, long)
        kinds = ["unsigned int", "unsigned long"] * (1 if long else 2)
        kinds += [] if long else ["int", "int", "int", "long"]
        totals = [r.choice(kinds) for _ in range(r.randrange(1, 5))]
        jstep = r.choice([1, -1, 3, 5])
        starts = [r.choice([0, 0, 5, 1000]) for _ in totals]
        steps = [self.step(t, ty, not far) for t in totals]
        miss = r.choice(["store", "leave", "square", "two"]) if r.random() < 0.15 and not long else None
        x = r.randrange(0, 100)

        # The limit and the start arrive as arguments, or stand in the loop.
        first_text = literal(ty, first) if r.random() < 0.4 else "from"
        limit_text = literal(ty, limit) if r.random() < 0.4 else "to"
        if r.random() < 0.8:
            condition = f"i {test} {limit_text}"
        else:
            swapped = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "!=": "!="}[test]
            condition = f"{limit_text} {swapped} i"
        if miss == "two" and (far or test == "!="):
            miss = "store"
        if miss == "two":
            by *= 2

        body = [f"t{t} = t{t}{text};" for t, (text, _) in enumerate(steps)]
        body.append(f"j = j + {jstep};")
        if miss == "store":
            body.append("m[0] = m[0] + 1;")
        elif miss == "leave":
            body.append("if (j == 11) {")
            body.append("    break;")
            body.append("}")
        elif miss == "square":
            body.append("q = q + (unsigned int)(j * j);")
        order = list(range(len(body) - {"leave": 3, "store": 1, "square": 1}.get(miss, 0)))
        r.shuffle(order)
        tail = body[len(order):]
        body = [body[k] for k in order] + tail
        advance = f"i = i {'+' if by > 0 else '-'} {abs(by)}"

        e = {"i": first, "j": 0, "x": x}
        t = list(starts)
        q = stores = 0
        holds = {"<": lambda a: a < limit, "<=": lambda a: a <= limit, ">": lambda a: a > limit,
                 ">=": lambda a: a >= limit, "!=": lambda a: a != limit}[test]
        while holds(e["i"]):
            for k in order:
                if k < len(totals):
                    t[k] = fit(totals[k], t[k] + steps[k][1](e))
                else:
                    e["j"] += jstep
            if miss == "store":
                stores += 1
            elif miss == "square":
                q = fit("unsigned int", q + e["j"] * e["j"])
            elif miss == "leave" and e["j"] == 11:
                break
            e["i"] = fit(ty, e["i"] + by)

        reads = [(FORMAT[ty], "i", e["i"]), ("%d", "j", e["j"]), ("%u", "q", q),
                 ("%d", "m[0]", stores)]
        reads += [(FORMAT[totals[k]], f"t{k}", t[k]) for k in range(len(totals))]
        lines = [f'printf("{f}\\n", {name});' for f, name, _ in reads]
        expect = "".join(f"// OUTPUT: {v}\n" for _, _, v in reads)
        attr = "__attribute__((noinline)) " if r.random() < 0.7 else ""
        head = ["int m[1];", "m[0] = 0;", "int j = 0;", "unsigned int q = 0;",
                f"{ty} i = {first_text};"]
        head += [f"{totals[k]} t{k} = {starts[k]};" for k in range(len(totals))]
        loop = [f"while ({condition}) {{"] + [f"    {b}" for b in body] + [f"    {advance};", "}"]
        return (f"{expect}// EXIT: 0\n\nextern int printf(char* fmt, ...);\n\n"
                f"{attr}void f({ty} from, {ty} to, int x) {{\n"
                + "".join(f"    {a}\n" for a in head + loop + lines)
                + "}\n\nint main(int argc, char** argv) {\n"
                f"    f({literal(ty, first)}, {literal(ty, limit)}, {x});\n    return 0;\n}}\n")


if __name__ == "__main__":
    main(Gen)
