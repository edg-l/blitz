#!/usr/bin/env python3
"""Generate array loops whose subscripts run every way, with their answer.

What `gen_c.py` seldom builds and the vectorizer has to get right: arrays read
and written against the loop's counter as well as with it, at strides, from
counters of three widths, signed and not, that go up or down until a comparison
fails or they meet their limit, between ends that are constants or known only when
the program runs, in place and between arrays, as copies and as
reductions. Beside those, the loops other passes look for: one that reads what the
previous iteration stored (`compile::carry`), one that keeps a total behind a pointer, which may
be an element of the array it reads, one whose first or last round goes to the other end of the array
(`compile::split_rounds`), one whose stores reach into what the next load reads, and a loop around a loop with a total
of its own (`compile::vectorize::outer`), both lengths constants or known only when the
program runs, over arrays or over pointers into one array a few elements apart
(`compile::vectorize::ranges`), and a few rounds of a loop whose stride is
the round's number (`compile::unroll`), and a walk down a column whose width is read
from memory (`compile::lsr`). A whole loop may sit under a condition
that was stored in a variable first (`compile::branch_cond`). Some loops are in a
function of their own that is handed two or three pointers, often into one array a few
elements apart, where running a vector at a time is right for some distances and wrong
for others (`compile::dependence::OverlapCheck`). The arrays are locals, and functions hand them on in tail position,
where the callee must not outlive the frame it was given a pointer into.

Free of undefined behavior by construction: a subscript is chosen from forms
whose range over the loop is computed here and rejected unless it lies inside the
array, every element is written before it is read, and stored values are masked
to 12 bits, so no sum or product of them overflows. No value is negative except
through `-`, which is only ever masked: `&` on a negative means the same in C's
two's complement and in Python. The program is run here to get its answer.
"""
import swarm

from gen_main import main

N = 32
TYPES = ["int", "int", "int", "long", "short", "unsigned char"]
WIDTH_MASK = {"int": 4095, "long": 4095, "short": 4095, "unsigned char": 255}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)
        self.helpers = []

    def loop(self):
        """(C header, the counter's values)."""
        r = self.r
        step = r.choice([1, 1, 1, 1, 2, 3, 4, 5, 8])
        lo = r.choice([0, 0, 1, 3])
        hi = lo + step * r.choice([3, 4, 7, 8, 9, 12, 15, 16, 24])
        hi = min(hi, N)
        ty = r.choice(["int", "int", "int", "long", "long", "short"])
        # `zero` is a global loaded at the top of the function, so an end that
        # adds it is a value the compiler cannot know.
        end = lambda k: f"{k} + zero0" if r.random() < 0.5 else f"{k}"
        if r.random() < 0.35:
            # Unsigned, or stopping only on the limit itself. No limit below zero:
            # as an unsigned value it is one the loop would run on to.
            ty = r.choice(["unsigned int", "unsigned int", "unsigned long", "int", "long"])
            count = len(range(lo, hi, step)) if r.random() < 0.85 else 0
            unsigned = ty.startswith("unsigned")
            if r.random() < 0.6:
                stop = lo + step * count
                tests = [("!=", stop)]
                if unsigned:
                    tests.append(("<", stop - r.randrange(step) if count else lo))
                    if count:
                        tests.append(("<=", stop - step))
                op, limit = r.choice(tests)
                return (f"for ({ty} i = {end(lo)}; i {op} {end(limit)}; i = i + {step})",
                        range(lo, stop, step))
            lo = max(lo, 1)
            count = min(count, N - lo)
            tests = [("!=", lo - 1)] + ([(">", lo - 1), (">=", lo)] if unsigned else [])
            op, limit = r.choice(tests)
            return (f"for ({ty} i = {end(lo + count - 1)}; i {op} {end(limit)}; i = i - 1)",
                    range(lo + count - 1, lo - 1, -1))
        if r.random() < 0.65:
            if r.random() < 0.2:
                # No iterations, down to a limit where subtracting from it wraps.
                lowest = {"long": "(0 - 9223372036854775807) - 1"}.get(
                    ty, "(0 - 2147483647) - 1")
                hi, limit = lo, r.choice([f"{lo}", "0 - 5", lowest, f"{lowest} + 2"]) + " + zero0"
            elif r.random() < 0.4:
                # Often the last value itself, which a test one short would miss.
                values = range(lo, hi, step)
                last = r.choice([hi - 1, values[-1]])
                return (f"for ({ty} i = {end(lo)}; i <= {end(last)}; i = i + {step})", values)
            else:
                limit = end(hi)
            test = f"i < {limit}" if r.random() < 0.7 else f"{limit} > i"
            return (f"for ({ty} i = {end(lo)}; {test}; i = i + {step})",
                    range(lo, hi, step))
        return (f"for ({ty} i = {end(hi - 1)}; i >= {end(lo)}; i = i - {step})",
                range(hi - 1, lo - 1, -step))

    def subscript(self, values):
        """(C text, function) for an index in bounds over all of `values`."""
        r = self.r
        while True:
            k, m = r.choice([1, 1, 1, 2, 4]), r.randrange(0, N)
            text, f = r.choice([
                ("i", lambda i: i),
                (f"i + {m}", lambda i, m=m: i + m),
                (f"{m} - i", lambda i, m=m: m - i),
                (f"{m} - i", lambda i, m=m: m - i),
                (f"i * {k}", lambda i, k=k: i * k),
                (f"{m} - i * {k}", lambda i, k=k, m=m: m - i * k),
                (f"{k} * ({m} - i)", lambda i, k=k, m=m: k * (m - i)),
                (f"i * {k} + {m & 3}", lambda i, k=k, m=m: i * k + (m & 3)),
            ])
            if all(0 <= f(i) < N for i in values):
                return text, f

    def value(self, values, arrays):
        """(C text, function of (i, env)) reading up to three elements."""
        r = self.r

        def leaf():
            if r.random() < 0.75:
                a = r.choice(arrays)
                text, f = self.subscript(values)
                if r.random() < 0.15:
                    # One element for every iteration, which a store may change.
                    k = r.randrange(N)
                    text, f = f"{k}", lambda i, k=k: k
                return f"{a}[{text}]", lambda i, e, a=a, f=f: e[a][f(i)]
            k = r.choice([3, 6, 7, 11, 23])
            return r.choice([
                ("i", lambda i, e: i),
                (f"i * {k}", lambda i, e: i * k),
                ("x", lambda i, e: e["x"]),
                ("7", lambda i, e: 7),
            ])

        text, f = leaf()
        for _ in range(r.randrange(3)):
            t2, g = leaf()
            op = r.choice(["+", "+", "-", "*", "^", "&", "|"])
            ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
                   "*": lambda a, b: (a & 63) * (b & 63), "^": lambda a, b: a ^ b,
                   "&": lambda a, b: a & b, "|": lambda a, b: a | b}
            text = (f"(({text}) & 63) * (({t2}) & 63)" if op == "*"
                    else f"({text}) {op} ({t2})")
            f = lambda i, e, f=f, g=g, h=ops[op]: h(f(i, e), g(i, e))
        return text, f

    def recurrence(self, ty, arrays, env, out):
        """`a[i] = (a[i - 1] op value) & mask`, counting either way.

        Now and then the store is conditional or a second store follows, and the
        location may then hold something other than what the last iteration wrote.
        """
        r = self.r
        a, mask = r.choice(arrays), WIDTH_MASK[ty]
        step = r.choice([1, 1, 1, 2])
        lo, hi = r.randrange(step, 9), r.randrange(9, N + 1)
        lo_text, hi_text = (f"{k} + zero0" if r.random() < 0.3 else f"{k}" for k in (lo, hi))
        if r.random() < 0.6:
            values, prev, back = range(lo, hi, step), f"i - {step}", -step
            header = f"for (int i = {lo_text}; i < {hi_text}; i = i + {step})"
        else:
            # Mirrored, so that the element read is above the one written.
            values, prev, back = range(N - 1 - lo, N - 1 - hi, -step), f"i + {step}", step
            header = (f"for (int i = {N - 1 - lo} + zero0; i >= {N - hi}; i = i - {step})")
        text, f = self.value(values, arrays)
        op = r.choice(["+", "+", "^"])
        when = r.choice([None, None, None, 1, 3])
        # Half of these overwrite the element the next iteration reads, on some
        # iterations only: on every one, the first store would just be dead.
        second = r.choice([None, None, None, self.subscript(values), ("i", lambda i: i)])
        bit = r.choice([1, 2, 4])
        store = f"{a}[i] = ({a}[{prev}] {op} ({text})) & {mask};"
        out.append(f"    {header} {{")
        if when is None:
            out.append(f"        {store}")
        else:
            out.append(f"        if ((i & {when}) == 0) {{")
            out.append(f"            {store}")
            out.append("        }")
        if second is not None:
            out.append(f"        if ((i & {bit}) == 0) {{")
            out.append(f"            {a}[{second[0]}] = i;")
            out.append("        }")
        out.append("    }")
        for i in values:
            if when is None or i & when == 0:
                old, new = env[a][i + back], f(i, env)
                env[a][i] = (old + new if op == "+" else old ^ new) & mask
            if second is not None and i & bit == 0:
                env[a][second[1](i)] = i

    def kept(self, ty, arrays, env, out):
        """`*at = (*at op x[i]) & mask` in a function that knows only the pointers.

        `at` is often an element of `x`, so what is stored has to be there when the loop reads it.
        Where the loop does not run `at` may be null. Now and then only some rounds store, another
        store can hit the same place, or the total is read again after the store.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        x, home, there = r.choice(arrays), r.choice(arrays), r.randrange(N)
        n = r.choice([0, 1, 2, 5, 9, N - 1, N])
        once = r.random() < 0.25  # `do`, whose first round runs whatever `n` is
        op, times = r.choice(["+", "+", "^"]), r.choice([1, 1, 3])
        when = r.choice([None, None, None, None, 1, 3])
        second = r.choice([None, None, None, None, "x[i]", "x[n - 1 - i]"]) if n and not once else None
        again = r.random() < 0.25
        total = "*at" if times == 1 else f"*at * {times}"
        lines = [f"*at = ({total} {op} x[i]) & {mask};"]
        if when is not None:
            lines = [f"if ((x[i] & {when}) == 0) {{", "    " + lines[0], "}"]
        if second:
            lines.append(f"{second} = i;")
        if again:
            lines.append("s = (s * 3 + *at) & 65535;")
        body = "".join(f"        {line}\n" for line in lines)
        loop = (f"    int i = 0;\n    do {{\n{body}        i = i + 1;\n    }} while (i < n);\n" if once
                else f"    for (int i = 0; i < n; i = i + 1) {{\n{body}    }}\n")
        fn = f"h{len(self.helpers)}"
        self.helpers.append(f"__attribute__((noinline)) int {fn}({ty}* at, {ty}* x, int n) {{\n    int s = 0;\n{loop}    return s;\n}}\n")
        at = f"({ty}*)0" if n == 0 and not once else f"{home} + {there}"
        out.append(f"    s = (s + {fn}({at}, {x}, {n})) & 65535;")
        cells, s = env[home], 0
        for i in range(max(n, 1) if once else n):
            if when is None or env[x][i] & when == 0:
                a, b = cells[there] * times, env[x][i]
                cells[there] = (a + b if op == "+" else a ^ b) & mask
            if second:
                env[x][i if second == "x[i]" else n - 1 - i] = i
            if again:
                s = (s * 3 + cells[there]) & 65535
        env["s"] = (env["s"] + s) & 65535

    def ring(self, ty, arrays, env, out):
        """`a[(i + 1) * (i < n - 1)] += a[i] ...`: each round adds to its neighbour, one round to the far end.

        What the neighbour gets is what the next round reads, unless one of the other stores
        of either round lands there too.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        a, b = r.choice(arrays), r.choice(arrays)
        n = r.choice([3, 9, 17, 18, 24, N])
        text, at = r.choice([
            (f"(i + 1) * (i < {n - 1})", lambda i: (i + 1) * (i < n - 1)),
            (f"(i + 1) * (i < {n - 1})", lambda i: (i + 1) * (i < n - 1)),
            (f"i == {n - 1} ? 0 : i + 1", lambda i: 0 if i == n - 1 else i + 1),
            (f"i == 0 ? {n - 1} : i - 1", lambda i: n - 1 if i == 0 else i - 1),
            (f"i > 0 ? i - 1 : {n - 1}", lambda i: n - 1 if i == 0 else i - 1),
        ])
        k = r.choice([1, 5, 37])
        last = r.choice([0, n - 1])
        extra = r.random() < 0.3
        lines = [
            f"{a}[i] = ({a}[i] + {k}) & {mask};",
            f"{a}[{text}] = ({a}[{text}] + ({a}[i] >> 2) + {k} * (i == {last})) & {mask};",
            f"{a}[i] = {a}[i] ^ ({a}[i] >> 3);",
        ]
        if extra:
            lines.insert(r.randrange(4), f"{b}[i] = i;")
        if r.random() < 0.3:
            lines.append(f"if ((i & 3) == 1) {{ {a}[{text}] = i; }}")
        out.append(f"    for (int i = 0; i < {n}; i = i + 1) {{")
        out.extend(f"        {line}" for line in lines)
        out.append("    }")
        e = env[a]
        for i in range(n):
            for line in lines:
                if line == f"{b}[i] = i;":
                    env[b][i] = i
                elif line is lines[-1] and line.startswith("if"):
                    if i & 3 == 1:
                        e[at(i)] = i
                elif line.startswith(f"{a}[i] = ({a}[i] +"):
                    e[i] = (e[i] + k) & mask
                elif line.startswith(f"{a}[i] = {a}[i] ^"):
                    e[i] ^= e[i] >> 3
                else:
                    e[at(i)] = (e[at(i)] + (e[i] >> 2) + k * (i == last)) & mask

    def overlapping(self, _ty, _arrays, env, out):
        """Stores and loads that reach into their neighbours: a step shorter than the access."""
        r = self.r
        wide, width = r.choice([("int", 4), ("long", 8), ("short", 2)])
        step = r.randrange(1, width + 1)
        n = r.choice([1, 5, 12, 20])
        off = r.choice([step, step, step, 0, 2 * step])
        size = step * n + off + width
        k, fn = r.choice([3, 7, 1021]), f"h{len(self.helpers)}"
        cell = f"struct packed_{wide}"
        if not any(cell + " {" in h for h in self.helpers):
            self.helpers.append(f"{cell} {{ {wide} v; }} __attribute__((packed));\n")
        fn = f"h{len(self.helpers)}"
        store = f"(({cell}*)(p + {step} * i + {off}))->v = (i * {k} + s) & 32767;"
        load = f"s = (s * 3 + (int)((({cell}*)(p + {step} * i))->v & 4095)) & 32767;"
        body = [store, load] if r.random() < 0.6 else [load, store]
        text = "".join(f"        {line}\n" for line in body)
        self.helpers.append(
            f"__attribute__((noinline)) int {fn}(unsigned char* p, int n) {{\n    int s = 0;\n"
            f"    for (int i = 0; i < n; i = i + 1) {{\n{text}    }}\n    return s;\n}}\n")
        name = f"raw{len(self.helpers)}"
        out.append(f"    unsigned char {name}[{size}];")
        out.append(f"    for (int i = 0; i < {size}; i = i + 1) {{ {name}[i] = i * 7; }}")
        out.append(f"    s = (s + {fn}({name}, {n})) & 65535;")
        raw, s = bytearray(i * 7 & 255 for i in range(size)), 0
        for i in range(n):
            for line in body:
                if line is store:
                    at = step * i + off
                    raw[at:at + width] = ((i * k + s) & 32767).to_bytes(width, "little")
                else:
                    at = step * i
                    s = (s * 3 + (int.from_bytes(raw[at:at + width], "little") & 4095)) & 32767
        env["s"] = (env["s"] + s) & 65535

    def nest(self, ty, arrays, env, out):
        """`for j { t = ...; for k { t += x[..k..] * y[k * w + j]; } d[j] = t; }`."""
        r = self.r
        mask = WIDTH_MASK[ty]
        d = r.choice(arrays)
        # Usually other arrays than the one written: a load that may read a store
        # keeps the nest scalar.
        sources = [a for a in arrays if a != d]
        if r.random() < 0.15:
            sources = arrays
        x, y = r.choice(sources), r.choice(sources)
        width, inner = r.choice([(4, 8), (8, 4), (12, 2), (9, 3), (16, 2), (5, 6)])
        outer = r.choice([width, width, width - 1])
        triangle = r.random() < 0.15
        if triangle:
            inner = min(inner, outer)
        at = r.choice(["k", "k * 2 + 1", f"{N - 1} - k"])
        x_at = {"k": lambda k: k, "k * 2 + 1": lambda k: k * 2 + 1}.get(at, lambda k: N - 1 - k)
        start, start_f = r.choice([("0", lambda j: 0), ("j", lambda j: j), ("x", lambda j: env["x"])])
        op = r.choice(["+", "+", "+", "^"])
        inner_end = f"{inner} + zero0" if r.random() < 0.3 else f"{inner}"
        test = f"k < {inner_end}" + (" && k < j" if triangle else "")
        product = r.random() < 0.7
        term = (f"({x}[{at}] & 63) * ({y}[k * {width} + j] & 63)" if product
                else f"{x}[{at}] + {y}[k * {width} + j]")
        end = f"{outer} + zero0" if r.random() < 0.5 else f"{outer}"
        out.append(f"    for (int j = 0; j < {end}; j = j + 1) {{")
        out.append(f"        int t = {start};")
        out.append(f"        for (int k = 0; {test}; k = k + 1) {{")
        out.append(f"            t = t {op} ({term});")
        out.append("        }")
        out.append(f"        {d}[j] = t & {mask};")
        out.append("    }")
        for j in range(outer):
            t = start_f(j)
            for k in range(min(inner, j) if triangle else inner):
                left, right = env[x][x_at(k)], env[y][k * width + j]
                v = (left & 63) * (right & 63) if product else left + right
                t = t + v if op == "+" else t ^ v
            env[d][j] = t & mask

    def pointer_nest(self, ty, arrays, env, out):
        """`h(a + 3, a, a + 9, 5, 2, 8)`: a nest over pointers whose ranges may meet.

        Mostly all into one array, where the nest may run a vector at a time only if what
        it reads lies wholly before or behind what it writes, down to the byte. Vectors
        run in order, so a wrong answer needs one round to read what an earlier one in the
        same vector stored: a nest about a vector long, the last element it reads the
        first it writes.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        lanes = {"int": 4, "long": 2, "short": 8, "unsigned char": 16}[ty]
        first = r.choice([0, 0, 0, 1, 2])
        outer = first + r.choice([lanes] * 4 + [lanes + 1, min(2 * lanes, 16), lanes - 1, 0])
        inner = r.choice([0, 1, 1, 2, 2, 3])
        width = r.choice([1, 2, outer, outer + 1, 4])
        while (max(inner, 1) - 1) * width + outer > N - 4:
            width -= 1
        rows = max(inner, 1)
        # Which element of `y` a round reads: rows forward, rows backward, or the same.
        y_text, y_at = r.choice([
            ("k * w + j", lambda j, k: k * width + j),
            ("k * w + j", lambda j, k: k * width + j),
            ("(m - 1 - k) * w + j", lambda j, k: (inner - 1 - k) * width + j),
            ("j", lambda j, k: j),
            ("j + k", lambda j, k: j + k)])
        x_text, x_at = r.choice([("k", lambda j, k: k), ("j", lambda j, k: j),
                                 ("m - 1 - k", lambda j, k: inner - 1 - k)])
        spans = {"d": outer, "x": max(rows, outer), "y": max((rows - 1) * width, rows) + outer}
        base = r.choice(arrays)
        at = {}
        for name in spans:
            a = base if r.random() < 0.7 else r.choice(arrays)
            at[name] = [a, r.randrange(0, N - spans[name] + 1)]
        name = r.choice(["x", "y"])
        reads = x_at if name == "x" else y_at
        cells = [reads(j, k) for j in range(first, outer) for k in range(inner)] or [0]
        if r.random() < 0.7:
            # The last element read is the first written, or a neighbour of it.
            at[name][1] = r.randrange(0, min(4, N - spans[name]) + 1)
            d = at[name][1] + max(cells) - first + r.choice([0, 0, 0, 0, 1, 1, -1, -2])
        else:
            # The first element read is just behind the last written.
            d = at[name][1] + min(cells) - outer + r.choice([0, 0, 1, 2])
        if r.random() < 0.8 and 0 <= d <= N - outer:
            at["d"] = [at[name][0], d]
            others = [a for a in arrays if a != at["d"][0]]
            if r.random() < 0.8:
                # Out of the way, or its own overlap keeps the nest scalar whatever the
                # first one's answer is.
                at["y" if name == "x" else "x"][0] = r.choice(others)
        fixed_outer, fixed_inner = r.random() < 0.3, r.random() < 0.3
        n_text, m_text = f"{outer}" if fixed_outer else "n", f"{inner}" if fixed_inner else "m"
        y_text, x_text = (t.replace("m", m_text) for t in (y_text, x_text))
        down = r.random() < 0.25
        head = (f"int k = {m_text} - 1; k >= 0; k = k - 1" if down
                else f"int k = 0; k < {m_text}; k = k + 1")
        op = r.choice(["+", "+", "^"])
        late = r.random() < 0.3
        name = f"h{len(self.helpers)}"
        ty_j = r.choice(["int", "int", "long"])
        after = " + d[j]" if late else ""
        self.helpers.append(f"""__attribute__((noinline)) void {name}({ty}* d, {ty}* x, {ty}* y, int n, int m, int w) {{
    for ({ty_j} j = {first}; j < {n_text}; j = j + 1) {{
        int t = 0;
        for ({head}) {{
            t = t {op} (x[{x_text}] & 63) * (y[{y_text}] & 63);
        }}
        d[j] = (t{after}) & {mask};
    }}
}}
""")
        given = ", ".join(f"{a} + {off}" for a, off in at.values())
        out.append(f"    {name}({given}, {outer}, {inner}, {width});")

        def cell(name, i):
            a, off = at[name]
            return a, off + i
        for j in range(first, outer):
            t = 0
            for k in range(inner):
                (xa, xi), (ya, yi) = cell("x", x_at(j, k)), cell("y", y_at(j, k))
                v = (env[xa][xi] & 63) * (env[ya][yi] & 63)
                t = t + v if op == "+" else t ^ v
            a, i = cell("d", j)
            env[a][i] = (t + (env[a][i] if late else 0)) & mask

    def strides(self, ty, arrays, env, out):
        """`for g in 1..5 { for i by g, or over i * g { ... } }`: a stride per round.

        The rounds count up or down by one or two, or double, which is no counter; the
        number of rounds goes past what is unrolled and to none; the round's number is
        read after the loop; a value one round leaves is read by the next.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        a, d = r.choice(arrays), r.choice(arrays)
        rounds = r.choice([0, 1, 2, 3, 4, 4, 4, 5, 8, 9])
        first, by = r.choice([1, 1, 1, 2]), r.choice([1, 1, 1, 2, -1, None])
        ty_g = r.choice(["int", "int", "long", "unsigned int"])
        if by is None:
            rounds = min(rounds, 4)
            numbers = [first << k for k in range(rounds + 1)]
        else:
            if by < 0:
                first = max(rounds, 1)
            numbers = [first + by * k for k in range(rounds + 1)]
        # After the last round a count down stands at zero.
        numbers, past = numbers[:-1], numbers[-1]
        test = r.choice(["!=", "<" if by is None or by > 0 else ">"])
        end = f"{past} + zero0" if r.random() < 0.15 else f"{past}"
        step = "g = g * 2" if by is None else f"g = g + {by}" if by > 0 else "g = g - 1"
        condition = f"g {test} {end}" if r.random() < 0.8 else f"{end} { {'<': '>', '>': '<'}.get(test, test)} g"
        limit = r.choice([N, N - 1, 7])
        form = r.choice(["step", "step", "scale", "shift", "down"])
        kind = r.choice(["sum", "sum", "store", "both"])
        ahead = r.random() < 0.3
        leave = r.random() < 0.1
        skip = r.random() < 0.15
        shape = {
            "step": ("i = 0; i < {l}; i = i + g", "i"),
            "scale": ("i = 0; i * g < {l}; i = i + 1", "i * g"),
            "shift": ("i = 0; i + (g << 1) < {l}; i = i + 1", "i + (g << 1)"),
            "down": ("i = {l} - 1; i >= 0; i = i - g", "i"),
        }[form]
        # A `long` or unsigned number would make the counter's own arithmetic mixed.
        g = "g" if ty_g == "int" else "h"
        head = shape[0].format(l=limit).replace("g", g)
        at = shape[1].replace("g", g)
        body = []
        if kind != "store":
            body.append(f"s = (s + {a}[{at}] * 3) & 65535;")
        if kind != "sum":
            body.append(f"{d}[{at}] = ({a}[{at}] + {g} + last) & {mask};")
        if ahead:
            body.append("last = (last + i) & 31;")
        lines = ["int last = 1;", f"{ty_g} g = {first};",
                 f"while ({condition}) {{"]
        if g == "h":
            lines.append("    int h = g;")
        if skip:
            lines += [f"    if ({g} != 2) {{"]
        pad = "        " if skip else "    "
        lines += [f"{pad}for (int {head}) {{"] + [f"{pad}    {x}" for x in body] + [f"{pad}}}"]
        if skip:
            lines.append("    }")
        if leave:
            lines += ["    if (s > 40000) {", "        break;", "    }"]
        lines += [f"    {step};", "}", "s = (s + (g & 63) * 5 + last) & 65535;"]
        # Names of its own, under a condition or not.
        out.append("    if (zero0 == 0) {")
        out.extend("        " + x for x in lines)
        out.append("    }")

        last, at_g = 1, first
        for at_g in numbers:
            if not (skip and at_g == 2):
                i = limit - 1 if form == "down" else 0
                while True:
                    where = {"step": i, "scale": i * at_g, "shift": i + (at_g << 1), "down": i}[form]
                    if where < 0 if form == "down" else where >= limit:
                        break
                    if kind != "store":
                        env["s"] = (env["s"] + env[a][where] * 3) & 65535
                    if kind != "sum":
                        env[d][where] = (env[a][where] + at_g + last) & mask
                    if ahead:
                        last = (last + i) & 31
                    i += at_g if form == "step" else -at_g if form == "down" else 1
            if leave and env["s"] > 40000:
                break
        else:
            at_g = past
        env["s"] = (env["s"] + (at_g & 63) * 5 + last) & 65535

    def columns(self, ty, arrays, env, out):
        """`for k { s = s + a[k * w + j]; }`: a stride the loop does not change.

        The width is read from memory, so no pass knows it. The counter runs either way,
        by one or two; an access may run in some rounds only, a second one may sit a
        constant away, and the product or its diagonal may be read as a value. With a
        width near a quarter of the index's range the product wraps back into the array
        every fourth round, and only those rounds access it.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        a, d = r.choice(arrays), r.choice(arrays)
        v, w = f"w{len(out)}", r.choice([1, 2, 3, 5, 6, 7, 0, -1, -3, -5])
        far = r.random() < 0.2
        rounds = r.choice([0, 1, 2, 4, 5, 6, 7])
        by = r.choice([1, 1, 1, 2])
        down = r.random() < 0.25
        diagonal = 0 if far else r.choice([0, 0, 0, 1])
        ks = list(range(0, rounds, by))
        reach = [0] if far else [k * (w + diagonal) for k in ks] or [0]
        lo, hi = -min(reach + [0]), N - 1 - max(reach + [0])
        if lo > hi:
            w, reach = 1, [k * (1 + diagonal) for k in ks] or [0]
            lo, hi = 0, N - 1 - max(reach)
        j = r.randrange(lo, hi + 1)
        near = min(max(j + r.choice([-2, -1, 1, 2]), lo), hi)
        ty_k = "unsigned int" if far else r.choice(["int", "int", "long"])
        text = f"{1 << 30} + zero0" if far else f"{w} + zero0"
        product = f"(int)(k * {v})" if far else f"k * {v}"
        at = f"{product}{' + k' if diagonal else ''}"
        header = (f"for ({ty_k} k = {ks[-1] if ks else -1}; k >= 0; k = k - {by})" if down and not far
                  else f"for ({ty_k} k = 0; k < {rounds}{'' if far else ' + zero0'}; k = k + {by})")
        some = "(k & 3) == 0" if far else r.choice([None, None, "(k & 1) == 0", "(s & 1) == 0"])
        value, store, pair = r.random() < 0.3, r.random() < 0.35, r.random() < 0.35
        lines = [f"s = (s + {a}[{at} + {j}] * 3) & 65535;"]
        if pair:
            lines.append(f"s = (s ^ {a}[{at} + {near}]) & 65535;")
        if store:
            lines.append(f"{d}[{at} + {j}] = (s + 7) & {mask};")
        out.append(f"    {ty_k} {v} = {text};")
        out.append(f"    {header} {{")
        if some:
            out += [f"        if ({some}) {{"] + [f"            {x}" for x in lines] + ["        }"]
        else:
            out += [f"        {x}" for x in lines]
        if value:
            out.append(f"        s = (s + ((k * {v}) & 255)) & 65535;")
        out.append("    }")
        width = 1 << 30 if far else w
        for k in reversed(ks) if down and not far else ks:
            index = 0 if far else k * (w + diagonal)
            if some is None or (k & 3 if far else k & 1 if "k" in some else env["s"] & 1) == 0:
                env["s"] = (env["s"] + env[a][index + j] * 3) & 65535
                if pair:
                    env["s"] = (env["s"] ^ env[a][index + near]) & 65535
                if store:
                    env[d][index + j] = (env["s"] + 7) & mask
            if value:
                env["s"] = (env["s"] + ((k * width) & 255)) & 65535

    def through_pointers(self, ty, arrays, env, out):
        """`h(a + 3, a, n, x)`: a loop over pointers that may overlap.

        Some read one of them twice, a vector's elements apart, which is a load two vectors
        of one round can share as long as no store comes between them.
        """
        r = self.r
        mask = WIDTH_MASK[ty]
        count = r.choice([2, 2, 3])
        names = ["d", "q", "t"][:count]
        # Each pointer is an array and an offset into it. Mostly one array, a few
        # elements apart, which is where overlapping matters.
        base = r.choice(arrays)
        at = {}
        for name in names:
            a = base if r.random() < 0.7 else r.choice(arrays)
            at[name] = (a, 6 + r.choice([-5, -4, -3, -2, -1, 0, 0, 1, 2, 3, 4, 5]))
        n = r.choice([0, 1, 3, 5, 8, 11, 16, 17, 19])
        lanes = {"int": 4, "short": 8}.get(ty)
        apart = lanes if lanes and r.random() < 0.4 else 0
        if apart:
            n = min(r.choice([n, 16, 17, 19]), N - 12 - apart)
        down = r.random() < 0.25
        step = 1 if down or apart else r.choice([1, 1, 1, 1, 2, 3, 4])
        # In 0..=30 once the offset is added: at most 11 + 18 + 1.
        values = range(n - 1, -1, -1) if down else range(0, n, step)

        # Counting down to zero without passing it, the counter is one above the
        # element.
        ty_i, op = r.choice([("int", None), ("int", None), ("unsigned int", None),
                             ("unsigned long", None), ("int", "!="), ("unsigned int", "!="),
                             ("long", "!=")])
        above = down and (op or ty_i != "int")
        here = "i - 1" if above else "i"

        def read(name, k):
            a, off = at[name]
            return (f"{name}[{here} + {k}]" if k else f"{name}[{here}]",
                    lambda i: env[a][off + i + k])

        body, run = [], []
        total = r.random() < 0.4
        acc = {"v": env["x"]}
        statements = r.choice([1, 1, 2])
        # `d[i] = f(d[i + 4]); q[i] = g(d[i + 4]); s += d[i]`: the element a vector on is
        # read, then written, then read again as the next vector's own.
        others = [a for a in arrays if a != at["d"][0]]
        behind = bool(apart and others) and r.random() < 0.3
        if behind:
            at["q"] = (r.choice(others), at["q"][1])
            total, statements = True, 3
        # `d[i + 4] = f(d[i], d[i + 4])`: one vector may run at a time, and the next reads
        # what it stored. The entry checks on two pointers never let a loop get that far.
        ahead = bool(apart) and not behind and r.random() < 0.3
        if ahead:
            total, statements = False, 1
        for j in range(statements):
            sources = [read(r.choice(names), r.choice([0, 0, 0, 1])) for _ in range(r.choice([1, 2]))]
            if apart and j == 0:
                twice = "d" if ahead else r.choice(names)
                sources = [read(twice, 0), read(twice, apart)] + sources[1:]
            if ahead:
                sources = sources[:2]
            if behind:
                sources = [read("d", 0 if j == 2 else apart)]
            k = r.randrange(1, 9)
            text = " + ".join(t for t, _ in sources) + f" * {k}"

            def value(i, sources=sources, k=k):
                vals = [f(i) for _, f in sources]
                return sum(vals[:-1]) + vals[-1] * k
            if total and j == statements - 1:
                bits = r.choice([None, 1023])
                body.append(f"s = s + ({text});" if bits is None else f"s = (s + ({text})) & {bits};")

                def fold(i, value=value, bits=bits):
                    acc["v"] += value(i)
                    if bits is not None:
                        acc["v"] &= bits
                run.append(fold)
            else:
                dest = "dq"[j] if behind else "d" if ahead else r.choice(["d", "d", "d", names[-1]])
                past = apart if ahead else 0
                body.append(f"{dest}[{here}{f' + {past}' if past else ''}] = ({text}) & {mask};")

                def store(i, dest=dest, value=value, past=past):
                    a, off = at[dest]
                    env[a][off + i + past] = value(i) & mask
                run.append(store)
        params = ", ".join(f"{ty}* {name}" for name in names)
        fixed = r.random() < 0.3
        end = f"{n}" if fixed else "n"
        if above:
            header = f"for ({ty_i} i = {end}; i {op or '>'} 0; i = i - 1)"
        elif down:
            header = f"for (int i = {end} - 1; i >= 0; i = i - 1)"
        elif op and n % step == 0:
            header = f"for ({ty_i} i = 0; i != {end}; i = i + {step})"
        else:
            header = f"for ({ty_i} i = 0; i < {end}; i = i + {step})"
        fn = f"h{len(self.helpers)}"
        self.helpers.append(
            f"__attribute__((noinline)) int {fn}({params}, int n, int s) {{\n    {header} {{\n"
            + "".join(f"        {line}\n" for line in body) + "    }\n    return s;\n}\n")
        given = ", ".join(f"{a} + {off}" for a, off in (at[name] for name in names))
        out.append(f"    s = s + ({fn}({given}, {n}, x) & 65535);")
        for i in values:
            for one in run:
                one(i)
        env["s"] += acc["v"] & 65535
        out.append("    s = s & 65535;")
        env["s"] &= 65535

    def guarded(self, ty, arrays, env, out):
        """One statement, at times under a condition read back from a variable."""
        r = self.r
        kind = r.choice([self.statement] * 4 + [self.through_pointers] * 2 + [self.recurrence, self.nest] + [self.ring, self.ring, self.overlapping] + [self.kept] * 2 + [self.pointer_nest] * 2 + [self.strides] * 2 + [self.columns] * 2 + [self.narrowed] * 3 + [self.paired])
        if r.random() < 0.8:
            kind(ty, arrays, env, out)
            return
        # Equality is where `<` and `<=` differ.
        name, limit = f"c{len(out)}", r.choice([r.randrange(0, 9000), env["s"]])
        test, holds = r.choice([
            (f"s < {limit}", env["s"] < limit),
            (f"s < {limit} && x > 2", env["s"] < limit and env["x"] > 2),
            (f"(s > {limit}) == (x > 4)", (env["s"] > limit) == (env["x"] > 4)),
        ])
        when, runs = r.choice([(name, holds), (f"{name} == 0", not holds)])
        out.append(f"    int {name} = {test};")
        out.append(f"    if ({when}) {{")
        # A statement that is not run still has to be written, against state it
        # must leave alone.
        scratch = {k: list(v) if isinstance(v, list) else v for k, v in env.items()}
        kind(ty, arrays, env if runs else scratch, out)
        out.append("    }")

    def narrowed(self, ty, arrays, env, out):
        """`a[i] = (p[i + 1] * x + a[i] * 77 - 900) >> 8`: bits of a wide value a narrow store keeps.

        The shift goes from none to one past an element's width, and the value it shifts
        is negative or passes twice that width often enough to tell a wrong extension, a
        wrong half and a clamped lane from the right ones.
        """
        if ty not in ("short", "unsigned char"):
            self.statement(ty, arrays, env, out)
            return
        r = self.r
        bits = 8 if ty == "unsigned char" else 16
        width = 128 // bits
        count = r.choice([width, width, width + 1, 24, 28, N - 4])
        end = r.choice([f"{count}", f"{count} + zero0"])
        d, a, b = (r.choice(arrays) for _ in range(3))
        od, oa, ob = (r.randrange(0, N - count + 1) for _ in range(3))
        by_x, k = r.random() < 0.5, r.choice([-255, -77, 1, 77, 255, 256])
        op, c = r.choice(["+", "+", "-", "^", "*"]), r.choice([0, 128, -900, 40000])
        n = r.choice([0, 1, bits // 2, bits - 1, bits, bits, bits + 1])
        x, m = env["x"], abs(k)
        left, right = f"{a}[i + {oa}]", f"{b}[i + {ob}]"
        if ty == "short":
            # The other statements keep elements in 0..4095. These take the whole type.
            out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
            out.append(f"        {a}[i] = {a}[i] * 16 - 32768;")
            out.append("    }")
            env[a] = [v * 16 - 32768 for v in env[a]]
        text = (f"{left} * {right}" if op == "*" else
                f"({left} * {'x' if by_x else k} {op} {right} * {m})")
        out.append(f"    for (int i = 0; i < {end}; i = i + 1) {{")
        out.append(f"        {d}[i + {od}] = ({text} + {c}) >> {n};")
        out.append("    }")
        for i in range(count):
            u, v = env[a][i + oa], env[b][i + ob]
            if op == "*":
                t = u * v
            else:
                u, v = u * (x if by_x else k), v * m
                t = u + v if op == "+" else u - v if op == "-" else u ^ v
            t = (t + c) >> n
            env[d][i + od] = t & 255 if ty == "unsigned char" else (t + 32768) % 65536 - 32768
        if ty == "short":
            # Read whole, then back in the range the other statements multiply without overflow.
            for name in sorted({a, d}):
                out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
                out.append(f"        s = s ^ ({name}[i] & 65535);")
                out.append(f"        {name}[i] = {name}[i] & {WIDTH_MASK[ty]};")
                out.append("    }")
                for i in range(N):
                    env["s"] ^= env[name][i] & 65535
                    env[name][i] &= WIDTH_MASK[ty]

    def paired(self, ty, arrays, env, out):
        """`w[i] = (long)(a[i + 1] - 2000) + 5000000000; b[i] = (int)w[i] & 4095;`: 64-bit elements
        beside 32-bit ones, extended by sign or by zero and cut back.
        """
        if ty != "int":
            self.statement(ty, arrays, env, out)
            return
        r = self.r
        fit = lambda v: (v + 2**63) % 2**64 - 2**63
        w, v = f"w{len(out)}", f"v{len(out)}"
        count = r.choice([4, 5, 8, 13, N - 4])
        end = r.choice([f"{count}", f"{count} + zero0"])
        d, a = r.choice(arrays), r.choice(arrays)
        oa, ow, od = (r.randrange(0, N - count + 1) for _ in range(3))
        less, k = r.choice([0, 2000, 5000]), r.choice([1, -1, 77, 5000000000, -(2**40) + 3])
        op = r.choice(["+", "-", "^", "&", "|"])
        apply = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "^": lambda x, y: x ^ y,
                 "&": lambda x, y: x & y, "|": lambda x, y: x | y}[op]
        unsigned = r.random() < 0.3
        narrow = f"(unsigned int)({a}[i + {oa}] - {less})" if unsigned else f"({a}[i + {oa}] - {less})"
        constant = f"{k}" if k >= 0 else f"(0 - {-k})"
        out.append(f"    long {w}[{N}];")
        out.append(f"    long {v}[{N}];")
        out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
        out.append(f"        {w}[i] = (long)i * 6000000001;")
        out.append(f"        {v}[i] = 7 - (long)i * 4294967295;")
        out.append("    }")
        wide, other = [i * 6000000001 for i in range(N)], [7 - i * 4294967295 for i in range(N)]
        back = r.choice(["none", "same", "other"])
        out.append(f"    for (int i = 0; i < {end}; i = i + 1) {{")
        out.append(f"        {w}[i + {ow}] = (long){narrow} {op} {constant};")
        if back != "none":
            source = w if back == "same" else v
            at = ow if back == "same" else 0
            out.append(f"        {d}[i + {od}] = (int){source}[i + {at}] & 4095;")
        out.append("    }")
        for i in range(count):
            x = env[a][i + oa] - less
            if unsigned:
                x &= 2**32 - 1
            wide[i + ow] = fit(apply(x, k))
            if back != "none":
                env[d][i + od] = (wide[i + ow] if back == "same" else other[i]) & 4095
        out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
        out.append(f"        s = (s * 3 + (int)(({w}[i] ^ ({w}[i] >> 32)) & 65535)) & 65535;")
        out.append("    }")
        for x in wide:
            env["s"] = (env["s"] * 3 + ((x ^ (x >> 32)) & 65535)) & 65535

    def statement(self, ty, arrays, env, out):
        r = self.r
        header, values = self.loop()
        body, run = [], []
        for _ in range(r.choice([1, 1, 1, 2])):
            text, f = self.value(values, arrays)
            if r.random() < (0.35 if ty in ("short", "unsigned char") else 0.15):
                # The element as it is, widened by the addition and nothing else.
                a, (sub, g) = r.choice(arrays), self.subscript(values)
                op = r.choice(["+", "+", "+", "^"])
                body.append(f"s = s {op} {a}[{sub}];")

                def widen(i, a=a, g=g, op=op):
                    v = env[a][g(i)]
                    env["s"] = env["s"] + v if op == "+" else env["s"] ^ v
                run.append(widen)
            elif r.random() < 0.25:
                # Masked every step, from a start that may not fit the mask: the
                # start is kept whole when no iteration runs.
                op, keep = r.choice(["+", "^"]), r.choice([63, 255, 4095])
                body.append(f"s = (s {op} (({text}) & 4095)) & {keep};")

                def fold(i, f=f, op=op, keep=keep):
                    v = f(i, env) & 4095
                    env["s"] = (env["s"] + v if op == "+" else env["s"] ^ v) & keep
                run.append(fold)
            elif r.random() < 0.4:
                body.append(f"s = s + (({text}) & 4095);")
                run.append(lambda i, f=f: env.__setitem__("s", env["s"] + (f(i, env) & 4095)))
            else:
                a, (sub, g) = r.choice(arrays), self.subscript(values)
                mask = WIDTH_MASK[ty]
                body.append(f"{a}[{sub}] = ({text}) & {mask};")

                def store(i, a=a, g=g, f=f, mask=mask):
                    env[a][g(i)] = f(i, env) & mask
                run.append(store)
        out.append("    s = s + 5000;")
        env["s"] += 5000
        out.append(f"    {header} {{")
        out.extend("        " + line for line in body)
        out.append("    }")
        for i in values:
            for step in run:
                step(i)
        out.append("    s = s & 65535;")
        env["s"] &= 65535

    def program(self):
        """A chain of functions, each handing arrays to the next in tail position."""
        r = self.r
        ty = r.choice(TYPES)
        mask = WIDTH_MASK[ty]
        count = r.randrange(1, 4)
        functions = []
        env = {"p": None, "x": 0, "s": 0}

        # Outermost first, since each call's arguments are the caller's values.
        main_mul, main_add = r.randrange(1, 9), r.randrange(0, 50)
        env["p"] = [(i * main_mul + main_add) & mask for i in range(N)]
        env["x"] = r.randrange(1, 9)
        x0 = env["x"]
        for depth in range(count):
            out = []
            env["s"] = env["x"]
            locals_ = ["a", "b"][: r.randrange(1, 3)]
            for a in locals_:
                out.append(f"    {ty} {a}[{N}];")
            out.append("    int s = x;")
            out.append("    int zero0 = zero;")
            for a in locals_:
                k, m = r.randrange(1, 9), r.randrange(0, 40)
                src = "i" if r.random() < 0.5 else f"{N - 1} - i"
                out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
                out.append(f"        {a}[{src}] = (i * {k} + x + {m}) & {mask};")
                out.append("    }")
                env[a] = [0] * N
                for i in range(N):
                    env[a][i if src == "i" else N - 1 - i] = (i * k + env["x"] + m) & mask
            for _ in range(r.randrange(1, 4)):
                self.guarded(ty, ["p"] + locals_, env, out)
            # One element at the end would show few of the wrong ones.
            for a in ["p"] + locals_:
                out.append(f"    for (int i = 0; i < {N}; i = i + 1) {{")
                out.append(f"        s = (s * 3 + {a}[i]) & 65535;")
                out.append("    }")
                for v in env[a]:
                    env["s"] = (env["s"] * 3 + v) & 65535
            if depth + 1 == count:
                sub = r.randrange(N)
                out.append(f"    return s + p[{sub}] * 3 + a[{sub}];")
                env["result"] = env["s"] + env["p"][sub] * 3 + env["a"][sub]
            else:
                given = r.choice(["p"] + locals_)
                extra = r.choice(["s & 7", "(s & 7) + (x + 1) / (x + 1)", "x"])
                out.append(f"    return f{depth + 1}({given}, {extra});")
                nx = {"s & 7": env["s"] & 7, "x": env["x"]}.get(extra, (env["s"] & 7) + 1)
                env = {"p": list(env[given]), "x": nx, "s": 0}
            attr = "__attribute__((noinline)) " if r.random() < 0.7 else ""
            functions.append(f"{attr}int f{depth}({ty}* p, int x) {{\n" + "\n".join(out) + "\n}\n")
        protos = "".join(f"int f{d}({ty}* p, int x);\n" for d in range(count))
        return (
            f"// OUTPUT: {env['result']}\n// EXIT: 0\n\n"
            "extern int printf(char* fmt, ...);\n\nint zero = 0;\n" + protos + "\n" + "\n".join(self.helpers + functions)
            + f"\nint main(int argc, char** argv) {{\n    {ty} z[{N}];\n"
            + f"    for (int i = 0; i < {N}; i = i + 1) {{\n"
            + f"        z[i] = (i * {main_mul} + {main_add}) & {mask};\n    }}\n"
            + f'    printf("%d\\n", f0(z, {x0}));\n    return 0;\n}}\n')


if __name__ == "__main__":
    main(Gen)
