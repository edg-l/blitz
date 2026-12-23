#!/usr/bin/env python3
"""Generate walks over linked structs whose `if`s choose which field to read, with their
answer.

`compile::ifconv` reads both fields and picks one where either read shows the other is
safe, which is wrong first where the arms are swapped, where the two fields belong to
different objects, or where memory changes in between. So these vary: the fields, their
types, their order and the distance between them; links followed left or right; `if`/`else`
and `?:`; arms that also store, before the read or after it, or compute with what they
read; a value on one side and a read on the other; and arms that each read through a
pointer that is null whenever the other arm runs.

Free of undefined behavior by construction. Every link leads to a node. A pointer that may
be null is set exactly where the flag its reads are guarded by says, and neither is written
after that. Values stay under 100, which every field type holds.
"""
import itertools

import swarm

from gen_main import main

TYPES = ["int", "int", "long", "long", "short", "char", "unsigned char", "unsigned int"]
COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
           ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


class Gen:
    def __init__(self, seed):
        self.r = swarm.source(seed)

    def condition(self):
        """A comparison of two values of the node: its C text and its value for a node."""
        r = self.r
        op, a = r.choice(list(COMPARE)), r.choice(self.values)
        if r.random() < 0.5:
            b = r.choice(self.values)
            return f"(int)at->{a} {op} (int)at->{b}", lambda n: COMPARE[op](n[a], n[b])
        k = r.randrange(0, 100)
        return f"(int)at->{a} {op} {k}", lambda n: COMPARE[op](n[a], k)

    def store(self):
        name, k = self.r.choice(self.values), self.r.randrange(0, 100)

        def run(n):
            n[name] = k
        return [f"at->{name} = {k};"], run

    def pick(self):
        """One of two fields goes to `v`, perhaps past a store or through arithmetic."""
        r = self.r
        cond = self.condition()
        first = r.choice(self.values)
        same = [x for x in self.values if self.types[x] == self.types[first]]
        names = [first, r.choice(same if r.random() < 0.7 else self.values)]
        r.shuffle(names)
        if r.random() < 0.25:
            text = f"v = {cond[0]} ? (int)at->{names[0]} : (int)at->{names[1]};"

            def run(e):
                n = self.nodes[e["at"]]
                e["v"] = n[names[0 if cond[1](n) else 1]]
            return [text], run
        arms = []
        for name in names:
            add = r.choice([0, 0, 0, 1, 7])
            before = self.store() if r.random() < 0.12 else ([], lambda n: None)
            after = self.store() if r.random() < 0.12 else ([], lambda n: None)
            read = f"v = (int)at->{name}{f' + {add}' if add else ''};"
            if r.random() < 0.1:
                name, read = None, f"v = {add};"
            arms.append((before[0] + [read] + after[0], before[1], name, add, after[1]))

        def run(e):
            n = self.nodes[e["at"]]
            _, before, name, add, after = arms[0 if cond[1](n) else 1]
            before(n)
            e["v"] = add + (n[name] if name else 0)
            after(n)
        return self.branch(cond[0], arms[0][0], arms[1][0]), run

    def branch(self, cond, yes, no):
        return [f"if ({cond}) {{"] + ["    " + x for x in yes] + ["} else {"] + ["    " + x for x in no] + ["}"]

    def guarded(self):
        """Each arm reads through the pointer that is not null there."""
        r = self.r
        a, b = r.choice(self.values), r.choice(self.values)
        there, own = r.random() < 0.5, r.random() < 0.3
        yes, no = "there", "other"
        # A pointer read before the branch leaves an arm nothing but the guarded read.
        early = r.random() < 0.7
        p, q = ("p", "q") if early else (f"at->{yes}", f"at->{no}")
        text = f"v = (int)at->{b};" if own else f"v = (int){q}->{b};"
        lines = self.branch("at->has != 0", [f"v = (int){p}->{a};"], [text])
        if there:
            lines = self.branch("at->has == 0", [text], [f"v = (int){p}->{a};"])
        if early:
            k = next(self.names)
            lines = [f"struct Node* p{k} = at->{yes};", f"struct Node* q{k} = at->{no};"] + [
                x.replace("(int)p->", f"(int)p{k}->").replace("(int)q->", f"(int)q{k}->") for x in lines]

        def run(e):
            n = self.nodes[e["at"]]
            if n["has"]:
                e["v"] = self.nodes[n[yes]][a]
            else:
                e["v"] = n[b] if own else self.nodes[n[no]][b]
        return lines, run

    def step(self):
        """Follows one of two links."""
        r = self.r
        cond = self.condition()
        left, right = r.choice(self.links), r.choice(self.links)
        text = r.choice([
            self.branch(cond[0], [f"at = at->{left};"], [f"at = at->{right};"]),
            [f"at = {cond[0]} ? at->{left} : at->{right};"],
        ])

        def run(e):
            n = self.nodes[e["at"]]
            e["at"] = n[left if cond[1](n) else right]
        return text, run

    def program(self):
        r = self.r
        self.names = itertools.count()
        self.values = [f"f{i}" for i in range(r.randrange(2, 6))]
        self.links = [f"to{i}" for i in range(r.randrange(2, 4))]
        few = r.sample(TYPES, r.randrange(1, 4))
        self.types = {x: r.choice(few) for x in self.values}
        members = [(f"{self.types[x]} {x};", x) for x in self.values]
        members += [(f"struct Node* {x};", x) for x in [*self.links, "there", "other"]] + [("int has;", "has")]
        if r.random() < 0.4:
            members.append((f"long gap[{r.choice([1, 5, 8, 20])}];", None))
        r.shuffle(members)
        count = r.randrange(2, 9)
        self.nodes, setup = [], []
        for i in range(count):
            n = {x: r.randrange(0, 100) for x in self.values}
            n.update({x: r.randrange(count) for x in self.links})
            n["has"] = r.randrange(2)
            n["there"] = r.randrange(count) if n["has"] else None
            n["other"] = None if n["has"] else r.randrange(count)
            self.nodes.append(n)
            for _, x in members:
                if x in self.links or x in ("there", "other"):
                    setup.append(f"    n[{i}].{x} = {'0' if n[x] is None else f'&n[{n[x]}]'};")
                elif x:
                    setup.append(f"    n[{i}].{x} = {n[x]};")
        parts = [r.choice([self.pick, self.pick, self.guarded])() for _ in range(r.randrange(0, 4))]
        parts.insert(r.randrange(len(parts) + 1), self.step())
        rounds, reads = r.randrange(1, 40), r.choice(self.values)
        e = {"at": 0, "v": 0}
        chk = 0
        for _ in range(rounds):
            for _, run in parts:
                run(e)
                chk = (chk * 31 + e["v"]) & 0xFFFFFFFF
            chk = (chk + self.nodes[e["at"]][reads]) & 0xFFFFFFFF
        out = [f"// OUTPUT: {chk}", "// EXIT: 0", "", "extern int printf(char* fmt, ...);", "", "struct Node {"]
        out += ["    " + text for text, _ in members] + ["};", ""]
        out += ["__attribute__((noinline)) unsigned int walk(struct Node* at, int rounds) {",
                "    unsigned int chk = 0;", "    int v = 0;",
                "    for (int i = 0; i < rounds; i = i + 1) {"]
        for lines, _ in parts:
            out += ["        " + x for x in lines] + ["        chk = chk * 31 + (unsigned int)v;"]
        out += [f"        chk = chk + (unsigned int)at->{reads};", "    }", "    return chk;", "}", "",
                "int main(int argc, char** argv) {", f"    struct Node n[{count}];"]
        out += setup + [f'    printf("%u\\n", walk(&n[0], {rounds}));', "    return 0;", "}"]
        return "\n".join(out) + "\n"


if __name__ == "__main__":
    main(Gen)
