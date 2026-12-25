#!/usr/bin/env python3
"""Which kinds of program does the compiler take too long over as they grow?

    python3 tests/explore_scaling.py [shape,shape...]     # every shape, at three sizes
    python3 tests/explore_scaling.py --check              # two sizes, against a limit

Each shape is one thing repeated: calls, stores in one block, loops, returns. Prints the
instructions to compile it at `n`, twice and four times that, and the two ratios. x2 is in step
with the program and x4 is its square. `--check` fails where a doubling costs more than
x2.4, but for the shapes in KNOWN, whose causes are in docs/WORKING-NOTES.md.

Instructions are the same on a busy machine. `perf record` on the program it leaves in
$CACHE_DIR/blitz-scaling/ says which pass it is. Env: TINYC.
"""
import concurrent.futures as cf
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.environ.get("CACHE_DIR", os.path.expanduser("~/.cache")), "blitz-scaling")
T = os.environ.get("TINYC", f"{ROOT}/target/checked/tinyc")
LIMIT = 2.4
KNOWN = {("loop_carried", "-O1")}
check = "--check" in sys.argv
names = [a for a in sys.argv[1:] if a != "--check"]
only = names[0].split(",") if names else None
os.makedirs(D, exist_ok=True)
P='extern int printf(char* fmt, ...);\n'; NI='__attribute__((noinline)) '
R=lambda n,f:"".join(f(i) for i in range(n))
main=lambda body,ret="0":P+f"int main(int argc, char** argv) {{\n{body}    return {ret};\n}}\n"
sh={}
def shape(n):
    def d(f): sh[f.__name__]=(n,f); return f
    return d
@shape(400)
def impure_chain(n): return "int g;\n"+R(n+1,lambda i:f"int f{i}(int a);\n")+R(n,lambda i:f"{NI}int f{i}(int a) {{ return f{i+1}(a + {i}) * 3; }}\n")+f"{NI}int f{n}(int a) {{ g = a; return a; }}\n"+main("",f"f0(argc)")
@shape(400)
def inline_calls(n): return "static int h(int a, int b) { if (a > b) { return a - b; } return a ^ 5; }\n"+main("    int s = argc;\n"+R(n,lambda i:f"    s = s + h(s, {i});\n"),"s & 63")
@shape(500)
def calls_args(n): return f"{NI}long h(long a, long b, long c, long d) {{ return a * b + c - d; }}\n"+main("    long s = argc;\n"+R(n,lambda i:f"    s = h(s, {i}, s + {i}, argc);\n"),"(int)(s & 63)")
@shape(300)
def dead_load_chain(n): return f"struct s {{ struct s* n; }};\n{NI}int f(struct s* p) {{\n"+R(n,lambda i:"    p = p->n;\n")+"    return 3;\n}\n"+main("    struct s a;\n    a.n = &a;\n","f(&a)")
@shape(800)
def stores_block(n): return f"{NI}void f(int* p, int* q, int x) {{\n"+R(n,lambda i:f"    p[{i}] = x + {i};\n")+"}\n"+f"int a[{2*n+9}];\n"+main("    f(a, a, argc);\n")
@shape(500)
def stores_loads(n): return f"{NI}void f(int* p, int* q, int x) {{\n"+R(n,lambda i:f"    p[{i}] = q[{(i*7)%n}] + x;\n")+"}\n"+f"int a[{2*n+9}];\n"+main("    f(a, a, argc);\n")
@shape(800)
def float_sum_block(n): return f"double a[{2*n+9}];\n{NI}double f(double* p) {{\n    double s = 0.0;\n"+R(n,lambda i:f"    s = s + p[{i}];\n")+"    return s;\n}\n"+main("","(int)f(a)")
@shape(600)
def live_across(n):
    r=random.Random(1); b=R(40,lambda i:f"    long v{i} = (long)argc * {i+3};\n")
    b+=R(n,lambda i:"    if (v{0} > {4}) {{\n        v{1} = v{1} + h(v{2});\n    }} else {{\n        v{3} = v{3} ^ v{0};\n    }}\n".format(*r.sample(range(40),4),i))
    return f"{NI}long h(long a) {{ return a * 7; }}\n"+main(b,"(int)(("+" ^ ".join(f"v{i}" for i in range(40))+") & 63)")
@shape(120)
def const_nests(n): return main("    int s = argc;\n    int a[64];\n    for (int i = 0; i < 64; i = i + 1) { a[i] = i * s; }\n"+R(n,lambda i:f"    for (int i = 0; i < 40; i = i + 1) {{\n        for (int j = 0; j < 4; j = j + 1) {{\n            s = s + a[(i + j * {i%7+1}) & 63];\n        }}\n    }}\n"),"s & 63")
@shape(1000)
def big_switch(n): return f"{NI}int f(int x, int y) {{\n    switch (x) {{\n"+R(n,lambda i:f"    case {i}:\n        y = y * {i%9+2} + {i};\n        break;\n")+"    }\n    return y;\n}\n"+main("","f(argc, 3) & 63")
@shape(1500)
def globals_many(n): return R(n,lambda i:f"int g{i} = {i};\n")+main("    int s = 0;\n"+R(n,lambda i:f"    s = s + g{i};\n"),"s & 63")
@shape(1000)
def strings_many(n): return main(R(n,lambda i:f'    printf("line {i}\\n");\n'))
@shape(600)
def else_if_chain(n): return f"{NI}int f(int x, int y) {{\n    if (y == 3) {{\n        x = x + 1;\n    }}"+R(n,lambda i:f" else if (x * {i+2} > y + {i}) {{\n        y = y + {i};\n    }}" if i<300 else "")+"\n"+R(max(0,n-300),lambda i:f"    if (x > {i}) {{\n        return y + {i};\n    }}\n")+"    return y;\n}\n"+main("","f(argc, 3) & 63")
@shape(1500)
def early_returns(n): return f"{NI}int f(int x, int y) {{\n"+R(n,lambda i:f"    if (x == {i*3}) {{\n        return y * {i};\n    }}\n    y = y ^ (x + {i});\n")+"    return y;\n}\n"+main("","f(argc, 3) & 63")
@shape(300)
def tail_pairs(n): return R(n,lambda i:f"int o{i}(int a, int b);\n")+R(n,lambda i:f"{NI}int e{i}(int a, int b) {{ if (a <= 0) {{ return b; }} return o{i}(a - 1, b + {i}); }}\n{NI}int o{i}(int a, int b) {{ if (a <= 0) {{ return b ^ 1; }} return e{i}(a - 1, b * 3); }}\n")+main("    int s = 0;\n"+R(n,lambda i:f"    s = s + e{i}(argc, {i});\n"),"s & 63")
@shape(300)
def arrays_many(n): return f"{NI}void h(int* p) {{ p[0] = p[1]; }}\n"+main("    int s = 0;\n"+R(n,lambda i:f"    int a{i}[4] = {{argc, {i}, 3, 4}};\n    h(a{i});\n    s = s + a{i}[0];\n"),"s & 63")
@shape(500)
def divides(n): return main("    int s = argc + 900;\n"+R(n,lambda i:f"    s = s / (argc + {i%5+1}) + (s << (argc & 7)) + {i};\n"),"s & 63")
@shape(700)
def vec_loops_calls(n): return f"int a[256];\n{NI}void h(int x) {{ a[x & 255] = x; }}\n"+main(R(n//4,lambda i:f"    for (int i = 0; i < argc * {i+9}; i = i + 1) {{\n        a[i & 255] = a[i & 255] + i;\n        if (i == {i}) {{\n            h(i);\n        }}\n    }}\n"),"a[3] & 63")
@shape(1500)
def functions_many(n): return R(n,lambda i:f"{NI}int f{i}(int a, int b) {{\n    if (a > b) {{\n        return a * {i};\n    }}\n    return b - {i};\n}}\n")+main("    int s = argc;\n"+R(n//10,lambda i:f"    s = s + f{i*10}(s, {i});\n"),"s & 63")
@shape(400)
def static_functions(n): return R(n,lambda i:f"static int f{i}(int a, int b) {{\n    if (a > b) {{\n        return a * {i};\n    }}\n    return b - {i};\n}}\n")+main("    int s = argc;\n"+R(n,lambda i:f"    s = s + f{i}(s, {i});\n"),"s & 63")
@shape(300)
def memory_over_blocks(n): return R(n,lambda i:f"int g{i};\n")+f"{NI}int f(int x) {{\n    int s = 0;\n"+R(n,lambda i:f"    g{i} = x + {i};\n")+R(n,lambda i:f"    if (x > {i*3}) {{ s = s + g{i}; }}\n")+"    return s;\n}\n"+main("","f(argc)")
@shape(600)
def pressure_block(n): return f"{NI}int f(int x) {{\n"+R(n,lambda i:f"    int v{i} = x * {i*2+3};\n")+"    int s = x;\n"+R(n,lambda i:f"    s = (s ^ v{i*7%n}) + v{i};\n")+"    return s;\n}\n"+main("","f(argc)")
@shape(200)
def loops_in_loop(n): return "int a[64];\n"+main("    int s = 0;\n    for (int k = 0; k < argc; k = k + 1) {\n"+R(n,lambda i:f"        for (int i = 0; i < argc + {i}; i = i + 1) {{ s = s + (a[i & 63] ^ k); }}\n")+"    }\n","s & 63")
@shape(300)
def loop_carried(n): return f"{NI}int f(int n, int x) {{\n"+R(n,lambda i:f"    int v{i} = x + {i};\n")+"    for (int i = 0; i < n; i = i + 1) {\n"+R(n,lambda i:f"        v{i} = v{i} * 3 + v{(i+1)%n};\n")+"    }\n    return "+" ^ ".join(f"v{i}" for i in range(n))+";\n}\n"+main("","f(argc, argc)")
@shape(400)
def shifts_block(n): return f"{NI}long f(long x, int k) {{\n    long s = x;\n"+R(n,lambda i:f"    s = s + (x << (k + {i})) ;\n")+"    return s;\n}\n"+main("","(int)f(argc, argc)")
def cost(name,n,lvl):
    f=f"{D}/{name}{n}{lvl}"
    open(f+".c","w").write(sh[name][1](n))
    r=subprocess.run(["perf","stat","-x,","-o",f+".st","-e","instructions:u","prlimit","--cpu=45","--as=8000000000",T,f+".c",lvl,"-c","-o",f+".o"],capture_output=True,text=True)
    if r.returncode: return None,(r.stderr.strip().splitlines() or ["killed"])[-1][:120]
    return int([l for l in open(f+".st") if "instr" in l][0].split(",")[0]),""
def row(k):
    name, lvl = k
    n = sh[name][0]
    a, ea = cost(name, n, lvl)
    b, eb = cost(name, 2 * n, lvl)
    c = cost(name, 4 * n, lvl)[0] if a and b and b < 15e9 and not check else None
    return name, lvl, n, a, b, c, ea or eb


ks = [(s, l) for s in sh for l in ("-O1", "-O0") if not only or s in only]
with cf.ThreadPoolExecutor(int(os.environ.get("JOBS", "6"))) as ex:
    rows = list(ex.map(row, ks))
rows.sort(key=lambda r: -(r[4] / r[3] if r[3] and r[4] else 99))
failed = False
for name, lvl, n, a, b, c, e in rows:
    bad = not a or not b or (b > LIMIT * a and (name, lvl) not in KNOWN)
    failed |= bad
    if check and not bad:
        continue
    g = lambda x: f"{x / 1e9:8.2f}G" if x else "       -"
    print(f"{name:18}{lvl} n={n:5} {g(a)}{g(b)}{g(c)}  x{(b or 0) / (a or 1):5.2f} x{(c or 0) / (b or 1):5.2f}  {e}")
if check:
    print(f"scaling: {len(rows)} shapes doubled, " + ("FAIL: see the rows above" if failed else f"ok (limit x{LIMIT})"))
    sys.exit(failed)
