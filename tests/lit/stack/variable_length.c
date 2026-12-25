// Arrays of variable length and alloca. The loops would take gigabytes if an array were not freed
// on every way out of its block: the end, break, continue and goto.

// OUTPUT: 666628749
// OUTPUT: 16155
// OUTPUT: 1 2 3 4 5 9 172227 5
// OUTPUT: 172248
// OUTPUT: 15.00 4
// OUTPUT: 15.00
// OUTPUT: 3628800
// EXIT: 0

int printf(const char *, ...); void *memset(void *, int, unsigned long); void *alloca(unsigned long);
struct S { long a; char b; };
__attribute__((noinline)) long sum(const int *a, int n) { long s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }
__attribute__((noinline)) long vla(int n) {
    int a[n]; struct S s[n + 1]; char *before = 0;
    for (int i = 0; i < n; i++) { a[i] = i * i; s[i].a = i; }
    long total = sizeof a + sizeof s + sizeof a / sizeof a[0] + sizeof(a[0]) + (((unsigned long)a & 15) == 0);
    n = 1000;
    total += sizeof a;
    for (int round = 0; round < 100000; round++) {
        char buf[1000 + (round & 7)];
        if (!before) before = buf;
        memset(buf, round, sizeof buf);
        total += buf[sizeof buf - 1];
        if (round % 3 == 0) continue;
        if (round % 5 == 1) { long inner[round % 50 + 1]; inner[round % 50] = round; total += inner[round % 50]; if (round % 2) continue; if (round == 90001 + 5) break; }
        total += buf == before;
    }
    return total + sum(a, 10) + s[3].a;
}
__attribute__((noinline)) long jumps(int n) {
    int k = 0; long t = 0;
top:;
    { char big[n * 100]; big[0] = k; big[n * 100 - 1] = 1; t += big[0] + big[n * 100 - 1]; if (++k < 30000) goto top; { short more[k]; more[k - 1] = 3; t += more[k - 1]; if (t & 1) goto out; } t += 7; }
out: return t;
}
struct L { struct L *next; int v; };
__attribute__((noinline)) int list(int n) {
    struct L *head = 0;
    for (int i = 0; i < n; i++) { struct L *l = alloca(sizeof *l); l->next = head; l->v = i; head = l; }
    char *p = __builtin_alloca(n * 3 + 1); p[n * 3] = 5; int s = p[n * 3];
    for (; head; head = head->next) s = s * 3 + head->v;
    return s + printf("%d %d %d %d %d %d %d %d\n", 1, 2, 3, 4, 5, n, s, p[n * 3]);
}
__attribute__((noinline)) double fp(int n, double x, int a[n]) { double d[n]; for (int i = 0; i < n; i++) d[i] = x * a[i]; double s = 0; for (int i = 0; i < n; i++) s += d[i]; printf("%.2f %d\n", s, n); return s; }
int fact(int n) { int a[n + 1]; a[n] = n; if (n < 2) return 1; return fact(n - 1) * a[n]; }
int main(void) { int a[4] = {1, 2, 3, 4}; printf("%ld\n", vla(20)); printf("%ld\n", jumps(9)); printf("%d\n", list(9)); printf("%.2f\n", fp(4, 1.5, a)); printf("%d\n", fact(10)); return 0; }
