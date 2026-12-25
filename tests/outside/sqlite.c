// SQLite: a database in memory, with what its queries say.
#include "outside.h"
#define SQLITE_OS_OTHER 1
#define SQLITE_THREADSAFE 0
#define SQLITE_TEMP_STORE 3
#define SQLITE_OMIT_LOAD_EXTENSION
// It has pointers to a volatile struct, which tinyc does not.
#define SQLITE_OMIT_WAL 1
#define SQLITE_ENABLE_FTS4
#define SQLITE_ENABLE_RTREE
#define LONGDOUBLE_TYPE double
#include "sqlite/sqlite3.c"

// A system without files.
static int open_none(sqlite3_vfs *vfs, const char *name, sqlite3_file *file, int flags, int *got) {
    return SQLITE_CANTOPEN;
}
static int same_bytes(sqlite3_vfs *vfs, int size, char *to) {
    memset(to, 7, size);
    return size;
}
static int same_time(sqlite3_vfs *vfs, double *to) {
    *to = 2460000.5;
    return SQLITE_OK;
}
static int full_name(sqlite3_vfs *vfs, const char *name, int size, char *to) {
    sqlite3_snprintf(size, to, "%s", name);
    return SQLITE_OK;
}
int sqlite3_os_init(void) {
    static sqlite3_vfs vfs = {
        .iVersion = 1, .szOsFile = sizeof(sqlite3_file), .mxPathname = 100, .zName = "none",
        .xOpen = open_none, .xFullPathname = full_name, .xRandomness = same_bytes, .xCurrentTime = same_time,
    };
    return sqlite3_vfs_register(&vfs, 1);
}
int sqlite3_os_end(void) { return SQLITE_OK; }

static int show(void *unused, int count, char **values, char **names) {
    for (int i = 0; i < count; i++) printf("%s%s", i ? "|" : "", values[i] ? values[i] : "null");
    putchar('\n');
    return 0;
}

static const char *const steps[] = {
    "create table n(i integer primary key, a int, b real, c text)",
    "with recursive r(i) as (select 1 union all select i + 1 from r where i < 20000)"
    " insert into n select i, i * 7919 % 10007, i / 7.0, 'row ' || (i * i % 997) from r",
    "create index na on n(a); create index nc on n(c, b)",
    "select count(*), sum(a), avg(b), min(c), max(c), total(b) from n",
    "select c, count(*), sum(a) from n group by c having count(*) > 20 order by 2 desc, 1 limit 8",
    "select x.i, y.i, x.a from n x join n y on x.a = y.a + 1 where x.i < 60 order by 1, 2 limit 20",
    "select i, a, sum(a) over (partition by i % 5 order by i rows 3 preceding), rank() over (order by a) from n where i < 25 order by i",
    "select upper(c), substr(c, 3, 4), length(c), instr(c, '9'), replace(c, 'row', 'x'), printf('%08.3f|%x|%e', b, a, b) from n where c like '%99%' and i < 900",
    "explain query plan select * from n where a between 5 and 9 and c glob 'row 1*'",
    "select * from n where a between 5 and 9 and c glob 'row *' order by b",
    "update n set b = b * 1.5, c = c || '!' where a % 3 = 0; select count(*), round(sum(b), 4) from n where c like '%!'",
    "begin; delete from n where i % 2; select count(*) from n; rollback; select count(*) from n",
    "delete from n where a > 9000; select count(*), sum(i) from n; pragma integrity_check",
    "create table t(k primary key, v) without rowid; insert into t select a, c from n where i < 500; select sum(k) from t",
    "insert into t values (1, 2), (1, 3)",
    "create trigger tr after insert on t begin update t set v = 'new' where k = new.k; end; insert into t values (-5, 'old'); select * from t where k < 0",
    "create virtual table f using fts4(body); insert into f select c || ' and ' || a from n where i < 2000; select count(*) from f where f match 'row 5*'",
    "create virtual table g using rtree(id, x0, x1, y0, y1); insert into g select i, a, a + 5, b, b + 3 from n where i < 3000; select count(*), sum(id) from g where x0 > 500 and x1 < 900 and y0 > 50",
    "select 0.1 + 0.2, 1e100, 9223372036854775807 + 1, 5 / 2, -5 % 3, 1 << 62, ~5, cast('12.5abc' as real), 'a' < 'B', null is null",
    "select datetime(2451545.25), strftime('%Y %j %W', '2024-02-29'), julianday('2000-01-01')",
    "with recursive m(x, y, n, u, v) as (select x / 8.0 - 2, y / 4.0 - 1, 0, 0.0, 0.0 from (select value x from (with recursive c(value) as (select 0 union all select value + 1 from c where value < 20) select value from c)), (select value y from (with recursive c(value) as (select 0 union all select value + 1 from c where value < 7) select value from c))"
    " union all select x, y, n + 1, u * u - v * v + x, 2 * u * v + y from m where n < 25 and u * u + v * v < 4) select y, group_concat(most, ' ') from (select x, y, max(n) most from m group by y, x) group by y",
    "select nothing from nowhere",
};

int main(int argc, char **argv) {
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        sqlite3 *db;
        printf("%d\n", sqlite3_open(":memory:", &db));
        for (size_t i = 0; i < sizeof steps / sizeof *steps; i++) {
            char *said = NULL;
            int status = sqlite3_exec(db, steps[i], show, NULL, &said);
            printf("%lu: %d %s\n", i, status, said ? said : "");
            sqlite3_free(said);
        }
        printf("%d\n", sqlite3_close(db));
    }
    return 0;
}
