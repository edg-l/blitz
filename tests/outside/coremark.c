// CoreMark, on the three sets of seeds whose results it knows.
// WITH: coremark/core_list_join.c coremark/core_main.c coremark/core_matrix.c coremark/core_state.c coremark/core_util.c
#include "outside.h"
#include "coremark/coremark.h"

volatile ee_s32 seed1_volatile, seed2_volatile, seed3_volatile, seed4_volatile, seed5_volatile;
ee_u32 default_num_contexts = 1;

void portable_init(core_portable *port, int *argc, char *argv[]) { port->portable_id = 1; }
void portable_fini(core_portable *port) { port->portable_id = 0; }
void start_time(void) {}
void stop_time(void) {}
CORE_TICKS get_time(void) { return 0; }
secs_ret time_in_secs(CORE_TICKS ticks) { return ticks; }

int coremark(int argc, char *argv[]);

int main(int argc, char **argv) {
    static const ee_s32 seeds[3][3] = {{0, 0, 0x66}, {0x3415, 0x3415, 0x66}, {8, 8, 8}};
    seed4_volatile = 10 * argc * outside_rounds(argc, argv);
    for (int i = 0; i < 3; i++) {
        seed1_volatile = seeds[i][0];
        seed2_volatile = seeds[i][1];
        seed3_volatile = seeds[i][2];
        coremark(argc, argv);
    }
    return 0;
}
