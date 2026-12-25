// cJSON: reads its own test inputs, prints them two ways, and compares and edits the trees.
#include "outside.h"
#include "cjson/cJSON.c"

int main(int argc, char **argv) {
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        for (int i = 1; i <= 11; i++) {
            char path[300];
            snprintf(path, sizeof path, OUTSIDE "/cjson/tests/inputs/test%d", i);
            size_t size;
            char *text = outside_read(path, &size);
            cJSON *tree = cJSON_Parse(text);
            if (tree == NULL) {
                printf("%d: wrong at %ld\n", i, (long)(cJSON_GetErrorPtr() - text));
                free(text);
                continue;
            }
            cJSON *copy = cJSON_Duplicate(tree, 1);
            cJSON_AddItemToArray(copy, cJSON_CreateNumber(i * 1.1e10 / 7));
            char *pretty = cJSON_Print(tree), *plain = cJSON_PrintUnformatted(copy);
            printf("%d: %d %d\n%s\n%s\n", i, cJSON_Compare(tree, copy, 1), cJSON_GetArraySize(copy), pretty, plain);
            free(pretty);
            free(plain);
            free(text);
            cJSON_Delete(tree);
            cJSON_Delete(copy);
        }
    }
    return 0;
}
