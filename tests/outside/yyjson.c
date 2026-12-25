// yyjson: writes a document of every kind of value, reads it back, and changes it. Its numbers
// go through conversions of its own in both directions.
#include "outside.h"
#include "yyjson/src/yyjson.c"

static void numbers(void) {
    static const char *const texts[] = {
        "0", "-0.0", "1e-400", "4.9406564584124654e-324", "2.2250738585072011e-308", "1.7976931348623157e308",
        "123456789012345678901234567890", "0.1", "-1.5e-7", "9007199254740993", "18446744073709551615",
        "-9223372036854775808", "3.14159265358979323846264338327950288", "1e23", "8.5e+15", "1e309",
    };
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++) {
        yyjson_read_err error;
        yyjson_doc *doc = yyjson_read_opts((char *)texts[i], strlen(texts[i]), 0, NULL, &error);
        char *back = doc ? yyjson_write(doc, 0, NULL) : NULL;
        printf("%s -> %s %u\n", texts[i], back ? back : "none", error.code);
        free(back);
        yyjson_doc_free(doc);
    }
}

int main(int argc, char **argv) {
    numbers();
    for (int round = outside_rounds(argc, argv); round > 0; round--) {
        yyjson_mut_doc *made = yyjson_mut_doc_new(NULL);
        yyjson_mut_val *list = yyjson_mut_arr(made);
        yyjson_mut_doc_set_root(made, list);
        for (int i = 0; i < 3000; i++) {
            yyjson_mut_val *entry = yyjson_mut_arr_add_obj(made, list);
            uint64_t bits = (uint64_t)outside_random() << 40 ^ (uint64_t)outside_random() << 20 ^ outside_random();
            double real;
            memcpy(&real, &bits, sizeof real);
            yyjson_mut_obj_add_uint(made, entry, "id", bits);
            yyjson_mut_obj_add_real(made, entry, "real", real - real == 0 ? real : 0.5);
            yyjson_mut_obj_add_bool(made, entry, "odd", i & 1);
            char text[40];
            int length = outside_random() % 38;
            for (int j = 0; j < length; j++) text[j] = 1 + outside_random() % 126;
            text[length] = 0;
            yyjson_mut_obj_add_strcpy(made, entry, "text \303\251", text);
        }
        size_t size;
        char *text = yyjson_mut_write(made, YYJSON_WRITE_PRETTY | YYJSON_WRITE_ESCAPE_UNICODE, &size);
        outside_show("pretty", (uint8_t *)text, size);
        yyjson_doc *doc = yyjson_read(text, size, 0);
        size_t plain_size;
        char *plain = yyjson_write(doc, 0, &plain_size);
        outside_show("plain", (uint8_t *)plain, plain_size);
        yyjson_val *entry = yyjson_ptr_get(yyjson_doc_get_root(doc), "/2999/real");
        yyjson_mut_doc *copy = yyjson_doc_mut_copy(doc, NULL);
        bool same = yyjson_mut_equals(yyjson_mut_doc_get_root(made), yyjson_mut_doc_get_root(copy));
        printf("%.17g %d\n", yyjson_get_real(entry), same);
        yyjson_mut_doc_free(copy);
        text[size / 2] = 1;
        yyjson_read_err error;
        yyjson_doc *broken = yyjson_read_opts(text, size, 0, NULL, &error);
        printf("%d %u %lu\n", broken == NULL, error.code, error.pos);
        yyjson_doc_free(broken);
        free(text);
        free(plain);
        yyjson_doc_free(doc);
        yyjson_mut_doc_free(made);
    }
    return 0;
}
