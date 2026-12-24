// jsmn on JSON with every kind of token, and on broken JSON.
#include "outside.h"
#include "jsmn/jsmn.h"

static const char *documents[] = {
    "{\"name\": \"Jack\", \"ids\": [1, 2.5, -3e7], \"on\": true, \"off\": null}",
    "[[[]], {}, {\"a\": {\"b\": [\"\\u00e9\\n\", \"\"]}}]",
    "{\"open\": [1, 2",
    "[1, 2}}",
    "\"\\x\"",
    "",
};

int main(int argc, char **argv) {
    for (int round = 0; round < argc; round++) {
        for (int i = 0; i < (int)(sizeof(documents) / sizeof(documents[0])); i++) {
            jsmn_parser parser;
            jsmntok_t tokens[32];
            const char *text = documents[i];
            for (int room = 4; room <= 32; room *= 2) {
                jsmn_init(&parser);
                int count = jsmn_parse(&parser, text, strlen(text), tokens, room);
                printf("%d: %d\n", i, count);
                for (int t = 0; t < count; t++)
                    printf(" %d %d %d %d\n", tokens[t].type, tokens[t].start, tokens[t].end,
                           tokens[t].size);
            }
            jsmn_init(&parser);
            printf("counts %d\n", jsmn_parse(&parser, text, strlen(text), NULL, 0));
        }
    }
    return 0;
}
