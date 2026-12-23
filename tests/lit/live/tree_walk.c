// A binary search tree of nodes linked by pointers: insertions, lookups and a
// recursive walk.
//
// Every step loads the pointer the next step reads through, behind a comparison no
// predictor learns. The walk calls itself twice, so what lives across the first call
// has to survive it.

// OUTPUT: 211663
// EXIT: 0

extern int printf(char* fmt, ...);

struct Node {
    int key;
    int count;
    struct Node* left;
    struct Node* right;
};

__attribute__((noinline)) int next_random(int x) {
    return (x * 1103 + 12345) & 1048575;
}

__attribute__((noinline)) int find(struct Node* at, int key) {
    int steps = 0;
    while (at != 0) {
        steps = steps + 1;
        if (key == at->key) {
            return steps;
        }
        if (key < at->key) {
            at = at->left;
        } else {
            at = at->right;
        }
    }
    return 0 - steps;
}

__attribute__((noinline)) int weigh(struct Node* at, int depth) {
    if (at == 0) {
        return depth;
    }
    int left = weigh(at->left, depth + 1);
    int right = weigh(at->right, depth + 1);
    return ((left ^ at->key) + right * 3 + at->count) & 1048575;
}

int main(int argc, char** argv) {
    struct Node nodes[512];
    int chk = 0;
    int reps = 5 * argc;
    int x = argc;
    for (int r = 0; r < reps; r = r + 1) {
        int used = 0;
        for (int i = 0; i < 512; i = i + 1) {
            x = next_random(x);
            int key = x >> 6;
            struct Node* fresh = &nodes[used];
            fresh->key = key;
            fresh->count = 1;
            fresh->left = 0;
            fresh->right = 0;
            struct Node* at = &nodes[0];
            int placed = used == 0;
            while (placed == 0) {
                if (key == at->key) {
                    at->count = at->count + 1;
                    used = used - 1;
                    placed = 1;
                } else if (key < at->key) {
                    if (at->left == 0) {
                        at->left = fresh;
                        placed = 1;
                    } else {
                        at = at->left;
                    }
                } else {
                    if (at->right == 0) {
                        at->right = fresh;
                        placed = 1;
                    } else {
                        at = at->right;
                    }
                }
            }
            used = used + 1;
        }
        for (int i = 0; i < 512; i = i + 1) {
            chk = (chk + find(&nodes[0], (i * 37 + r) & 16383)) & 1048575;
        }
        chk = (chk + weigh(&nodes[0], 0)) & 1048575;
    }
    printf("%d\n", chk);
    return 0;
}
