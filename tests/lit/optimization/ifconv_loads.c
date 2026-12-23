// Two fields of one struct are both loaded and one is picked without a branch.
//
// Whichever way the branch goes, the program reads the struct there, so both fields can
// be read. A search tree's step is this shape, and no predictor learns which way it goes.
// `either` reads two structs, one of which is null, and keeps its branch. So does
// `apart`, whose fields no cache line holds together.
//
// RUN: %tinyc %s -o %t --emit-asm | %blitztest %s

extern int printf(char* fmt, ...);

struct Node {
    int key;
    struct Node* left;
    struct Node* right;
};

struct Wide {
    long first;
    long between[8];
    long last;
};

__attribute__((noinline)) int depth(struct Node* at, int key) {
    int steps = 0;
    while (at != 0) {
        steps = steps + 1;
        if (key < at->key) {
            at = at->left;
        } else {
            at = at->right;
        }
    }
    return steps;
}

__attribute__((noinline)) int either(struct Node* a, struct Node* b, int first) {
    int key = 0;
    if (first > 0) {
        key = a->key;
    } else {
        key = b->key;
    }
    return key;
}

__attribute__((noinline)) long apart(struct Wide* w, int first) {
    long v = 0;
    if (first > 0) {
        v = w->first;
    } else {
        v = w->last;
    }
    return v;
}

int main(int argc, char** argv) {
    struct Node n[4];
    for (int i = 0; i < 4; i = i + 1) {
        n[i].key = i * 10;
        n[i].left = 0;
        n[i].right = 0;
    }
    n[2].left = &n[1];
    n[2].right = &n[3];
    n[1].left = &n[0];
    struct Wide w;
    w.first = 5;
    w.last = 6;
    printf("%d %d %d\n", depth(&n[2], -5), depth(&n[2], 15), depth(&n[2], 40));
    printf("%d %d\n", either(&n[1], 0, 1), either(0, &n[3], 0));
    printf("%ld %ld\n", apart(&w, 1), apart(&w, 0));
    return 0;
}

// CHECK-LABEL: # depth
// CHECK: cmov
// CHECK-LABEL: # either
// CHECK-NOT: cmov
// CHECK-LABEL: # apart
// CHECK-NOT: cmov
// CHECK-LABEL: # main
// OUTPUT: 3 2 2
// OUTPUT: 10 30
// OUTPUT: 5 6
// EXIT: 0
