// A constant and the two-address add that updates it are one VReg after
// coalescing, and spilling that VReg re-emitted the constant at every use.
//
// `v1 = -46` and `v0 + v1`, computed as `v1 += -42`, shared a register. It was
// spilled, the plan kept one definition per VReg, and the constant's came last
// in block order: the add was dropped and the sum came out 42 too large. A
// VReg is recomputed at its uses only when every definition of it is the same
// instruction.
//
// Reduced from `args` seed 112. The add only spills once the splitter counts
// all six callee-saved registers across a call.

// OUTPUT: 2757
// EXIT: 0

extern int printf(char* fmt, ...);
int f0(int p0, int p1, int p2, int p3, int p4, int p5, int p6, int p7, int p8, int p9, int p10) {
    if ((((p3 & 255) << 0) != (p2 / -6))) {
        for (int i21 = 0; i21 < 6; i21++) {
            if ((-41 == p8)) {
                if ((p6 < p1)) {
                    if ((22 <= p7)) {
                        p0 = p9;
                    } else {
                        if ((p8 <= p3)) {
                            if ((p4 >= i21)) {
                                if ((-61 != p10)) {
                                    if ((p2 > p7)) {
                                    }
                                    p7 = p5;
                                }
                            }
                            if ((p1 != -81)) {
                                if ((p7 <= p1)) {
                                    if ((p7 >= p4)) {
                                    }
                                }
                                p10 = p0;
                            }
                        }
                    }
                    if ((p3 >= p10)) {
                        if ((-100 < 67)) {
                        }
                    }
                }
            }
        }
    }
    return ((((p7 & 255) >> 4) & 255) >> 2);
}
int f1(int p0, int p1, int p2, int p3, int p4, int p5, int p6) {
    if ((p4 >= p3)) {
        p5 = ((36 & 255) << 3);
        for (int i30 = 0; i30 < 4; i30++) {
        }
        for (int i29 = 0; i29 < 4; i29++) {
            if ((p1 >= 85)) {
                if ((94 >= p0)) {
                    if ((21 != p0)) {
                    }
                    if ((i29 >= p5)) {
                        if ((p3 <= p0)) {
                            if ((p4 == p5)) {
                                if ((p0 <= p6)) {
                                    if ((78 < p3)) {
                                        if ((p4 <= -2)) {
                                        }
                                    }
                                    if ((p3 >= 65)) {
                                        if ((p4 == 31)) {
                                        }
                                    }
                                }
                                if ((70 != 45)) {
                                }
                            }
                            if ((p5 <= -58)) {
                            }
                            if ((p5 != 60)) {
                                p3 = -29;
                                p6 = -37;
                            }
                        }
                    }
                    if ((p2 != p0)) {
                    }
                }
            }
        }
    }
    p3 = (((p0 * p3) & 255) >> 2);
    return ((p4 - p1) + ((-45 & 1023) & 964));
}
int main() {
    int arr[8];
    arr[0] = -7;
    arr[1] = -4;
    arr[2] = -1;
    arr[4] = 5;
    arr[5] = 8;
    arr[6] = 11;
    arr[7] = 14;
    int v0 = -42;
    int v1 = -46;
    int v2 = -21;
    int v3 = -1;
    int v4 = -33;
    int v5 = 29;
    int v6 = -48;
    int v7 = -49;
    int v8 = -18;
    int v9 = -50;
    double d3 = 24.0;
    double d5 = 5.0;
    for (int i36 = 0; i36 < 1; i36++) {
        v8 = ((v1 & 1023) & 104);
    }
    arr[(((v4 & 1023) & 675)) & 7] = (((((v8 & 1023) & 948) % 16) & 255) << 1);
    v8 = f1(((v6 & 1023) ^ 274), (57 + v7), -98, -3, v5, ((-11 & 255) >> 4), v5);
    v2 = f0(((v5 & 255) << 3), v9, ((v5 & 1023) ^ 985), (v7 + v4), ((v6 & 1023) | 338), ((9 & 1023) & 151), v3, (v0 % -3), (v6 * 52), v9, ((v4 & 1023) & 472));
    if (((v7 - v4) == (v7 / 8))) {
                v1 = 48;
            v4 = 92;
    }
    v6 = f1(v3, (v3 - v8), (36 - -44), ((v8 & 255) >> 3), (v2 % 8), ((v7 & 255) >> 2), (v2 + 27));
    d5 = (d5 + (d5 * d3));
    printf("%d\n", (((((((((((((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7) + v8) + v9) + arr[(0) & 7]) + arr[(1) & 7]) + arr[(2) & 7]) + arr[(3) & 7]) + arr[(4) & 7]) + arr[(5) & 7]) + arr[(6) & 7]) + arr[(7) & 7]));
    return 0;
}
