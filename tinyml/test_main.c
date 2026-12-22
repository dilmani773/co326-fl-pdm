/* PC check of the C code: compares with the Python int8 scores and times one inference.
 *   gcc -O2 -o test_ae test_main.c ae_int8.c -lm  &&  ./test_ae test_vectors.csv */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "ae_model.h"

int main(int argc, char **argv) {
    FILE *f = fopen(argc > 1 ? argv[1] : "test_vectors.csv", "r");
    if (!f) { printf("cannot open test vectors\n"); return 1; }
    static float V[2000][AE_N_IN], S[2000];
    int n = 0;
    while (n < 2000) {
        int k = 0;
        for (; k < AE_N_IN; k++) if (fscanf(f, "%f,", &V[n][k]) != 1) break;
        if (k < AE_N_IN || fscanf(f, "%f", &S[n]) != 1) break;
        n++;
    }
    fclose(f);
    int bad = 0;
    double max_rel = 0;
    for (int i = 0; i < n; i++) {
        float s = ae_score_norm(V[i]);
        double rel = fabs(s - S[i]) / (S[i] + 1e-9);
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-3) bad++;
    }
    printf("windows %d, max relative difference to Python %.2e, mismatches %d\n", n, max_rel, bad);
    int reps = 200000;
    volatile float sink = 0;
    clock_t t0 = clock();
    for (int r = 0; r < reps; r++) sink += ae_score_norm(V[r % n]);
    double us = (double)(clock() - t0) / CLOCKS_PER_SEC * 1e6 / reps;
    printf("%.3f us per inference on this PC (%d inferences)\n", us, reps);
    return bad != 0;
}
