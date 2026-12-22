/* int8 inference with fixed point requantization (same maths as TFLite Micro / CMSIS-NN
 * and as scripts/tinyml_quantize.py, so the results match the Python check). */
#include <math.h>
#include "ae_model.h"

#define MAX_W 64

static int64_t srdhm(int64_t a, int32_t b) {          /* saturating rounding doubling high mul */
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t ab = a * (int64_t)b;
    int64_t nudge = ab >= 0 ? ((int64_t)1 << 30) : (1 - ((int64_t)1 << 30));
    int64_t q = ab + nudge;
    return q >= 0 ? (q >> 31) : -((-q) >> 31);
}

static int64_t rdbpot(int64_t x, int e) {             /* rounding divide by power of two */
    int64_t mask = ((int64_t)1 << e) - 1;
    int64_t rem = x & mask;
    int64_t thr = (mask >> 1) + (x < 0);
    return (x >> e) + (rem > thr);
}

static int64_t mbqm(int64_t x, int32_t m0, int shift) {
    int left = shift > 0 ? shift : 0, right = shift < 0 ? -shift : 0;
    return rdbpot(srdhm(x * ((int64_t)1 << left), m0), right);
}

float ae_score_norm(const float *v) {
    int32_t a[MAX_W], b[MAX_W];
    for (int i = 0; i < AE_N_IN; i++) {
        long q = lrintf(v[i] / AE_IN_SCALE) + AE_IN_ZP;   /* lrintf: round half to even, like numpy */
        a[i] = q < -128 ? -128 : (q > 127 ? 127 : (int32_t)q);
    }
    int32_t *in = a, *out = b;
    for (int l = 0; l < AE_N_LAYERS; l++) {
        const ae_layer_t *L = &AE_LAYERS[l];
        int32_t lo = L->relu ? L->zp_out : -128;
        for (int o = 0; o < L->n_out; o++) {
            int64_t acc = L->b[o];
            const int8_t *w = L->w + o * L->n_in;
            for (int i = 0; i < L->n_in; i++) acc += (int64_t)w[i] * (in[i] - L->zp_in);
            int64_t y = mbqm(acc, L->m0[o], L->shift[o]) + L->zp_out;
            out[o] = (int32_t)(y < lo ? lo : (y > 127 ? 127 : y));
        }
        int32_t *t = in; in = out; out = t;
    }
    float mse = 0.0f;
    for (int i = 0; i < AE_N_IN; i++) {
        float r = (float)(in[i] - AE_OUT_ZP) * AE_OUT_SCALE - v[i];
        mse += r * r;
    }
    return mse / AE_N_IN;
}

float ae_score(const float *feats, int cond) {
    float v[AE_N_IN];
    for (int i = 0; i < AE_N_IN; i++) v[i] = (feats[i] - AE_NORM_MEAN[cond][i]) / AE_NORM_STD[cond][i];
    return ae_score_norm(v);
}

int ae_status(float score, float *mmas_out) {
    static float buf[AE_N_MMAS];
    static int n = 0, pos = 0;
    buf[pos] = score;
    pos = (pos + 1) % AE_N_MMAS;
    if (n < AE_N_MMAS) n++;
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += buf[i];
    float m = s / n;
    if (mmas_out) *mmas_out = m;
    return m >= AE_ABNORMAL ? 2 : (m >= AE_WARNING ? 1 : 0);
}
