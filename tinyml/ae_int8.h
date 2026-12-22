/* int8 autoencoder for a microcontroller (ESP32 S3 or any C99 target).
 * The model numbers are in ae_model.h, made by scripts/tinyml_quantize.py. */
#ifndef AE_INT8_H
#define AE_INT8_H
#include <stdint.h>

typedef struct {
    int n_in, n_out;
    const int8_t *w;        /* n_out x n_in, row major, symmetric per output neuron */
    const int32_t *b;       /* bias, scale = input scale x weight scale */
    const int32_t *m0;      /* fixed point multiplier per output neuron */
    const int8_t *shift;    /* power of two exponent per output neuron */
    int32_t zp_in, zp_out;  /* zero points of the input and output activations */
    int relu;
} ae_layer_t;

/* Reconstruction error (MSE) for one window. feats: the 10 envelope features in the
 * model's order. cond: operating condition index (see the comment in ae_model.h). */
float ae_score(const float *feats, int cond);

/* Same, for features that are already normalized. */
float ae_score_norm(const float *v);

/* MMAS over the last AE_N_MMAS scores and the alarm status: 0 normal, 1 warning, 2 abnormal. */
int ae_status(float score, float *mmas_out);

#endif
