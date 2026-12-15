/* SPDX-License-Identifier: Apache-2.0 */
/* q4_hc.c - qwen4exp hyper-connection residual mixing. */
#include "q4.h"

#include <string.h>

void q4_hc_scratch_size(int n_embd, int hc, int rank, size_t *floats)
{
    *floats = (size_t)2 * (size_t)(n_embd * hc) + (size_t)rank + (size_t)hc;
}

void q4_hc_mix(float *mixed, float *inject, const float *res, const q4_hc *h,
               int n_embd, int hc, float eps, float *scratch)
{
    const int hc_dim = n_embd * hc;
    const int rank = h->up.cols;
    const float inv = 1.0f / (float)hc;
    float *xn = scratch;
    float *lo = xn + hc_dim;
    float *gate = lo + rank + hc;
    int s, i;

    for (s = 0; s < hc; s++)
        q4_rmsnorm(xn + (size_t)s * n_embd, res + (size_t)s * n_embd,
                   h->norm + (size_t)s * n_embd, n_embd, eps);

    q4_matvec(lo, &h->down, xn);     /* rank + hc rows */
    for (i = 0; i < rank; i++) lo[i] = q4_silu(lo[i] * inv);
    if (inject)
        for (s = 0; s < hc; s++)
            inject[s] = 2.0f * q4_sigmoid(lo[rank + s] * inv);

    q4_matvec(gate, &h->up, lo);     /* hc * n_embd rows */
    memset(mixed, 0, (size_t)n_embd * sizeof(float));
    for (s = 0; s < hc; s++) {
        const float *g = gate + (size_t)s * n_embd;
        const float *x = xn + (size_t)s * n_embd;
        for (i = 0; i < n_embd; i++)
            mixed[i] += x[i] * q4_sigmoid(g[i]);
    }
    for (i = 0; i < n_embd; i++) mixed[i] *= inv;
}

void q4_hc_combine(float *res, const float *delta, const float *inject,
                   int n_embd, int hc)
{
    int s;
    for (s = 0; s < hc; s++) {
        float w = inject ? inject[s] : 1.0f;
        q4_vec_axpy(res + (size_t)s * n_embd, w, delta, n_embd);
    }
}
