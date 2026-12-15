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
    unsigned char down_s[Q4_ACT_SCRATCH_MAX], up_s[Q4_ACT_SCRATCH_MAX];
    q4_act down_a, up_a;
    int use_down = q4_act_supported(h->down.type, h->down.cols);
    int use_up = q4_act_supported(h->up.type, h->up.cols);
    int s, i;

    for (s = 0; s < hc; s++)
        q4_rmsnorm(xn + (size_t)s * n_embd, res + (size_t)s * n_embd,
                   h->norm + (size_t)s * n_embd, n_embd, eps);
    if (use_down) q4_act_pack(&down_a, xn, h->down.cols, down_s);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(guided, 8)
#endif
        for (s = 0; s < h->down.rows; s++)
            lo[s] = use_down ? q4_row_dot_act(&down_a, &h->down, s)
                             : q4_row_dot(xn, &h->down, s);
#ifdef _OPENMP
#pragma omp single
#endif
        {
            for (i = 0; i < rank; i++) lo[i] = q4_silu(lo[i] * inv);
            if (inject)
                for (s = 0; s < hc; s++)
                    inject[s] = 2.0f * q4_sigmoid(lo[rank + s] * inv);
            if (use_up) q4_act_pack(&up_a, lo, h->up.cols, up_s);
        }
#ifdef _OPENMP
#pragma omp for schedule(guided, 8)
#endif
        for (s = 0; s < h->up.rows; s++)
            gate[s] = use_up ? q4_row_dot_act(&up_a, &h->up, s)
                             : q4_row_dot(lo, &h->up, s);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (i = 0; i < n_embd; i++) {
            float sum = 0.0f;
            int k;
            for (k = 0; k < hc; k++)
                sum += xn[(size_t)k * n_embd + i] *
                       q4_sigmoid(gate[(size_t)k * n_embd + i]);
            mixed[i] = sum * inv;
        }
    }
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
