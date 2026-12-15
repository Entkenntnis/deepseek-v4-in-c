/* SPDX-License-Identifier: Apache-2.0 */
/* q4_ops.c - activations, norms, rope and small vector helpers. */
#include "q4.h"

#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

float q4_expf(float x) { return expf(x); }
float q4_sqrtf(float x) { return sqrtf(x); }
float q4_silu(float x) { return x / (1.0f + expf(-x)); }
float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
float q4_softplus(float x)
{
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

void q4_rmsnorm(float *out, const float *in, const float *w, int n, float eps)
{
    float ss = 0.0f, inv;
    int i;
    for (i = 0; i < n; i++) ss += in[i] * in[i];
    inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++) out[i] = in[i] * inv * w[i];
}

void q4_vec_add(float *dst, const float *src, int n)
{
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i,
            _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#endif
    for (; i < n; i++) dst[i] += src[i];
}

void q4_vec_axpy(float *dst, float a, const float *src, int n)
{
    int i = 0;
#if defined(__AVX2__)
    {
        __m256 va = _mm256_set1_ps(a);
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i,
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i),
                                _mm256_loadu_ps(dst + i)));
    }
#endif
    for (; i < n; i++) dst[i] += a * src[i];
}

void q4_rope_apply(const q4_state *s, float *v, int n_heads, int hd, int pos)
{
    const q4_cfg *c = &s->m->cfg;
    int half = c->rope_dim / 2, h, i;
    for (h = 0; h < n_heads; h++) {
        float *p = v + (size_t)h * hd;
        for (i = 0; i < half; i++) {
            float ang = (float)pos * s->inv_freq[i];
            float sn = sinf(ang), cs = cosf(ang);
            float a = p[i], b = p[i + half];
            p[i] = a * cs - b * sn;
            p[i + half] = a * sn + b * cs;
        }
    }
}
