/* SPDX-License-Identifier: Apache-2.0 */
#ifndef Q4_INTERNAL_H
#define Q4_INTERNAL_H

#include "q4.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

void q4_gdn_forward(q4_state *s, int l);
void q4_gdn_recur(q4_state *s, int l);
void q4_gdn_recur_batch(q4_state *s, int l, int n_tok);
void q4_sa_forward(q4_state *s, int l);
void q4_sa_attend(q4_state *s, int l, int pos);
int q4_sa_prefill_batch(q4_state *s, int l, int pos0, int n_tok);
void q4_moe_forward(q4_state *s, int l);
void q4_ple_apply(q4_state *s, int l);
void q4_ple_emb_token(q4_state *s, int l, int pos, int prev_eos, float *dst);
void q4_ple_post_token(q4_state *s, int l, float *res, const float *pk, const float *pv);

static inline float q4_dotf(const float *a, const float *b, int n)
{
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    {
        __m128 lo = _mm256_castps256_ps128(s0);
        __m128 hi = _mm256_extractf128_ps(s0, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        float acc = _mm_cvtss_f32(s);
        for (; i < n; i++) acc += a[i] * b[i];
        return acc;
    }
#else
    float acc = 0.0f;
    int i;
    for (i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
#endif
}

#endif
