/* SPDX-License-Identifier: Apache-2.0 */
/* q4_gdn.c - Gated DeltaNet recurrence (30 of the 40 layers). */
#include "q4_internal.h"
#include "q4_profile.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__)
/* Fused DeltaNet row update: decay + k-dot, then delta-axpy + q-dot, touching
 * each 128-value state row twice instead of four times.  Accumulation order
 * matches q4_dotf() so results are bit-identical to the unfused version. */
static inline float q4_gdn_reduce4(__m256 s0, __m256 s1, __m256 s2, __m256 s3)
{
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    return _mm_cvtss_f32(r);
}

static inline void q4_gdn_row_step(float *row, const float *k, const float *q,
                                   int dk, float decay, float beta, float v,
                                   float *out)
{
    __m256 vd = _mm256_set1_ps(decay);
    __m256 k0 = _mm256_setzero_ps(), k1 = _mm256_setzero_ps();
    __m256 k2 = _mm256_setzero_ps(), k3 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    __m256 q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
    int j = 0;
    float kv, delta;
    __m256 vdelta;
    for (; j + 32 <= dk; j += 32) {
        __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row + j + 0), vd);
        __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(row + j + 8), vd);
        __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(row + j + 16), vd);
        __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(row + j + 24), vd);
        _mm256_storeu_ps(row + j + 0, r0);
        _mm256_storeu_ps(row + j + 8, r1);
        _mm256_storeu_ps(row + j + 16, r2);
        _mm256_storeu_ps(row + j + 24, r3);
        k0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(k + j + 0), k0);
        k1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(k + j + 8), k1);
        k2 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(k + j + 16), k2);
        k3 = _mm256_fmadd_ps(r3, _mm256_loadu_ps(k + j + 24), k3);
    }
    for (; j + 8 <= dk; j += 8) {
        __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row + j), vd);
        _mm256_storeu_ps(row + j, r0);
        k0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(k + j), k0);
    }
    kv = q4_gdn_reduce4(k0, k1, k2, k3);
    for (; j < dk; j++) {
        row[j] *= decay;
        kv += row[j] * k[j];
    }
    delta = (v - kv) * beta;
    vdelta = _mm256_set1_ps(delta);
    j = 0;
    for (; j + 32 <= dk; j += 32) {
        __m256 r0 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + j + 0), _mm256_loadu_ps(row + j + 0));
        __m256 r1 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + j + 8), _mm256_loadu_ps(row + j + 8));
        __m256 r2 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + j + 16), _mm256_loadu_ps(row + j + 16));
        __m256 r3 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + j + 24), _mm256_loadu_ps(row + j + 24));
        _mm256_storeu_ps(row + j + 0, r0);
        _mm256_storeu_ps(row + j + 8, r1);
        _mm256_storeu_ps(row + j + 16, r2);
        _mm256_storeu_ps(row + j + 24, r3);
        q0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(q + j + 0), q0);
        q1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(q + j + 8), q1);
        q2 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(q + j + 16), q2);
        q3 = _mm256_fmadd_ps(r3, _mm256_loadu_ps(q + j + 24), q3);
    }
    for (; j + 8 <= dk; j += 8) {
        __m256 r0 = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k + j), _mm256_loadu_ps(row + j));
        _mm256_storeu_ps(row + j, r0);
        q0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(q + j), q0);
    }
    *out = q4_gdn_reduce4(q0, q1, q2, q3);
    for (; j < dk; j++) {
        row[j] += delta * k[j];
        *out += row[j] * q[j];
    }
}
#endif

void q4_gdn_recur(q4_state *s, int l)
{
    const q4_cfg *c = &s->m->cfg;
    const q4_layer *L = &s->m->layers[l];
    q4_gdn_cache *gc = &s->gdn[l];
    int dk = c->gdn_head_dim;
    int nqk = c->gdn_qk_heads;
    int nv = c->gdn_v_heads;
    int qk_dim = 2 * nqk * dk;
    int v_dim = nv * dk;
    int ch = qk_dim + v_dim;
    int clen = c->gdn_conv;
    const float qscale = 1.0f / q4_sqrtf((float)dk);

    /* Shift the causal convolution history once, then run the per-channel
     * convolution+SiLU, q/k L2 normalisation, per-head recurrence and output
     * gate/norm as parallel worksharing loops inside one thread-team region. */
    memmove(gc->conv + ch, gc->conv, (size_t)(clen - 1) * (size_t)ch * sizeof(float));

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int t = 0; t < ch; t++) {
            const float *w = L->conv_w + (size_t)t * (size_t)clen;
            float cur = t < qk_dim ? s->gqk[t] : s->gv[t - qk_dim];
            float acc;
            int i;
            gc->conv[t] = cur;
            acc = w[0] * gc->conv[(size_t)(clen - 1) * (size_t)ch + (size_t)t];
            for (i = 1; i < clen; i++)
                acc += w[i] * gc->conv[(size_t)(clen - 1 - i) * (size_t)ch + (size_t)t];
            cur = q4_silu(acc);
            if (t < qk_dim) s->gqk[t] = cur;
            else s->gv[t - qk_dim] = cur;
        }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int h = 0; h < nqk; h++) {
            float *qv = s->gqk + (size_t)h * (size_t)dk;
            float *kv = s->gqk + (size_t)(qk_dim / 2) + (size_t)h * (size_t)dk;
            float nq = q4_dotf(qv, qv, dk);
            float nk = q4_dotf(kv, kv, dk);
            float iq = qscale / q4_sqrtf(nq + c->rms_eps);
            float ik = 1.0f / q4_sqrtf(nk + c->rms_eps);
            int i;
            for (i = 0; i < dk; i++) { qv[i] *= iq; kv[i] *= ik; }
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int h = 0; h < nv; h++) {
            int qh = h % nqk;
            int ii;
            const float *q = s->gqk + (size_t)qh * (size_t)dk;
            const float *k = s->gqk + (size_t)(nqk * dk) + (size_t)qh * (size_t)dk;
            const float *v = s->gv + (size_t)h * (size_t)dk;
            float *S = gc->S + (size_t)h * (size_t)dk * (size_t)dk;
            float *out = s->gout + (size_t)h * (size_t)dk;
            float decay, beta, a_in;

            a_in = s->ga[h];
            if (L->dt_bias) a_in += L->dt_bias[h];
            decay = q4_expf(L->alog[h] * q4_softplus(a_in));
            beta = q4_sigmoid(s->gb[h]);

#if defined(__AVX2__)
            if ((dk & 31) == 0) {
                for (ii = 0; ii < dk; ii++)
                    q4_gdn_row_step(S + (size_t)ii * (size_t)dk, k, q, dk,
                                    decay, beta, v[ii], &out[ii]);
            } else
#endif
            {
            for (ii = 0; ii < dk * dk; ii++) S[ii] *= decay;
            for (ii = 0; ii < dk; ii++) {
                float kv = q4_dotf(S + (size_t)ii * (size_t)dk, k, dk);
                float delta = (v[ii] - kv) * beta;
                q4_vec_axpy(S + (size_t)ii * (size_t)dk, delta, k, dk);
                out[ii] = q4_dotf(S + (size_t)ii * (size_t)dk, q, dk);
            }
            }
        }

        if (L->gdn_norm) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int h = 0; h < nv; h++) {
                float *o = s->gout + (size_t)h * (size_t)dk;
                const float *z = s->gz + (size_t)h * (size_t)dk;
                float ss = q4_dotf(o, o, dk);
                float inv = 1.0f / q4_sqrtf(ss / (float)dk + c->rms_eps);
                int i;
                for (i = 0; i < dk; i++)
                    o[i] = o[i] * inv * L->gdn_norm[i] * q4_sigmoid(z[i]);
            }
        } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 0; i < v_dim; i++)
                s->gout[i] *= q4_silu(s->gz[i]);
        }
    }
}

void q4_gdn_forward(q4_state *s, int l)
{
    const q4_layer *L = &s->m->layers[l];
    q4_matvec_job jobs[5] = {
        { s->gqk, &L->qk, s->xn },
        { s->gv, &L->v, s->xn },
        { s->ga, &L->a, s->xn },
        { s->gb, &L->b, s->xn },
        { s->gz, &L->z, s->xn },
    };
    { Q4P_T0(); q4_matvec_bundle(jobs, 5); Q4P_ADD(Q4P_GDN_BUNDLE); }
    { Q4P_T0(); q4_gdn_recur(s, l); Q4P_ADD(Q4P_GDN_RECUR); }
    { Q4P_T0(); q4_matvec(s->proj, &L->out, s->gout); Q4P_ADD(Q4P_GDN_OUT); }
}

/* Batched prefill recurrence: the convolution/normalisation pass is causal
 * over tokens, then the 32 value heads advance independently over the whole
 * token chunk and are parallelised across threads. */
void q4_gdn_recur_batch(q4_state *s, int l, int n_tok)
{
    const q4_cfg *c = &s->m->cfg;
    const q4_layer *L = &s->m->layers[l];
    q4_gdn_cache *gc = &s->gdn[l];
    int dk = c->gdn_head_dim;
    int nqk = c->gdn_qk_heads;
    int nv = c->gdn_v_heads;
    int qk_dim = 2 * nqk * dk;
    int v_dim = nv * dk;
    int ch = qk_dim + v_dim;
    int clen = c->gdn_conv;
    int t, h, i;
    const float qscale = 1.0f / q4_sqrtf((float)dk);

    /* Channels are independent across the chunk. Process blocks of channels
     * in parallel, keeping each block's short history local; token-inner over
     * a contiguous channel block keeps the b_gqk/b_gv accesses sequential. */
    if (clen <= 32) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int cb = 0; cb < ch; cb += 64) {
            float hist[64][32];
            int bn = ch - cb < 64 ? ch - cb : 64;
            int k, j;
            for (j = 0; j < bn; j++)
                for (k = 0; k < clen - 1; k++)
                    hist[j][k] = gc->conv[(size_t)k * (size_t)ch + (size_t)(cb + j)];
            for (t = 0; t < n_tok; t++) {
                for (j = 0; j < bn; j++) {
                    int ci = cb + j;
                    const float *w = L->conv_w + (size_t)ci * (size_t)clen;
                    float cur = ci < qk_dim
                        ? s->b_gqk[(size_t)t * (size_t)qk_dim + (size_t)ci]
                        : s->b_gv[(size_t)t * (size_t)v_dim + (size_t)(ci - qk_dim)];
                    float acc = w[clen - 1] * cur;
                    for (k = 0; k < clen - 1; k++)
                        acc += w[k] * hist[j][clen - 2 - k];
                    acc = q4_silu(acc);
                    if (ci < qk_dim)
                        s->b_gqk[(size_t)t * (size_t)qk_dim + (size_t)ci] = acc;
                    else
                        s->b_gv[(size_t)t * (size_t)v_dim + (size_t)(ci - qk_dim)] = acc;
                    for (k = clen - 2; k > 0; k--) hist[j][k] = hist[j][k - 1];
                    if (clen > 1) hist[j][0] = cur;
                }
            }
            for (j = 0; j < bn; j++)
                for (k = 0; k < clen - 1; k++)
                    gc->conv[(size_t)k * (size_t)ch + (size_t)(cb + j)] = hist[j][k];
        }
    } else {
        for (t = 0; t < n_tok; t++) {
            const float *gqk = s->b_gqk + (size_t)t * qk_dim;
            const float *gv = s->b_gv + (size_t)t * v_dim;
            float *comb = s->comb;
            memcpy(comb, gqk, (size_t)qk_dim * 4);
            memcpy(comb + qk_dim, gv, (size_t)v_dim * 4);
            memmove(gc->conv + ch, gc->conv,
                    (size_t)(clen - 1) * (size_t)ch * sizeof(float));
            memcpy(gc->conv, comb, (size_t)ch * sizeof(float));
            for (i = 0; i < ch; i++) {
                float acc = 0.0f;
                const float *w = L->conv_w + (size_t)i * (size_t)clen;
                int j;
                for (j = 0; j < clen; j++)
                    acc += w[j] * gc->conv[(size_t)(clen - 1 - j) * (size_t)ch + (size_t)i];
                comb[i] = q4_silu(acc);
            }
            memcpy(s->b_gqk + (size_t)t * qk_dim, comb, (size_t)qk_dim * 4);
            memcpy(s->b_gv + (size_t)t * v_dim, comb + qk_dim, (size_t)v_dim * 4);
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (t = 0; t < n_tok; t++) {
        for (h = 0; h < nqk; h++) {
            float *qv = s->b_gqk + (size_t)t * qk_dim + (size_t)h * dk;
            float *kv = s->b_gqk + (size_t)t * qk_dim + (size_t)(nqk * dk)
                      + (size_t)h * dk;
            float nq = q4_dotf(qv, qv, dk);
            float nk = q4_dotf(kv, kv, dk);
            float iq = qscale / q4_sqrtf(nq + c->rms_eps);
            float ik = 1.0f / q4_sqrtf(nk + c->rms_eps);
            int ii;
            for (ii = 0; ii < dk; ii++) { qv[ii] *= iq; kv[ii] *= ik; }
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (h = 0; h < nv; h++) {
        int qh = h % nqk;
        int tt, ii;
        float *S = gc->S + (size_t)h * (size_t)dk * (size_t)dk;
        for (tt = 0; tt < n_tok; tt++) {
            const float *q = s->b_gqk + (size_t)tt * qk_dim + (size_t)qh * dk;
            const float *k = s->b_gqk + (size_t)tt * qk_dim + (size_t)nqk * dk
                           + (size_t)qh * dk;
            const float *v = s->b_gv + (size_t)tt * v_dim + (size_t)h * dk;
            const float *z = s->b_gz + (size_t)tt * v_dim + (size_t)h * dk;
            float *out = s->b_gout + (size_t)tt * v_dim + (size_t)h * dk;
            float a_in = s->b_ga[(size_t)tt * nv + h];
            float decay, beta;
            if (L->dt_bias) a_in += L->dt_bias[h];
            decay = q4_expf(L->alog[h] * q4_softplus(a_in));
            beta = q4_sigmoid(s->b_gb[(size_t)tt * nv + h]);
#if defined(__AVX2__)
            if ((dk & 31) == 0) {
                for (ii = 0; ii < dk; ii++)
                    q4_gdn_row_step(S + (size_t)ii * (size_t)dk, k, q, dk,
                                    decay, beta, v[ii], &out[ii]);
            } else
#endif
            {
                for (ii = 0; ii < dk * dk; ii++) S[ii] *= decay;
                for (ii = 0; ii < dk; ii++) {
                    float kv_ = q4_dotf(S + (size_t)ii * dk, k, dk);
                    float delta = (v[ii] - kv_) * beta;
                    q4_vec_axpy(S + (size_t)ii * dk, delta, k, dk);
                    out[ii] = q4_dotf(S + (size_t)ii * dk, q, dk);
                }
            }
            if (L->gdn_norm) {
                float ss = q4_dotf(out, out, dk);
                float inv = 1.0f / q4_sqrtf(ss / (float)dk + c->rms_eps);
                for (ii = 0; ii < dk; ii++)
                    out[ii] = out[ii] * inv * L->gdn_norm[ii] * q4_sigmoid(z[ii]);
            } else {
                for (ii = 0; ii < dk; ii++) out[ii] *= q4_silu(z[ii]);
            }
        }
    }
}
