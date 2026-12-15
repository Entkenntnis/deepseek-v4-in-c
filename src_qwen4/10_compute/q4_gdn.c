/* SPDX-License-Identifier: Apache-2.0 */
/* q4_gdn.c - Gated DeltaNet recurrence (30 of the 40 layers). */
#include "q4_internal.h"
#include "q4_profile.h"

#include <math.h>
#include <string.h>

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
    int h, i, t;

    memcpy(s->comb, s->gqk, (size_t)qk_dim * 4);
    memcpy(s->comb + qk_dim, s->gv, (size_t)v_dim * 4);

    memmove(gc->conv + ch, gc->conv, (size_t)(clen - 1) * (size_t)ch * sizeof(float));
    memcpy(gc->conv, s->comb, (size_t)ch * sizeof(float));
    for (t = 0; t < ch; t++) {
        float acc = 0.0f;
        const float *w = L->conv_w + (size_t)t * (size_t)clen;
        for (i = 0; i < clen; i++)
            acc += w[i] * gc->conv[(size_t)(clen - 1 - i) * (size_t)ch + (size_t)t];
        s->comb[t] = acc;
    }
    for (i = 0; i < ch; i++) s->comb[i] = q4_silu(s->comb[i]);
    memcpy(s->gqk, s->comb, (size_t)qk_dim * 4);
    memcpy(s->gv, s->comb + qk_dim, (size_t)v_dim * 4);

    {
        const float qscale = 1.0f / q4_sqrtf((float)dk);
        for (h = 0; h < nqk; h++) {
            float *qv = s->gqk + (size_t)h * (size_t)dk;
            float *kv = s->gqk + (size_t)(qk_dim / 2) + (size_t)h * (size_t)dk;
            float nq = q4_dotf(qv, qv, dk);
            float nk = q4_dotf(kv, kv, dk);
            float iq = qscale / q4_sqrtf(nq + c->rms_eps);
            float ik = 1.0f / q4_sqrtf(nk + c->rms_eps);
            for (i = 0; i < dk; i++) { qv[i] *= iq; kv[i] *= ik; }
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (h = 0; h < nv; h++) {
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

        for (ii = 0; ii < dk * dk; ii++) S[ii] *= decay;
        for (ii = 0; ii < dk; ii++) {
            float kv = q4_dotf(S + (size_t)ii * (size_t)dk, k, dk);
            float delta = (v[ii] - kv) * beta;
            q4_vec_axpy(S + (size_t)ii * (size_t)dk, delta, k, dk);
            out[ii] = q4_dotf(S + (size_t)ii * (size_t)dk, q, dk);
        }
    }

    if (L->gdn_norm) {
        for (h = 0; h < nv; h++) {
            float *o = s->gout + (size_t)h * (size_t)dk;
            const float *z = s->gz + (size_t)h * (size_t)dk;
            float ss = q4_dotf(o, o, dk);
            float inv = 1.0f / q4_sqrtf(ss / (float)dk + c->rms_eps);
            for (i = 0; i < dk; i++)
                o[i] = o[i] * inv * L->gdn_norm[i] * q4_sigmoid(z[i]);
        }
    } else {
        for (i = 0; i < v_dim; i++) s->gout[i] *= q4_silu(s->gz[i]);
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

        for (h = 0; h < nqk; h++) {
            float *qv = s->b_gqk + (size_t)t * qk_dim + (size_t)h * dk;
            float *kv = s->b_gqk + (size_t)t * qk_dim + (size_t)(nqk * dk)
                      + (size_t)h * dk;
            float nq = q4_dotf(qv, qv, dk);
            float nk = q4_dotf(kv, kv, dk);
            float iq = qscale / q4_sqrtf(nq + c->rms_eps);
            float ik = 1.0f / q4_sqrtf(nk + c->rms_eps);
            for (i = 0; i < dk; i++) { qv[i] *= iq; kv[i] *= ik; }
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
            for (ii = 0; ii < dk * dk; ii++) S[ii] *= decay;
            for (ii = 0; ii < dk; ii++) {
                float kv_ = q4_dotf(S + (size_t)ii * dk, k, dk);
                float delta = (v[ii] - kv_) * beta;
                q4_vec_axpy(S + (size_t)ii * dk, delta, k, dk);
                out[ii] = q4_dotf(S + (size_t)ii * dk, q, dk);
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
