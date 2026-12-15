/* SPDX-License-Identifier: Apache-2.0 */
/* q4_ple.c - per-layer n-gram embedding branch (layer 1). */
#include "q4_internal.h"

#include <string.h>

void q4_ple_emb_token(q4_state *s, int l, int pos, int prev_eos, float *dst)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    int ngram = c->ple_ngram > 1 ? c->ple_ngram : 3;
    int per = c->ple_per;
    int n, j, h;
    (void)l;

    memset(dst, 0, (size_t)c->ple_nheads * (size_t)c->ple_head_dim * 4);
    for (n = 2; n <= ngram; n++) {
        int64_t mixed = 0;
        for (j = 0; j < n; j++) {
            int src = pos - j;
            uint32_t tok = (src < 0 || (j > 0 && src <= prev_eos))
                         ? (uint32_t)c->token_eos : (uint32_t)s->hist[src];
            uint64_t h64 = (uint64_t)tok * m->ple_mult[j];
            if (j == 0) mixed = (int64_t)h64;
            else mixed ^= (int64_t)h64;
        }
        for (h = 0; h < per; h++) {
            int hi = (n - 2) * per + h;
            uint64_t sz = m->ple_size[hi];
            int64_t r, row;
            if (!sz) continue;
            r = mixed % (int64_t)sz;
            if (r < 0) r += (int64_t)sz;
            row = (int64_t)m->ple_off[hi] + r;
            if (row < 0 || row >= m->ple_table.rows) continue;
            q4_dequant_row(dst + (size_t)hi * (size_t)c->ple_head_dim,
                           m->ple_table.type,
                           m->ple_table.p + (size_t)row * (size_t)q4_row_bytes(m->ple_table.type, m->ple_table.cols),
                           m->ple_table.cols);
        }
    }
}

void q4_ple_post_token(q4_state *s, int l, float *res, const float *pk, const float *pv)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    int nembd = c->n_embd, hc = s->hc, hd = s->hc_dim;
    int ngram = c->ple_ngram > 1 ? c->ple_ngram : 3;
    int st, i, j;

    for (st = 0; st < hc; st++) {
        size_t off = (size_t)st * (size_t)nembd;
        float dot, g, mag;
        q4_rmsnorm(s->ple_n + off, pk + off, L->ple_norm_key + off, nembd, c->rms_eps);
        q4_rmsnorm(s->ple_q + off, res + off, L->ple_norm_query + off, nembd, c->rms_eps);
        dot = q4_dotf(s->ple_n + off, s->ple_q + off, nembd) / q4_sqrtf((float)nembd);
        mag = dot < 0 ? -dot : dot;
        if (mag < 1e-6f) mag = 1e-6f;
        g = q4_sqrtf(mag);
        g = q4_sigmoid(dot < 0 ? -g : g);
        for (i = 0; i < nembd; i++) s->ple_g[off + (size_t)i] = g * pv[i];
    }
    for (st = 0; st < hc; st++) {
        size_t off = (size_t)st * (size_t)nembd;
        q4_rmsnorm(s->ple_n + off, s->ple_g + off, L->ple_norm_conv + off, nembd, c->rms_eps);
    }
    memmove(s->ple_hist + hd, s->ple_hist, (size_t)(Q4_PLE_HIST - 1) * (size_t)hd * 4);
    memcpy(s->ple_hist, s->ple_n, (size_t)hd * 4);

    for (i = 0; i < hd; i++) {
        float acc = 0.0f;
        for (j = 0; j < 4; j++)
            acc += L->ple_conv1d[(size_t)i * 4 + (size_t)(3 - j)] *
                   s->ple_hist[(size_t)(j * ngram) * (size_t)hd + (size_t)i];
        res[i] += s->ple_g[i] + q4_silu(acc);
    }
}

void q4_ple_apply(q4_state *s, int l)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    int hc = s->hc;
    int per = c->ple_per;
    int t = s->pos, i, prev_eos = -1;

    if (!m->ple_table.p || !L->ple_key.p || per <= 0 || hc <= 0) return;

    for (i = 0; i < t; i++) if ((uint32_t)s->hist[i] == (uint32_t)m->cfg.token_eos) prev_eos = i;

    q4_ple_emb_token(s, l, t, prev_eos, s->ple_emb);
    q4_matvec(s->ple_k, &L->ple_key, s->ple_emb);
    q4_matvec(s->ple_v, &L->ple_value, s->ple_emb);
    q4_ple_post_token(s, l, s->res, s->ple_k, s->ple_v);
}
