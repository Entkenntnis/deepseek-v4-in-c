/* SPDX-License-Identifier: Apache-2.0 */
/* q4_prefill.c - layer-major chunked prefill for up to prefill_batch tokens. */
#include "q4_internal.h"

#include <string.h>

static void hc_mix_batch(q4_state *s, const q4_hc *h, const float *resb, int n_tok,
                         float *mixed, float *inject)
{
    const q4_cfg *c = &s->m->cfg;
    int nembd = c->n_embd, hc = s->hc, hc_dim = s->hc_dim;
    int rank = h->up.cols;
    int lo_stride = rank + hc;
    float inv = 1.0f / (float)hc;
    int t, sc, i;

    for (t = 0; t < n_tok; t++) {
        const float *res = resb + (size_t)t * hc_dim;
        float *xn = s->b_xn_hc + (size_t)t * hc_dim;
        for (sc = 0; sc < hc; sc++)
            q4_rmsnorm(xn + (size_t)sc * nembd, res + (size_t)sc * nembd,
                       h->norm + (size_t)sc * nembd, nembd, c->rms_eps);
    }
    q4_matmul_batch_ex(s->b_hc_lo, &h->down, s->b_xn_hc, n_tok, 0,
                       h->down.rows, hc_dim);
    for (t = 0; t < n_tok; t++) {
        float *lo = s->b_hc_lo + (size_t)t * lo_stride;
        if (inject) {
            for (sc = 0; sc < hc; sc++)
                inject[(size_t)t * hc + sc] = 2.0f * q4_sigmoid(lo[rank + sc] * inv);
        }
        for (i = 0; i < rank; i++) lo[i] = q4_silu(lo[i] * inv);
    }
    q4_matmul_batch_ex(s->b_hc_gate, &h->up, s->b_hc_lo, n_tok, 0,
                       h->up.rows, lo_stride);
    for (t = 0; t < n_tok; t++) {
        float *out = mixed + (size_t)t * nembd;
        const float *xn = s->b_xn_hc + (size_t)t * hc_dim;
        const float *gate = s->b_hc_gate + (size_t)t * hc_dim;
        memset(out, 0, (size_t)nembd * sizeof(float));
        for (sc = 0; sc < hc; sc++) {
            const float *g = gate + (size_t)sc * nembd;
            const float *x = xn + (size_t)sc * nembd;
            for (i = 0; i < nembd; i++)
                out[i] += x[i] * q4_sigmoid(g[i]);
        }
        for (i = 0; i < nembd; i++) out[i] *= inv;
    }
}

static void hc_combine_batch(q4_state *s, float *resb, const float *delta,
                             const float *inject, int n_tok)
{
    int nembd = s->m->cfg.n_embd, hc = s->hc, hc_dim = s->hc_dim;
    int t, sc;
    for (t = 0; t < n_tok; t++) {
        float *res = resb + (size_t)t * hc_dim;
        const float *d = delta + (size_t)t * nembd;
        for (sc = 0; sc < hc; sc++) {
            float w = inject ? inject[(size_t)t * hc + sc] : 1.0f;
            q4_vec_axpy(res + (size_t)sc * nembd, w, d, nembd);
        }
    }
}

static void ple_batch(q4_state *s, int l, int n_tok, int pos0)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    int nembd = c->n_embd, hc = s->hc, hc_dim = s->hc_dim;
    int per = c->ple_per;
    int ple_dim = c->ple_nheads * c->ple_head_dim;
    int t, i, prev_eos = -1;

    if (!m->ple_table.p || !L->ple_key.p || per <= 0 || hc <= 0) return;

    for (i = 0; i < pos0; i++)
        if ((uint32_t)s->hist[i] == (uint32_t)m->cfg.token_eos) prev_eos = i;

    for (t = 0; t < n_tok; t++) {
        int pos = pos0 + t;
        q4_ple_emb_token(s, l, pos, prev_eos,
                         s->b_ple_emb + (size_t)t * ple_dim);
        if ((uint32_t)s->hist[pos] == (uint32_t)m->cfg.token_eos) prev_eos = pos;
    }
    q4_matmul_batch(s->b_ple_k, &L->ple_key, s->b_ple_emb, n_tok);
    q4_matmul_batch(s->b_ple_v, &L->ple_value, s->b_ple_emb, n_tok);
    for (t = 0; t < n_tok; t++)
        q4_ple_post_token(s, l, s->b_res + (size_t)t * hc_dim,
                          s->b_ple_k + (size_t)t * hc_dim,
                          s->b_ple_v + (size_t)t * nembd);
}

static void gdn_batch(q4_state *s, int l, int n_tok)
{
    const q4_layer *L = &s->m->layers[l];

    q4_matmul_batch(s->b_gqk, &L->qk, s->b_xn, n_tok);
    q4_matmul_batch(s->b_gv, &L->v, s->b_xn, n_tok);
    q4_matmul_batch(s->b_gz, &L->z, s->b_xn, n_tok);
    q4_matmul_batch(s->b_ga, &L->a, s->b_xn, n_tok);
    q4_matmul_batch(s->b_gb, &L->b, s->b_xn, n_tok);
    q4_gdn_recur_batch(s, l, n_tok);
    q4_matmul_batch(s->b_proj, &L->out, s->b_gout, n_tok);
}

static void sa_batch(q4_state *s, int l, int n_tok, int pos0)
{
    const q4_layer *L = &s->m->layers[l];
    const q4_cfg *c = &s->m->cfg;
    int hd = c->head_dim;
    int sq_dim = c->q_heads * hd;
    int kvd = c->kv_heads * hd;
    int sqg_stride = 2 * sq_dim;
    int idx_q_dim = c->idx_heads * c->idx_head_dim;
    int idx_k_dim = c->idx_head_dim;
    int t, h;

    q4_matmul_batch(s->b_sqg, &L->wq, s->b_xn, n_tok);
    q4_matmul_batch(s->b_sk, &L->wk, s->b_xn, n_tok);
    q4_matmul_batch(s->b_sv, &L->wv, s->b_xn, n_tok);
    q4_matmul_batch(s->b_sidx_q, &L->idx_q, s->b_xn, n_tok);
    q4_matmul_batch(s->b_sidx_k, &L->idx_k, s->b_xn, n_tok);
    for (t = 0; t < n_tok; t++) {
        const float *sqg = s->b_sqg + (size_t)t * sqg_stride;
        for (h = 0; h < c->q_heads; h++) {
            memcpy(s->sq + (size_t)h * hd, sqg + (size_t)h * 2 * hd, (size_t)hd * 4);
            memcpy(s->sgate + (size_t)h * hd,
                   sqg + (size_t)h * 2 * hd + hd, (size_t)hd * 4);
        }
        memcpy(s->skv, s->b_sk + (size_t)t * kvd, (size_t)kvd * 4);
        memcpy(s->skv + kvd, s->b_sv + (size_t)t * kvd, (size_t)kvd * 4);
        memcpy(s->sidx_q, s->b_sidx_q + (size_t)t * idx_q_dim, (size_t)idx_q_dim * 4);
        memcpy(s->sidx_k, s->b_sidx_k + (size_t)t * idx_k_dim, (size_t)idx_k_dim * 4);
        q4_sa_attend(s, l, pos0 + t);
        memcpy(s->b_so + (size_t)t * sq_dim, s->so, (size_t)sq_dim * 4);
    }
    q4_matmul_batch(s->b_proj, &L->wo, s->b_so, n_tok);
}

static void moe_batch(q4_state *s, int l, int n_tok)
{
    const q4_cfg *c = &s->m->cfg;
    const q4_layer *L = &s->m->layers[l];
    int ne = c->n_expert, k = c->expert_used, ff = c->moe_ff, nembd = c->n_embd;
    int *offsets = s->b_counts;
    int *cursor = s->b_counts + ne + 1;
    int t, i, j, e;

    if (k > 32) k = 32;
    q4_matmul_batch(s->b_router, &L->router, s->b_xn, n_tok);
    for (t = 0; t < n_tok; t++) {
        float *r = s->b_router + (size_t)t * ne;
        float mx = -1e30f, sum = 0.0f, tot = 0.0f;
        int *te = s->b_top_e + (size_t)t * k;
        float *tw = s->b_top_w + (size_t)t * k;
        for (i = 0; i < ne; i++) if (r[i] > mx) mx = r[i];
        for (i = 0; i < ne; i++) { r[i] = q4_expf(r[i] - mx); sum += r[i]; }
        if (sum <= 0.0f) sum = 1.0f;
        for (i = 0; i < ne; i++) r[i] /= sum;
        for (i = 0; i < k; i++) { tw[i] = -1.0f; te[i] = ne > 0 ? i % ne : 0; }
        for (e = 0; e < ne; e++) {
            float p = r[e];
            int worst = 0;
            for (i = 1; i < k; i++) if (tw[i] < tw[worst]) worst = i;
            if (p > tw[worst]) { tw[worst] = p; te[worst] = e; }
        }
        for (i = 0; i < k; i++) tot += tw[i];
        if (tot <= 0.0f) tot = 1.0f;
        for (i = 0; i < k; i++) tw[i] /= tot;
    }

    /* Shared expert. */
    q4_matmul_batch(s->b_sh_gate, &L->sh_gate, s->b_xn, n_tok);
    q4_matmul_batch(s->b_sh_up, &L->sh_up, s->b_xn, n_tok);
    for (t = 0; t < n_tok; t++) {
        float *g = s->b_sh_gate + (size_t)t * ff;
        const float *u = s->b_sh_up + (size_t)t * ff;
        for (j = 0; j < ff; j++) g[j] = q4_silu(g[j]) * u[j];
    }
    q4_matmul_batch(s->b_moe_out, &L->sh_down, s->b_sh_gate, n_tok);
    if (L->sh_gate_inp) {
        for (t = 0; t < n_tok; t++) {
            const float *xn = s->b_xn + (size_t)t * nembd;
            float *o = s->b_moe_out + (size_t)t * nembd;
            float g = 0.0f;
            for (j = 0; j < nembd; j++) g += xn[j] * L->sh_gate_inp[j];
            g = q4_sigmoid(g);
            for (j = 0; j < nembd; j++) o[j] *= g;
        }
    }

    /* Group routed assignments by expert. */
    for (e = 0; e < ne; e++) offsets[e] = 0;
    for (t = 0; t < n_tok; t++) {
        const int *te = s->b_top_e + (size_t)t * k;
        for (i = 0; i < k; i++) {
            int ex = te[i];
            if (ex < 0 || ex >= ne) ex = 0;
            offsets[ex]++;
        }
    }
    {
        int acc = 0;
        for (e = 0; e < ne; e++) {
            int cnt = offsets[e];
            offsets[e] = acc;
            cursor[e] = acc;
            acc += cnt;
        }
        offsets[ne] = acc;
    }
    for (t = 0; t < n_tok; t++) {
        const int *te = s->b_top_e + (size_t)t * k;
        const float *tw = s->b_top_w + (size_t)t * k;
        for (i = 0; i < k; i++) {
            int ex = te[i];
            if (ex < 0 || ex >= ne) ex = 0;
            int pos = cursor[ex]++;
            s->b_ass_tok[pos] = t;
            s->b_ass_w[pos] = tw[i];
        }
    }
    {
        int total = offsets[ne];
#ifdef _OPENMP
#pragma omp parallel for schedule(guided,1)
#endif
        for (e = 0; e < ne; e++) {
            int start = offsets[e], cnt = offsets[e + 1] - start;
            float *ex = s->b_exp_x + (size_t)start * (size_t)nembd;
            float *eg = s->b_exp_g + (size_t)start * (size_t)ff;
            float *eu = s->b_exp_u + (size_t)start * (size_t)ff;
            float *ed = s->b_exp_d + (size_t)start * (size_t)nembd;
            int ci, cj;
            if (cnt <= 0) continue;
            for (ci = 0; ci < cnt; ci++) {
                int tok = s->b_ass_tok[start + ci];
                memcpy(ex + (size_t)ci * nembd,
                       s->b_xn + (size_t)tok * nembd, (size_t)nembd * 4);
            }
            q4_matmul_batch_ex_serial(eg, &L->e_gate, ex, cnt,
                                      e * ff, ff, nembd);
            q4_matmul_batch_ex_serial(eu, &L->e_up, ex, cnt,
                                      e * ff, ff, nembd);
            for (ci = 0; ci < cnt; ci++) {
                float *g = eg + (size_t)ci * ff;
                const float *u = eu + (size_t)ci * ff;
                for (cj = 0; cj < ff; cj++) g[cj] = q4_silu(g[cj]) * u[cj];
            }
            q4_matmul_batch_ex_serial(ed, &L->e_down, eg, cnt,
                                      e * nembd, nembd, ff);
        }
        for (i = 0; i < total; i++) {
            int tok = s->b_ass_tok[i];
            float w = s->b_ass_w[i];
            float *out = s->b_moe_out + (size_t)tok * nembd;
            const float *d = s->b_exp_d + (size_t)i * nembd;
            for (j = 0; j < nembd; j++) out[j] += w * d[j];
        }
    }
}

int q4_prefill_chunk(q4_state *s, const int *tokens, int n_tok, int want_logits)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    int nembd = c->n_embd, hc = s->hc, hc_dim = s->hc_dim;
    int pos0, t, l, i;

    if (!s || n_tok <= 0) return 0;
    if (!tokens) return -2;
    if (s->pos + n_tok > s->ctx) return -1;
    if (s->batch_cap <= 0 || n_tok > s->batch_cap) return -3;
    for (t = 0; t < n_tok; t++)
        if (tokens[t] < 0 || tokens[t] >= c->vocab) return -2;

    pos0 = s->pos;
    for (t = 0; t < n_tok; t++) s->hist[pos0 + t] = tokens[t];

    for (t = 0; t < n_tok; t++) {
        float *res = s->b_res + (size_t)t * hc_dim;
        int tok = tokens[t];
        q4_dequant_row(res, m->tok_embd.type,
                       m->tok_embd.p + (size_t)tok * (size_t)q4_row_bytes(m->tok_embd.type, m->tok_embd.cols),
                       nembd);
        for (i = 1; i < hc; i++)
            memcpy(res + (size_t)i * nembd, res, (size_t)nembd * 4);
    }

    for (l = 0; l < c->n_layer; l++) {
        const q4_layer *L = &m->layers[l];
        if (l == c->ple_layer) ple_batch(s, l, n_tok, pos0);

        hc_mix_batch(s, &L->hc_attn, s->b_res, n_tok, s->b_xn, s->b_inject);
        if (L->is_linear) gdn_batch(s, l, n_tok);
        else sa_batch(s, l, n_tok, pos0);
        hc_combine_batch(s, s->b_res, s->b_proj, s->b_inject, n_tok);

        hc_mix_batch(s, &L->hc_ffn, s->b_res, n_tok, s->b_xn, s->b_inject);
        moe_batch(s, l, n_tok);
        hc_combine_batch(s, s->b_res, s->b_moe_out, s->b_inject, n_tok);
    }

    s->pos = pos0 + n_tok;
    if (want_logits) {
        memcpy(s->res, s->b_res + (size_t)(n_tok - 1) * hc_dim,
               (size_t)hc_dim * 4);
        q4_hc_mix(s->xn, NULL, s->res, &m->hc_head, nembd, hc, c->rms_eps,
                  s->hc_scratch);
        q4_matvec(s->logits, &m->lm_head, s->xn);
    }
    return 0;
}
