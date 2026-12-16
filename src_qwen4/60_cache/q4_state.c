/* SPDX-License-Identifier: Apache-2.0 */
/* q4_state.c - KV cache, GDN recurrence state and scratch buffers. */
#include "q4.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void *xzalloc(size_t n, size_t sz)
{
    return calloc(n ? n : 1, sz);
}

q4_state *q4_state_new(const q4_model *m, int ctx, int threads, int prefill_batch,
                       char *err, size_t errlen)
{
    const q4_cfg *c = &m->cfg;
    q4_state *s;
    int l, gqk_dim, gv_dim, sq_dim, kv_dim, idx_q_dim, idx_k_dim, hc_dim, nblk, block;
    int B = 0, ple_dim, ff, ne, topk, lo_dim;
    size_t hc_scratch;

    s = (q4_state *)calloc(1, sizeof(*s));
    if (!s) { snprintf(err, errlen, "out of memory"); return NULL; }
    s->m = m; s->ctx = ctx; s->pos = 0; s->n_threads = threads > 0 ? threads : 1;
    s->prefill_batch = prefill_batch > 0 ? prefill_batch : 1024;
    if (s->prefill_batch > ctx) s->prefill_batch = ctx > 1 ? ctx : 1;
    s->batch_cap = s->prefill_batch > 1 ? s->prefill_batch : 0;
    B = s->batch_cap;
    s->hc = c->hc; s->hc_dim = c->hc * c->n_embd; hc_dim = s->hc_dim;

    gqk_dim = 2 * c->gdn_qk_heads * c->gdn_head_dim;
    gv_dim = c->gdn_v_heads * c->gdn_head_dim;
    sq_dim = c->q_heads * c->head_dim;
    kv_dim = c->kv_heads * c->head_dim;
    idx_q_dim = c->idx_heads * c->idx_head_dim;
    idx_k_dim = c->idx_head_dim;
    block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    nblk = ctx / block + 2;

    s->gdn = (q4_gdn_cache *)xzalloc((size_t)c->n_layer, sizeof(q4_gdn_cache));
    s->sa = (q4_sa_cache *)xzalloc((size_t)c->n_layer, sizeof(q4_sa_cache));
    s->hist = (int *)xzalloc((size_t)ctx, sizeof(int));
    s->x = (float *)xzalloc((size_t)c->n_embd, 4);
    s->xn = (float *)xzalloc((size_t)c->n_embd, 4);
    s->proj = (float *)xzalloc((size_t)c->n_embd, 4);
    s->moe_out = (float *)xzalloc((size_t)c->n_embd, 4);
    s->logits = (float *)xzalloc((size_t)m->lm_head.rows, 4);
    s->router = (float *)xzalloc((size_t)c->n_expert, 4);
    s->gate = (float *)xzalloc((size_t)(c->moe_ff > c->n_embd ? c->moe_ff : c->n_embd), 4);
    s->up = (float *)xzalloc((size_t)(c->moe_ff > c->n_embd ? c->moe_ff : c->n_embd), 4);
    s->gqk = (float *)xzalloc((size_t)gqk_dim, 4);
    s->gv = (float *)xzalloc((size_t)gv_dim, 4);
    s->gz = (float *)xzalloc((size_t)gv_dim, 4);
    s->gout = (float *)xzalloc((size_t)gv_dim, 4);
    s->comb = (float *)xzalloc((size_t)(gqk_dim + gv_dim), 4);
    s->ga = (float *)xzalloc((size_t)c->gdn_v_heads, 4);
    s->gb = (float *)xzalloc((size_t)c->gdn_v_heads, 4);
    s->sqg = (float *)xzalloc((size_t)sq_dim * 2, 4);
    s->sgate = (float *)xzalloc((size_t)sq_dim, 4);
    s->sq = (float *)xzalloc((size_t)sq_dim, 4);
    s->skv = (float *)xzalloc((size_t)2 * kv_dim, 4);
    s->so = (float *)xzalloc((size_t)sq_dim, 4);
    s->sidx_q = (float *)xzalloc((size_t)idx_q_dim, 4);
    s->sidx_k = (float *)xzalloc((size_t)idx_k_dim, 4);
    s->idx_pool = (float *)xzalloc((size_t)idx_k_dim, 4);

    s->res = (float *)xzalloc((size_t)hc_dim, 4);
    s->inject = (float *)xzalloc((size_t)c->hc, 4);
    q4_hc_scratch_size(c->n_embd, c->hc, c->hc_rank, &hc_scratch);
    s->hc_scratch = (float *)xzalloc(hc_scratch, 4);

    s->nsel_cap = c->sparse_budget + block + 8;
    s->scores_h = (float *)xzalloc((size_t)s->nsel_cap * (size_t)c->q_heads, 4);
    s->sa_heap = (uint64_t *)xzalloc((size_t)(c->sparse_budget / block + 8),
                                     sizeof(uint64_t));
    s->sel = (int *)xzalloc((size_t)s->nsel_cap, sizeof(int));
    s->selblk = (int *)xzalloc((size_t)(s->nsel_cap / block + 8), sizeof(int));
    s->bscores = (float *)xzalloc((size_t)(ctx / block + 4), 4);
    s->hmx = (float *)xzalloc((size_t)c->q_heads, 4);
    s->hsum = (float *)xzalloc((size_t)c->q_heads, 4);
    s->sa_dgroup = c->q_heads / (c->kv_heads ? c->kv_heads : 1);
    if (s->sa_dgroup < 1) s->sa_dgroup = 1;
    s->sa_dntiles = (ctx + Q4_ATTN_TILE - 1) / Q4_ATTN_TILE;
    s->sa_dntasks = c->kv_heads * s->sa_dntiles;
    s->sa_dpart = (float *)xzalloc((size_t)s->sa_dntasks *
                                   (size_t)s->sa_dgroup * (size_t)c->head_dim, 4);
    s->sa_dm = (float *)xzalloc((size_t)s->sa_dntasks * (size_t)s->sa_dgroup, 4);
    s->sa_dl = (float *)xzalloc((size_t)s->sa_dntasks * (size_t)s->sa_dgroup, 4);
    if (!s->sa_dpart || !s->sa_dm || !s->sa_dl) goto oom;
    s->inv_freq = (float *)xzalloc((size_t)(c->rope_dim / 2 + 1), 4);
    for (int i = 0; i < c->rope_dim / 2; i++)
        s->inv_freq[i] = (float)pow((double)c->rope_theta, -2.0 * (double)i / (double)c->rope_dim);

    if (c->ple_layer >= 0) {
        s->ple_emb = (float *)xzalloc((size_t)c->ple_nheads * (size_t)c->ple_head_dim, 4);
        s->ple_k = (float *)xzalloc((size_t)hc_dim, 4);
        s->ple_n = (float *)xzalloc((size_t)hc_dim, 4);
        s->ple_q = (float *)xzalloc((size_t)hc_dim, 4);
        s->ple_v = (float *)xzalloc((size_t)c->n_embd, 4);
        s->ple_g = (float *)xzalloc((size_t)hc_dim, 4);
        s->ple_hist = (float *)xzalloc((size_t)hc_dim * Q4_PLE_HIST, 4);
    }

    for (l = 0; l < c->n_layer; l++) {
        if (m->layers[l].is_linear) {
            size_t n = (size_t)c->gdn_v_heads * (size_t)c->gdn_head_dim * (size_t)c->gdn_head_dim;
            size_t ch = (size_t)(gqk_dim + gv_dim);
            s->gdn[l].S = (float *)xzalloc(n, 4);
            s->gdn[l].conv = (float *)xzalloc(ch * (size_t)c->gdn_conv, 4);
            if (!s->gdn[l].S || !s->gdn[l].conv) goto oom;
        } else {
            size_t kvd = (size_t)kv_dim;
            s->sa[l].k = (float *)xzalloc((size_t)ctx * kvd, 4);
            s->sa[l].v = (float *)xzalloc((size_t)ctx * kvd, 4);
            s->sa[l].idxk = (float *)xzalloc((size_t)ctx * (size_t)idx_k_dim, 4);
            s->sa[l].idxpool = (float *)xzalloc((size_t)nblk * (size_t)idx_k_dim, 4);
            s->sa[l].idxpool_ok = (uint8_t *)xzalloc((size_t)nblk, 1);
            s->sa[l].idxpool_nblk = nblk;
            if (!s->sa[l].k || !s->sa[l].v || !s->sa[l].idxk ||
                !s->sa[l].idxpool || !s->sa[l].idxpool_ok) goto oom;
        }
    }
    {
        int kcap = c->expert_used > 32 ? 32 : c->expert_used;
        if (kcap < 1) kcap = 1;
        if (c->moe_ff > 0 && c->n_embd > 0) {
            size_t act_stride = (q4_act_scratch_bytes(c->moe_ff) + 63u) & ~(size_t)63u;
            s->d_moe_k = kcap;
            s->d_moe_g = (float *)xzalloc((size_t)kcap * (size_t)c->moe_ff, 4);
            s->d_moe_out = (float *)xzalloc((size_t)kcap * (size_t)c->n_embd, 4);
            s->d_moe_act = (unsigned char *)xzalloc((size_t)kcap, act_stride);
        }
    }
    if (B > 0) {
        ple_dim = c->ple_nheads * c->ple_head_dim;
        ff = c->moe_ff;
        ne = c->n_expert;
        topk = c->expert_used > 32 ? 32 : c->expert_used;
        lo_dim = c->hc_rank + c->hc;
        s->b_res = (float *)xzalloc((size_t)B * (size_t)hc_dim, 4);
        s->b_xn = (float *)xzalloc((size_t)B * (size_t)c->n_embd, 4);
        s->b_inject = (float *)xzalloc((size_t)B * (size_t)c->hc, 4);
        s->b_xn_hc = (float *)xzalloc((size_t)B * (size_t)hc_dim, 4);
        s->b_hc_lo = (float *)xzalloc((size_t)B * (size_t)lo_dim, 4);
        s->b_hc_gate = (float *)xzalloc((size_t)B * (size_t)hc_dim, 4);
        s->b_ple_emb = (float *)xzalloc((size_t)B * (size_t)ple_dim, 4);
        s->b_ple_k = (float *)xzalloc((size_t)B * (size_t)hc_dim, 4);
        s->b_ple_v = (float *)xzalloc((size_t)B * (size_t)c->n_embd, 4);
        s->b_gqk = (float *)xzalloc((size_t)B * (size_t)gqk_dim, 4);
        s->b_gv = (float *)xzalloc((size_t)B * (size_t)gv_dim, 4);
        s->b_gz = (float *)xzalloc((size_t)B * (size_t)gv_dim, 4);
        s->b_ga = (float *)xzalloc((size_t)B * (size_t)c->gdn_v_heads, 4);
        s->b_gb = (float *)xzalloc((size_t)B * (size_t)c->gdn_v_heads, 4);
        s->b_gout = (float *)xzalloc((size_t)B * (size_t)gv_dim, 4);
        s->b_proj = (float *)xzalloc((size_t)B * (size_t)c->n_embd, 4);
        s->b_so = (float *)xzalloc((size_t)B * (size_t)sq_dim, 4);
        s->b_sqg = (float *)xzalloc((size_t)B * (size_t)(2 * sq_dim), 4);
        s->b_sk = (float *)xzalloc((size_t)B * (size_t)kv_dim, 4);
        s->b_sv = (float *)xzalloc((size_t)B * (size_t)kv_dim, 4);
        s->b_sidx_q = (float *)xzalloc((size_t)B * (size_t)idx_q_dim, 4);
        s->b_sidx_k = (float *)xzalloc((size_t)B * (size_t)idx_k_dim, 4);
        s->b_moe_out = (float *)xzalloc((size_t)B * (size_t)c->n_embd, 4);
        s->b_router = (float *)xzalloc((size_t)B * (size_t)ne, 4);
        s->b_sh_gate = (float *)xzalloc((size_t)B * (size_t)ff, 4);
        s->b_sh_up = (float *)xzalloc((size_t)B * (size_t)ff, 4);
        s->b_top_e = (int *)xzalloc((size_t)B * (size_t)topk, sizeof(int));
        s->b_top_w = (float *)xzalloc((size_t)B * (size_t)topk, 4);
        s->b_ass_tok = (int *)xzalloc((size_t)B * (size_t)topk, sizeof(int));
        s->b_ass_w = (float *)xzalloc((size_t)B * (size_t)topk, 4);
        s->b_counts = (int *)xzalloc(2 * ((size_t)ne + 1), sizeof(int));
        {
            size_t assign_cap = (size_t)B * (size_t)topk;
            s->b_exp_x = (float *)xzalloc(assign_cap * (size_t)c->n_embd, 4);
            s->b_exp_g = (float *)xzalloc(assign_cap * (size_t)ff, 4);
            s->b_exp_u = (float *)xzalloc(assign_cap * (size_t)ff, 4);
            s->b_exp_d = (float *)xzalloc(assign_cap * (size_t)c->n_embd, 4);
        }
    }
    if (!s->gdn || !s->sa || !s->hist || !s->x || !s->xn || !s->proj || !s->moe_out ||
        !s->logits || !s->router || !s->gate || !s->up || !s->gqk || !s->gv || !s->gz ||
        !s->gout || !s->comb || !s->ga || !s->gb || !s->sq || !s->skv || !s->so ||
        !s->sqg || !s->sgate || !s->sidx_q || !s->sidx_k || !s->idx_pool || !s->res ||
        !s->inject || !s->hc_scratch || !s->scores_h || !s->sel || !s->selblk ||
        !s->bscores || !s->hmx || !s->hsum || !s->sa_heap || !s->inv_freq) goto oom;
    if (B > 0 && (!s->b_res || !s->b_xn || !s->b_inject || !s->b_xn_hc ||
        !s->b_hc_lo || !s->b_hc_gate || !s->b_ple_emb || !s->b_ple_k ||
        !s->b_ple_v || !s->b_gqk || !s->b_gv || !s->b_gz || !s->b_ga ||
        !s->b_gb || !s->b_gout || !s->b_proj || !s->b_so || !s->b_sqg ||
        !s->b_sk || !s->b_sv || !s->b_sidx_q || !s->b_sidx_k || !s->b_moe_out ||
        !s->b_router || !s->b_sh_gate || !s->b_sh_up || !s->b_top_e ||
        !s->b_top_w || !s->b_ass_tok || !s->b_ass_w || !s->b_counts ||
        !s->b_exp_x || !s->b_exp_g || !s->b_exp_u || !s->b_exp_d)) goto oom;
    if (s->d_moe_k > 0 &&
        (!s->d_moe_g || !s->d_moe_out || !s->d_moe_act)) goto oom;
    if (c->ple_layer >= 0 &&
        (!s->ple_emb || !s->ple_k || !s->ple_n || !s->ple_q || !s->ple_v ||
         !s->ple_g || !s->ple_hist)) goto oom;
    return s;

oom:
    snprintf(err, errlen, "out of memory allocating %d-token state", ctx);
    q4_state_free(s);
    return NULL;
}

void q4_state_free(q4_state *s)
{
    int l;
    if (!s) return;
    for (l = 0; l < s->m->cfg.n_layer; l++) {
        free(s->gdn[l].S); free(s->gdn[l].conv);
        free(s->sa[l].k); free(s->sa[l].v); free(s->sa[l].idxk);
        free(s->sa[l].idxpool); free(s->sa[l].idxpool_ok);
    }
    free(s->gdn); free(s->sa); free(s->hist);
    free(s->x); free(s->xn); free(s->proj); free(s->moe_out); free(s->logits);
    free(s->router); free(s->gate); free(s->up);
    free(s->gqk); free(s->gv); free(s->gz); free(s->gout); free(s->comb);
    free(s->ga); free(s->gb); free(s->sqg); free(s->sgate); free(s->sq);
    free(s->skv); free(s->so); free(s->sidx_q); free(s->sidx_k); free(s->idx_pool);
    free(s->res); free(s->inject); free(s->hc_scratch);
    free(s->scores_h); free(s->sel); free(s->selblk); free(s->bscores); free(s->sa_heap);
    free(s->hmx); free(s->hsum); free(s->inv_freq);
    free(s->sa_dpart); free(s->sa_dm); free(s->sa_dl);
    free(s->ple_emb); free(s->ple_k); free(s->ple_n); free(s->ple_q);
    free(s->ple_v); free(s->ple_g); free(s->ple_hist);
    free(s->b_res); free(s->b_xn); free(s->b_inject);
    free(s->b_xn_hc); free(s->b_hc_lo); free(s->b_hc_gate);
    free(s->b_ple_emb); free(s->b_ple_k); free(s->b_ple_v);
    free(s->b_gqk); free(s->b_gv); free(s->b_gz); free(s->b_ga); free(s->b_gb);
    free(s->b_gout); free(s->b_proj); free(s->b_so); free(s->b_sqg);
    free(s->b_sk); free(s->b_sv); free(s->b_sidx_q); free(s->b_sidx_k);
    free(s->b_moe_out); free(s->b_router); free(s->b_sh_gate); free(s->b_sh_up);
    free(s->b_top_e); free(s->b_top_w); free(s->b_ass_tok); free(s->b_ass_w);
    free(s->b_counts); free(s->b_exp_x); free(s->b_exp_g); free(s->b_exp_u);
    free(s->b_exp_d);
    free(s->d_moe_g); free(s->d_moe_out); free(s->d_moe_act);
    free(s);
}

void q4_state_reset(q4_state *s)
{
    const q4_cfg *c = &s->m->cfg;
    int l;
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) {
            int dk = c->gdn_head_dim;
            size_t n = (size_t)c->gdn_v_heads * (size_t)dk * (size_t)dk;
            size_t ch = (size_t)(2 * c->gdn_qk_heads + c->gdn_v_heads) * (size_t)dk;
            memset(s->gdn[l].S, 0, n * sizeof(float));
            memset(s->gdn[l].conv, 0, ch * (size_t)c->gdn_conv * sizeof(float));
        } else {
            memset(s->sa[l].idxpool_ok, 0, (size_t)s->sa[l].idxpool_nblk);
        }
    }
    if (s->ple_hist)
        memset(s->ple_hist, 0, (size_t)s->hc_dim * Q4_PLE_HIST * sizeof(float));
    s->pos = 0;
}

float *q4_logits(q4_state *s) { return s ? s->logits : NULL; }
