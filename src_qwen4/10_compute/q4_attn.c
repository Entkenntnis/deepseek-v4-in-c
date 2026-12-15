/* SPDX-License-Identifier: Apache-2.0 */
/* q4_attn.c - Qwen block-sparse attention and lightning indexer (10 layers). */
#include "q4_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float score; int idx; } cand;

static void heap_push(cand *h, int *n, int cap, float sc, int idx)
{
    int i;
    if (cap <= 0) return;
    if (*n < cap) {
        i = (*n)++;
        h[i].score = sc; h[i].idx = idx;
        while (i > 0) {
            int p = (i - 1) / 2;
            if (h[p].score <= h[i].score) break;
            { cand t = h[p]; h[p] = h[i]; h[i] = t; }
            i = p;
        }
    } else if (sc > h[0].score) {
        h[0].score = sc; h[0].idx = idx;
        i = 0;
        for (;;) {
            int a = 2 * i + 1, b = 2 * i + 2, sm = i;
            if (a < *n && h[a].score < h[sm].score) sm = a;
            if (b < *n && h[b].score < h[sm].score) sm = b;
            if (sm == i) break;
            { cand t = h[sm]; h[sm] = h[i]; h[i] = t; }
            i = sm;
        }
    }
}

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

void q4_sa_forward(q4_state *s, int l)
{
    const q4_cfg *c = &s->m->cfg;
    const q4_layer *L = &s->m->layers[l];
    int hd = c->head_dim;
    int kvd = c->kv_heads * hd;
    int h;

    /* projections: wq emits [q|gate] per head */
    q4_matvec(s->sqg, &L->wq, s->xn);
    for (h = 0; h < c->q_heads; h++) {
        memcpy(s->sq + (size_t)h * hd, s->sqg + (size_t)h * 2 * hd, (size_t)hd * 4);
        memcpy(s->sgate + (size_t)h * hd, s->sqg + (size_t)h * 2 * hd + hd, (size_t)hd * 4);
    }
    q4_matvec(s->skv, &L->wk, s->xn);
    q4_matvec(s->skv + kvd, &L->wv, s->xn);
    q4_matvec(s->sidx_q, &L->idx_q, s->xn);
    q4_matvec(s->sidx_k, &L->idx_k, s->xn);

    q4_sa_attend(s, l, s->pos);
    q4_matvec(s->proj, &L->wo, s->so);
}

void q4_sa_attend(q4_state *s, int l, int pos)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    q4_sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int idim = c->idx_head_dim;
    int kvd = c->kv_heads * hd;
    int n_tok = pos + 1;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int nb = (n_tok + block - 1) / block;
    int budget_blocks = c->sparse_budget / block;
    int nsel = 0, nblk_sel = 0, i, h, t, j;
    int group = c->q_heads / (c->kv_heads ? c->kv_heads : 1);
    float scale;
    cand *heap = (cand *)malloc((size_t)(budget_blocks + 4) * sizeof(cand));
    if (!heap) return;

    if (L->idx_qnorm)
        for (h = 0; h < c->idx_heads; h++)
            q4_rmsnorm(s->sidx_q + (size_t)h * idim,
                       s->sidx_q + (size_t)h * idim, L->idx_qnorm, idim, c->rms_eps);
    if (c->rope_dim > 0)
        q4_rope_apply(s, s->sidx_q, c->idx_heads, idim, pos);

    if (L->sa_qnorm)
        for (h = 0; h < c->q_heads; h++)
            q4_rmsnorm(s->sq + (size_t)h * hd, s->sq + (size_t)h * hd,
                       L->sa_qnorm, hd, c->rms_eps);
    if (L->sa_knorm)
        for (h = 0; h < c->kv_heads; h++)
            q4_rmsnorm(s->skv + (size_t)h * hd, s->skv + (size_t)h * hd,
                       L->sa_knorm, hd, c->rms_eps);
    if (c->rope_dim > 0) {
        q4_rope_apply(s, s->sq, c->q_heads, hd, pos);
        q4_rope_apply(s, s->skv, c->kv_heads, hd, pos);
    }

    memcpy(sc->k + (size_t)pos * kvd, s->skv, (size_t)kvd * 4);
    memcpy(sc->v + (size_t)pos * kvd, s->skv + kvd, (size_t)kvd * 4);
    memcpy(sc->idxk + (size_t)pos * idim, s->sidx_k, (size_t)idim * 4);

    if (nb <= budget_blocks) {
        for (i = 0; i < nb; i++) s->selblk[nblk_sel++] = i;
    } else {
        int hn = 0;
        int pblock = c->idx_kpool > 0 ? block : 0;
        for (i = 0; i < nb; i++) {
            float best = 0.0f;
            int t0 = i * block, t1 = t0 + block;
            if (t1 > n_tok) t1 = n_tok;
            if (pblock > 0) {
                int closed = (t1 - t0) == block;
                int use_cache = closed && i < sc->idxpool_nblk;
                const float *key;
                if (use_cache && sc->idxpool_ok[i]) {
                    key = sc->idxpool + (size_t)i * idim;
                } else {
                    float *dst = use_cache ? sc->idxpool + (size_t)i * idim : s->idx_pool;
                    float inv = 1.0f / (float)(t1 - t0);
                    memset(dst, 0, (size_t)idim * 4);
                    for (t = t0; t < t1; t++) {
                        const float *ik = sc->idxk + (size_t)t * idim;
                        for (j = 0; j < idim; j++) dst[j] += ik[j];
                    }
                    for (j = 0; j < idim; j++) dst[j] *= inv;
                    if (L->idx_knorm)
                        q4_rmsnorm(dst, dst, L->idx_knorm, idim, c->rms_eps);
                    if (c->rope_dim > 0) q4_rope_apply(s, dst, 1, idim, t0);
                    if (use_cache) sc->idxpool_ok[i] = 1;
                    key = dst;
                }
                for (h = 0; h < c->idx_heads; h++)
                    best += q4_dotf(s->sidx_q + (size_t)h * idim, key, idim);
                best /= q4_sqrtf((float)idim);
            } else {
                best = -1e30f;
                for (t = t0; t < t1; t++) {
                    const float *ik = sc->idxk + (size_t)t * idim;
                    for (h = 0; h < c->idx_heads; h++) {
                        float v = q4_dotf(s->sidx_q + (size_t)h * idim, ik, idim);
                        if (v > best) best = v;
                    }
                }
            }
            s->bscores[i] = best;
            heap_push(heap, &hn, budget_blocks, best, i);
        }
        for (i = 0; i < hn; i++) s->selblk[nblk_sel++] = heap[i].idx;
    }
    if (nb > 0) {
        int last = nb - 1, found = 0;
        for (i = 0; i < nblk_sel; i++) if (s->selblk[i] == last) { found = 1; break; }
        if (!found) {
            if (nblk_sel < budget_blocks) s->selblk[nblk_sel++] = last;
            else s->selblk[0] = last;
        }
    }
    for (i = 0; i < nblk_sel; i++) {
        int t0 = s->selblk[i] * block, t1 = t0 + block;
        if (t1 > n_tok) t1 = n_tok;
        for (t = t0; t < t1 && nsel < c->sparse_budget + block; t++)
            s->sel[nsel++] = t;
    }
    if (nsel > 1) qsort(s->sel, (size_t)nsel, sizeof(int), cmp_int);

    scale = 1.0f / q4_sqrtf((float)hd);
    {
        int cap = s->nsel_cap;
        for (h = 0; h < c->q_heads; h++) { s->hmx[h] = -1e30f; s->hsum[h] = 0.0f; }
        for (i = 0; i < nsel; i++) {
            int tok = s->sel[i];
            for (h = 0; h < c->q_heads; h++) {
                int kh = group > 0 ? h / group : 0;
                const float *kr = sc->k + (size_t)tok * kvd + (size_t)kh * hd;
                float sc_ = q4_dotf(s->sq + (size_t)h * hd, kr, hd) * scale;
                s->scores_h[(size_t)h * cap + i] = sc_;
                if (sc_ > s->hmx[h]) s->hmx[h] = sc_;
            }
        }
        for (h = 0; h < c->q_heads; h++) {
            float *row = s->scores_h + (size_t)h * cap;
            float sum = 0.0f;
            for (i = 0; i < nsel; i++) {
                float e = q4_expf(row[i] - s->hmx[h]);
                row[i] = e; sum += e;
            }
            s->hsum[h] = sum > 0.0f ? sum : 1.0f;
        }
        memset(s->so, 0, (size_t)c->q_heads * hd * 4);
        for (i = 0; i < nsel; i++) {
            int tok = s->sel[i];
            for (h = 0; h < c->q_heads; h++) {
                int kh = group > 0 ? h / group : 0;
                float w = s->scores_h[(size_t)h * cap + i] / s->hsum[h];
                float *out = s->so + (size_t)h * hd;
                const float *vv = sc->v + (size_t)tok * kvd + (size_t)kh * hd;
                for (j = 0; j < hd; j++) out[j] += w * vv[j];
            }
        }
        for (h = 0; h < c->q_heads; h++) {
            float *out = s->so + (size_t)h * hd;
            for (i = 0; i < hd; i++)
                out[i] *= q4_sigmoid(s->sgate[(size_t)h * hd + i]);
        }
    }
    free(heap);
}
