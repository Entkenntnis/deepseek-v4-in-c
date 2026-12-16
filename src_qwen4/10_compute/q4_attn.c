/* SPDX-License-Identifier: Apache-2.0 */
/* q4_attn.c - Qwen block-sparse attention and lightning indexer (10 layers). */
#include "q4_internal.h"
#include "q4_profile.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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

    { Q4P_T0();
      q4_matvec_job jobs[5] = {
          { s->sqg, &L->wq, s->xn },
          { s->skv, &L->wk, s->xn },
          { s->skv + kvd, &L->wv, s->xn },
          { s->sidx_q, &L->idx_q, s->xn },
          { s->sidx_k, &L->idx_k, s->xn },
      };
      /* projections: wq emits [q|gate] per head */
      q4_matvec_bundle(jobs, 5);
      for (h = 0; h < c->q_heads; h++) {
          memcpy(s->sq + (size_t)h * hd, s->sqg + (size_t)h * 2 * hd, (size_t)hd * 4);
          memcpy(s->sgate + (size_t)h * hd, s->sqg + (size_t)h * 2 * hd + hd, (size_t)hd * 4);
      }
      Q4P_ADD(Q4P_SA_PROJ); }

    { Q4P_T0(); q4_sa_attend(s, l, s->pos); Q4P_ADD(Q4P_SA_ATTEND); }
    { Q4P_T0(); q4_matvec(s->proj, &L->wo, s->so); Q4P_ADD(Q4P_SA_OUT); }
}

/* Tiled GQA attention. Parallelise over KV head and token tiles so each K/V
 * row is read once and a task keeps the whole GQA group's scores in L1.
 * Partial softmaxes are merged after the parallel loop. `tokens == NULL` means
 * the contiguous dense range [0, ntokens); otherwise it is a sorted selection. */
static int sa_attend_tiled(q4_state *s, int l, const int *tokens, int ntokens)
{
    const q4_cfg *c = &s->m->cfg;
    q4_sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int kvd = c->kv_heads * hd;
    int group = s->sa_dgroup;
    int ntiles = (ntokens + Q4_ATTN_TILE - 1) / Q4_ATTN_TILE;
    int ntasks = c->kv_heads * ntiles;
    int m_used = s->sa_dntiles;
    float scale = 1.0f / q4_sqrtf((float)hd);
    int task, h, ti, g, d;

    if (group > 16 || c->kv_heads < 1 || ntiles > m_used) return 0;
#pragma omp parallel for schedule(static)
    for (task = 0; task < ntasks; task++) {
        int kh = task / ntiles;
        int tile = task - kh * ntiles;
        int i0 = tile * Q4_ATTN_TILE;
        int i1 = i0 + Q4_ATTN_TILE;
        int i, j;
        float scores[16 * Q4_ATTN_TILE];
        float mx[16], sum[16];
        float *acc = s->sa_dpart +
                     ((size_t)kh * (size_t)m_used + (size_t)tile) *
                     (size_t)group * (size_t)hd;
        if (i1 > ntokens) i1 = ntokens;
        for (g = 0; g < group; g++) { mx[g] = -1e30f; sum[g] = 0.0f; }
        for (i = i0; i < i1; i++) {
            int tok = tokens ? tokens[i] : i;
            const float *kr = sc->k + (size_t)tok * (size_t)kvd +
                              (size_t)kh * (size_t)hd;
            for (g = 0; g < group; g++) {
                const float *q = s->sq +
                    ((size_t)kh * (size_t)group + (size_t)g) * (size_t)hd;
                float v = q4_dotf(q, kr, hd) * scale;
                scores[g * Q4_ATTN_TILE + (i - i0)] = v;
                if (v > mx[g]) mx[g] = v;
            }
        }
        for (g = 0; g < group; g++) {
            float *o = acc + (size_t)g * (size_t)hd;
            for (j = 0; j < hd; j++) o[j] = 0.0f;
            for (i = i0; i < i1; i++) {
                float e = q4_expf(scores[g * Q4_ATTN_TILE + (i - i0)] - mx[g]);
                scores[g * Q4_ATTN_TILE + (i - i0)] = e;
                sum[g] += e;
            }
            for (i = i0; i < i1; i++) {
                int tok = tokens ? tokens[i] : i;
                float w = scores[g * Q4_ATTN_TILE + (i - i0)];
                const float *vv = sc->v + (size_t)tok * (size_t)kvd +
                                  (size_t)kh * (size_t)hd;
                for (j = 0; j < hd; j++) o[j] += w * vv[j];
            }
            s->sa_dm[((size_t)kh * (size_t)m_used + (size_t)tile) *
                     (size_t)group + (size_t)g] = mx[g];
            s->sa_dl[((size_t)kh * (size_t)m_used + (size_t)tile) *
                     (size_t)group + (size_t)g] = sum[g];
        }
    }

    for (h = 0; h < c->q_heads; h++) {
        int kh = h / group;
        int gi = h - kh * group;
        float M = -1e30f, total = 0.0f;
        float *out = s->so + (size_t)h * (size_t)hd;
        for (ti = 0; ti < ntiles; ti++) {
            size_t idx = ((size_t)kh * (size_t)m_used + (size_t)ti) *
                         (size_t)group + (size_t)gi;
            if (s->sa_dm[idx] > M) M = s->sa_dm[idx];
        }
        for (d = 0; d < hd; d++) out[d] = 0.0f;
        for (ti = 0; ti < ntiles; ti++) {
            size_t idx = ((size_t)kh * (size_t)m_used + (size_t)ti) *
                         (size_t)group + (size_t)gi;
            float f = q4_expf(s->sa_dm[idx] - M);
            const float *p = s->sa_dpart +
                (((size_t)kh * (size_t)m_used + (size_t)ti) *
                 (size_t)group + (size_t)gi) * (size_t)hd;
            total += s->sa_dl[idx] * f;
            for (d = 0; d < hd; d++) out[d] += p[d] * f;
        }
        if (total <= 0.0f) total = 1.0f;
        for (d = 0; d < hd; d++)
            out[d] = out[d] / total *
                q4_sigmoid(s->sgate[(size_t)h * (size_t)hd + (size_t)d]);
    }
    return 1;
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
    cand *heap = (cand *)s->sa_heap;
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

    if (nb <= budget_blocks && sa_attend_tiled(s, l, NULL, n_tok))
        return;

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

    if (sa_attend_tiled(s, l, s->sel, nsel))
        return;

    scale = 1.0f / q4_sqrtf((float)hd);
    {
        int cap = s->nsel_cap;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (h = 0; h < c->q_heads; h++) {
            int kh = group > 0 ? h / group : 0;
            int i, j;
            float mx = -1e30f, sum = 0.0f;
            float *row = s->scores_h + (size_t)h * (size_t)cap;
            float *out = s->so + (size_t)h * (size_t)hd;
            const float *q = s->sq + (size_t)h * (size_t)hd;
            for (i = 0; i < nsel; i++) {
                int tok = s->sel[i];
                const float *kr = sc->k + (size_t)tok * (size_t)kvd +
                                  (size_t)kh * (size_t)hd;
                float sc_ = q4_dotf(q, kr, hd) * scale;
                row[i] = sc_;
                if (sc_ > mx) mx = sc_;
            }
            for (i = 0; i < nsel; i++) {
                float e = q4_expf(row[i] - mx);
                row[i] = e;
                sum += e;
            }
            if (sum <= 0.0f) sum = 1.0f;
            for (j = 0; j < hd; j++) out[j] = 0.0f;
            for (i = 0; i < nsel; i++) {
                int tok = s->sel[i];
                float w = row[i] / sum;
                const float *vv = sc->v + (size_t)tok * (size_t)kvd +
                                  (size_t)kh * (size_t)hd;
                for (j = 0; j < hd; j++) out[j] += w * vv[j];
            }
            for (j = 0; j < hd; j++)
                out[j] *= q4_sigmoid(s->sgate[(size_t)h * (size_t)hd + (size_t)j]);
        }
    }
}

typedef struct {
    cand *heap;
    int *selblk;
    int *sel;
    float *scores_h;
    float *hmx;
    float *hsum;
    float *partial_key;
} q4_sa_ws;

static void sa_ws_free(q4_sa_ws *w)
{
    free(w->heap);
    free(w->selblk);
    free(w->sel);
    free(w->scores_h);
    free(w->hmx);
    free(w->hsum);
    free(w->partial_key);
    memset(w, 0, sizeof(*w));
}

static int sa_ws_alloc(q4_sa_ws *w, const q4_cfg *c, int nsel_cap,
                       int budget_blocks)
{
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int heap_cap = budget_blocks + 4;
    memset(w, 0, sizeof(*w));
    if (heap_cap < 4) heap_cap = 4;
    w->heap = (cand *)malloc((size_t)heap_cap * sizeof(cand));
    w->selblk = (int *)malloc((size_t)(nsel_cap / block + 8) * sizeof(int));
    w->sel = (int *)malloc((size_t)nsel_cap * sizeof(int));
    w->scores_h = (float *)malloc((size_t)c->q_heads * (size_t)nsel_cap *
                                  sizeof(float));
    w->hmx = (float *)malloc((size_t)c->q_heads * sizeof(float));
    w->hsum = (float *)malloc((size_t)c->q_heads * sizeof(float));
    w->partial_key = (float *)malloc((size_t)c->idx_head_dim * sizeof(float));
    if (!w->heap || !w->selblk || !w->sel || !w->scores_h ||
        !w->hmx || !w->hsum || !w->partial_key) {
        sa_ws_free(w);
        return -1;
    }
    return 0;
}

/* Prepared per-token attention for batched prefill. Q/K/V/indexer keys are
 * already normalized, rotated and stored by q4_sa_prefill_batch(), and closed
 * indexer blocks are already pooled. All scratch lives in the caller's
 * per-thread workspace, so tokens can run in parallel. */
static void sa_attend_prefill_token(q4_state *s, int l, int pos,
                                    const float *sqg, const float *sidx_q,
                                    float *out, q4_sa_ws *w)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    q4_sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int idim = c->idx_head_dim;
    int kvd = c->kv_heads * hd;
    int sq_dim = c->q_heads * hd;
    int n_tok = pos + 1;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int nb = (n_tok + block - 1) / block;
    int budget_blocks = c->sparse_budget / block;
    int nblk_sel = 0, hn = 0, nsel = 0, i, h, t, j;
    int group = c->q_heads / (c->kv_heads ? c->kv_heads : 1);
    int cap = s->nsel_cap;
    float scale = 1.0f / q4_sqrtf((float)hd);

    if (nb <= budget_blocks) {
        for (i = 0; i < nb; i++) w->selblk[nblk_sel++] = i;
    } else {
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
                    float *dst = w->partial_key;
                    float inv = 1.0f / (float)(t1 - t0);
                    memset(dst, 0, (size_t)idim * 4);
                    for (t = t0; t < t1; t++) {
                        const float *ik = sc->idxk + (size_t)t * idim;
                        for (j = 0; j < idim; j++) dst[j] += ik[j];
                    }
                    for (j = 0; j < idim; j++) dst[j] *= inv;
                    if (L->idx_knorm)
                        q4_rmsnorm(dst, dst, L->idx_knorm, idim, c->rms_eps);
                    if (c->rope_dim > 0)
                        q4_rope_apply(s, dst, 1, idim, t0);
                    key = dst;
                }
                for (h = 0; h < c->idx_heads; h++)
                    best += q4_dotf(sidx_q + (size_t)h * idim, key, idim);
                best /= q4_sqrtf((float)idim);
            } else {
                best = -1e30f;
                for (t = t0; t < t1; t++) {
                    const float *ik = sc->idxk + (size_t)t * idim;
                    for (h = 0; h < c->idx_heads; h++) {
                        float v = q4_dotf(sidx_q + (size_t)h * idim, ik, idim);
                        if (v > best) best = v;
                    }
                }
            }
            heap_push(w->heap, &hn, budget_blocks, best, i);
        }
        for (i = 0; i < hn; i++) w->selblk[nblk_sel++] = w->heap[i].idx;
    }
    if (nb > 0) {
        int last = nb - 1, found = 0;
        for (i = 0; i < nblk_sel; i++)
            if (w->selblk[i] == last) { found = 1; break; }
        if (!found) {
            if (nblk_sel < budget_blocks) w->selblk[nblk_sel++] = last;
            else w->selblk[0] = last;
        }
    }
    if (nblk_sel > 1)
        qsort(w->selblk, (size_t)nblk_sel, sizeof(int), cmp_int);
    for (i = 0; i < nblk_sel; i++) {
        int t0 = w->selblk[i] * block, t1 = t0 + block;
        if (t1 > n_tok) t1 = n_tok;
        for (t = t0; t < t1 && nsel < c->sparse_budget + block; t++)
            w->sel[nsel++] = t;
    }

    for (h = 0; h < c->q_heads; h++) {
        w->hmx[h] = -1e30f;
        w->hsum[h] = 0.0f;
    }
    for (i = 0; i < nsel; i++) {
        int tok = w->sel[i];
        for (h = 0; h < c->q_heads; h++) {
            int kh = group > 0 ? h / group : 0;
            const float *kr = sc->k + (size_t)tok * kvd + (size_t)kh * hd;
            const float *q = sqg + (size_t)h * 2 * hd;
            float sc_ = q4_dotf(q, kr, hd) * scale;
            w->scores_h[(size_t)h * cap + i] = sc_;
            if (sc_ > w->hmx[h]) w->hmx[h] = sc_;
        }
    }
    for (h = 0; h < c->q_heads; h++) {
        float *row = w->scores_h + (size_t)h * cap;
        float sum = 0.0f;
        for (i = 0; i < nsel; i++) {
            float e = q4_expf(row[i] - w->hmx[h]);
            row[i] = e;
            sum += e;
        }
        w->hsum[h] = sum > 0.0f ? sum : 1.0f;
    }
    memset(out, 0, (size_t)sq_dim * 4);
    for (i = 0; i < nsel; i++) {
        int tok = w->sel[i];
        for (h = 0; h < c->q_heads; h++) {
            int kh = group > 0 ? h / group : 0;
            float weight = w->scores_h[(size_t)h * cap + i] / w->hsum[h];
            float *o = out + (size_t)h * hd;
            const float *vv = sc->v + (size_t)tok * kvd + (size_t)kh * hd;
            for (j = 0; j < hd; j++) o[j] += weight * vv[j];
        }
    }
    for (h = 0; h < c->q_heads; h++) {
        float *o = out + (size_t)h * hd;
        const float *gate = sqg + (size_t)h * 2 * hd + hd;
        for (i = 0; i < hd; i++)
            o[i] *= q4_sigmoid(gate[i]);
    }
}

int q4_sa_prefill_batch(q4_state *s, int l, int pos0, int n_tok)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    q4_sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int idim = c->idx_head_dim;
    int kvd = c->kv_heads * hd;
    int sq_dim = c->q_heads * hd;
    int sqg_stride = 2 * sq_dim;
    int idx_q_dim = c->idx_heads * idim;
    int idx_k_dim = idim;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int max_n_tok = pos0 + n_tok;
    int closed_nb = max_n_tok / block;
    int nb_limit;
    int budget_blocks = c->sparse_budget / block;
    int nthreads = 1;
    q4_sa_ws *wss;
    int t;

    if (n_tok <= 0) return 0;

    /* Prepass: normalize/rotate Q and K, store K/V/indexer keys for the whole
     * chunk so the per-token attention pass can read the full causal context
     * concurrently. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (t = 0; t < n_tok; t++) {
        int pos = pos0 + t;
        float *sqg = s->b_sqg + (size_t)t * sqg_stride;
        float *sk = s->b_sk + (size_t)t * kvd;
        const float *sv = s->b_sv + (size_t)t * kvd;
        float *iq = s->b_sidx_q + (size_t)t * idx_q_dim;
        const float *ik = s->b_sidx_k + (size_t)t * idx_k_dim;
        int hh;

        for (hh = 0; hh < c->q_heads; hh++) {
            float *q = sqg + (size_t)hh * 2 * hd;
            if (L->sa_qnorm)
                q4_rmsnorm(q, q, L->sa_qnorm, hd, c->rms_eps);
            if (c->rope_dim > 0)
                q4_rope_apply(s, q, 1, hd, pos);
        }
        if (L->sa_knorm) {
            for (hh = 0; hh < c->kv_heads; hh++)
                q4_rmsnorm(sk + (size_t)hh * hd, sk + (size_t)hh * hd,
                           L->sa_knorm, hd, c->rms_eps);
        }
        if (c->rope_dim > 0)
            q4_rope_apply(s, sk, c->kv_heads, hd, pos);
        memcpy(sc->k + (size_t)pos * kvd, sk, (size_t)kvd * 4);
        memcpy(sc->v + (size_t)pos * kvd, sv, (size_t)kvd * 4);

        if (L->idx_qnorm) {
            for (hh = 0; hh < c->idx_heads; hh++)
                q4_rmsnorm(iq + (size_t)hh * idim, iq + (size_t)hh * idim,
                           L->idx_qnorm, idim, c->rms_eps);
        }
        if (c->rope_dim > 0)
            q4_rope_apply(s, iq, c->idx_heads, idim, pos);
        memcpy(sc->idxk + (size_t)pos * idim, ik, (size_t)idx_k_dim * 4);
    }

    /* Pool every closed indexer block once instead of lazily inside each
     * token's selection loop. */
    nb_limit = closed_nb;
    if (nb_limit > sc->idxpool_nblk) nb_limit = sc->idxpool_nblk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (t = 0; t < nb_limit; t++) {
        float *dst;
        float inv;
        int t0, tt, j;
        if (sc->idxpool_ok[t]) continue;
        t0 = t * block;
        dst = sc->idxpool + (size_t)t * idim;
        inv = 1.0f / (float)block;
        memset(dst, 0, (size_t)idim * 4);
        for (tt = 0; tt < block; tt++) {
            const float *ik = sc->idxk + (size_t)(t0 + tt) * idim;
            for (j = 0; j < idim; j++) dst[j] += ik[j];
        }
        for (j = 0; j < idim; j++) dst[j] *= inv;
        if (L->idx_knorm)
            q4_rmsnorm(dst, dst, L->idx_knorm, idim, c->rms_eps);
        if (c->rope_dim > 0)
            q4_rope_apply(s, dst, 1, idim, t0);
        sc->idxpool_ok[t] = 1;
    }

#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    if (nthreads > n_tok) nthreads = n_tok;
    if (nthreads < 1) nthreads = 1;
    wss = (q4_sa_ws *)calloc((size_t)nthreads, sizeof(*wss));
    if (!wss) return -3;
    for (t = 0; t < nthreads; t++) {
        if (sa_ws_alloc(&wss[t], c, s->nsel_cap, budget_blocks) != 0) {
            for (int k = 0; k < nthreads; k++) sa_ws_free(&wss[k]);
            free(wss);
            return -3;
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(guided, 1) num_threads(nthreads)
#endif
    for (t = 0; t < n_tok; t++) {
        int pos = pos0 + t;
        int wid = 0;
        const float *sqg = s->b_sqg + (size_t)t * sqg_stride;
        const float *iq = s->b_sidx_q + (size_t)t * idx_q_dim;
        float *out = s->b_so + (size_t)t * sq_dim;
#ifdef _OPENMP
        wid = omp_get_thread_num();
        if (wid < 0 || wid >= nthreads) wid = nthreads - 1;
#endif
        sa_attend_prefill_token(s, l, pos, sqg, iq, out, &wss[wid]);
    }

    for (t = 0; t < nthreads; t++) sa_ws_free(&wss[t]);
    free(wss);
    return 0;
}
