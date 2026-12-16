/* SPDX-License-Identifier: Apache-2.0 */
/* q4_moe.c - 256-expert top-8 MoE plus the shared expert. */
#include "q4_internal.h"
#include "q4_profile.h"

#include <stdlib.h>
#include <string.h>

typedef struct { float w; int e; } route;

static inline void moe_prefetch_row(const uint8_t *p, uint64_t rb)
{
#if defined(__GNUC__)
    uint64_t off;
    for (off = 0; off < rb; off += 64)
        __builtin_prefetch(p + off, 0, 1);
#else
    (void)p; (void)rb;
#endif
}

void q4_moe_forward(q4_state *s, int l)
{
    const q4_cfg *c = &s->m->cfg;
    const q4_layer *L = &s->m->layers[l];
    route top[32];
    int ne = c->n_expert, k = c->expert_used, ff = c->moe_ff, nembd = c->n_embd;
    int i, j, e;
    float mx = -1e30f, sum = 0.0f;

    if (k > 32) k = 32;
    { Q4P_T0();
      {
        q4_matvec_job jobs[3] = {
            { s->router, &L->router, s->xn },
            { s->gate, &L->sh_gate, s->xn },
            { s->up, &L->sh_up, s->xn },
        };
        q4_matvec_bundle(jobs, 3);
      }
      Q4P_ADD(Q4P_MOE_BUNDLE); }
    for (i = 0; i < ne; i++) if (s->router[i] > mx) mx = s->router[i];
    for (i = 0; i < ne; i++) { s->router[i] = q4_expf(s->router[i] - mx); sum += s->router[i]; }
    if (sum <= 0.0f) sum = 1.0f;
    for (i = 0; i < ne; i++) s->router[i] /= sum;

    for (i = 0; i < k; i++) { top[i].w = -1.0f; top[i].e = ne > 0 ? i % ne : 0; }
    for (e = 0; e < ne; e++) {
        float p = s->router[e];
        int worst = 0;
        for (i = 1; i < k; i++) if (top[i].w < top[worst].w) worst = i;
        if (p > top[worst].w) { top[worst].w = p; top[worst].e = e; }
    }
    {
        float tot = 0.0f;
        for (i = 0; i < k; i++) tot += top[i].w;
        if (tot <= 0.0f) tot = 1.0f;
        for (i = 0; i < k; i++) top[i].w /= tot;
    }

    { Q4P_T0();
      /* shared expert (gate/up computed in the router bundle above) */
      for (j = 0; j < ff; j++) s->gate[j] = q4_silu(s->gate[j]) * s->up[j];
      q4_matvec(s->proj, &L->sh_down, s->gate);
      if (L->sh_gate_inp) {
        float g = 0.0f;
        for (j = 0; j < nembd; j++) g += s->xn[j] * L->sh_gate_inp[j];
        g = q4_sigmoid(g);
        for (j = 0; j < nembd; j++) s->proj[j] *= g;
      }
      memcpy(s->moe_out, s->proj, (size_t)nembd * 4);
      Q4P_ADD(Q4P_MOE_SHARED); }

    /* Routed experts: flatten all independent gate/up/down rows across the
     * selected experts and schedule them dynamically, so fast P-cores and
     * slower E-cores share the work instead of each being bound to one whole
     * expert.  Per-expert math and the final weighted sum order are unchanged. */
    if (k > s->d_moe_k) k = s->d_moe_k;
    { Q4P_T0();
      {
        unsigned char xn_scratch[Q4_ACT_SCRATCH_MAX];
        q4_act axn, acts[32];
        int use_gate_act = q4_act_supported(L->e_gate.type, L->e_gate.cols) &&
                           q4_act_supported(L->e_up.type, L->e_up.cols) &&
                           L->e_gate.cols == nembd && L->e_up.cols == nembd;
        int use_down = q4_act_supported(L->e_down.type, L->e_down.cols) &&
                       L->e_down.cols == ff;
        size_t act_stride = (q4_act_scratch_bytes(ff) + 63u) & ~(size_t)63u;
        int total_gu = k * ff, total_down = k * nembd;
        uint64_t rb_gate = q4_row_bytes(L->e_gate.type, L->e_gate.cols);
        uint64_t rb_up = q4_row_bytes(L->e_up.type, L->e_up.cols);
        uint64_t rb_down = q4_row_bytes(L->e_down.type, L->e_down.cols);

        if (use_gate_act) q4_act_pack(&axn, s->xn, nembd, xn_scratch);

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            int j, r, ei, ex;
            /* Gate and up stay as separate contiguous streams per pass. */
#ifdef _OPENMP
#pragma omp for schedule(guided, 64)
#endif
            for (j = 0; j < total_gu; j++) {
                int pj = j + 4;
                ei = j / ff;
                r = j - ei * ff;
                ex = top[ei].e;
                if (ex < 0 || ex >= ne) ex = 0;
                if (pj < total_gu) {
                    int pei = pj / ff, pr = pj - pei * ff, pex = top[pei].e;
                    if (pex < 0 || pex >= ne) pex = 0;
                    moe_prefetch_row(L->e_gate.p + ((size_t)pex * ff + pr) * rb_gate, rb_gate);
                }
                s->d_moe_g[(size_t)ei * (size_t)ff + (size_t)r] =
                    use_gate_act ? q4_row_dot_act(&axn, &L->e_gate, ex * ff + r)
                                 : q4_row_dot(s->xn, &L->e_gate, ex * ff + r);
            }
#ifdef _OPENMP
#pragma omp for schedule(guided, 64)
#endif
            for (j = 0; j < total_gu; j++) {
                int pj = j + 4;
                float g, u;
                ei = j / ff;
                r = j - ei * ff;
                ex = top[ei].e;
                if (ex < 0 || ex >= ne) ex = 0;
                if (pj < total_gu) {
                    int pei = pj / ff, pr = pj - pei * ff, pex = top[pei].e;
                    if (pex < 0 || pex >= ne) pex = 0;
                    moe_prefetch_row(L->e_up.p + ((size_t)pex * ff + pr) * rb_up, rb_up);
                }
                g = s->d_moe_g[(size_t)ei * (size_t)ff + (size_t)r];
                u = use_gate_act ? q4_row_dot_act(&axn, &L->e_up, ex * ff + r)
                                 : q4_row_dot(s->xn, &L->e_up, ex * ff + r);
                s->d_moe_g[(size_t)ei * (size_t)ff + (size_t)r] = q4_silu(g) * u;
            }
            if (use_down) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (ei = 0; ei < k; ei++)
                    q4_act_pack(&acts[ei], s->d_moe_g + (size_t)ei * (size_t)ff,
                                ff, s->d_moe_act + (size_t)ei * act_stride);
            }
#ifdef _OPENMP
#pragma omp for schedule(guided, 64)
#endif
            for (j = 0; j < total_down; j++) {
                int pj = j + 8;
                ei = j / nembd;
                r = j - ei * nembd;
                ex = top[ei].e;
                if (ex < 0 || ex >= ne) ex = 0;
                if (pj < total_down) {
                    int pei = pj / nembd, pr = pj - pei * nembd, pex = top[pei].e;
                    if (pex < 0 || pex >= ne) pex = 0;
                    moe_prefetch_row(L->e_down.p + ((size_t)pex * nembd + pr) * rb_down, rb_down);
                }
                s->d_moe_out[(size_t)ei * (size_t)nembd + (size_t)r] =
                    use_down ? q4_row_dot_act(&acts[ei], &L->e_down, ex * nembd + r)
                             : q4_row_dot(s->d_moe_g + (size_t)ei * (size_t)ff,
                                          &L->e_down, ex * nembd + r);
            }
            /* Weighted sum in the original expert order. */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (j = 0; j < nembd; j++) {
                int ii;
                float acc = s->moe_out[j];
                for (ii = 0; ii < k; ii++)
                    acc += top[ii].w * s->d_moe_out[(size_t)ii * (size_t)nembd + (size_t)j];
                s->moe_out[j] = acc;
            }
        }
      }
      Q4P_ADD(Q4P_MOE_ROUTED);
    }
}
