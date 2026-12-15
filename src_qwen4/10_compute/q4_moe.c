/* SPDX-License-Identifier: Apache-2.0 */
/* q4_moe.c - 256-expert top-8 MoE plus the shared expert. */
#include "q4_internal.h"
#include "q4_profile.h"

#include <stdlib.h>
#include <string.h>

typedef struct { float w; int e; } route;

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

    /* routed experts: one parallel region across the selected experts instead
     * of 3*k small matvec regions. Each expert writes its own scratch, then
     * the weighted sum is accumulated in the original expert order. */
    if (k > s->d_moe_k) k = s->d_moe_k;
    { Q4P_T0();
      {
        unsigned char xn_scratch[Q4_ACT_SCRATCH_MAX];
        q4_act axn;
        int use_gate_act = q4_act_supported(L->e_gate.type, L->e_gate.cols) &&
                           q4_act_supported(L->e_up.type, L->e_up.cols) &&
                           L->e_gate.cols == nembd && L->e_up.cols == nembd;
        if (use_gate_act) q4_act_pack(&axn, s->xn, nembd, xn_scratch);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (i = 0; i < k; i++) {
            int ex = top[i].e;
            float *eg = s->d_moe_g + (size_t)i * (size_t)ff;
            float *eu = s->d_moe_u + (size_t)i * (size_t)ff;
            float *eo = s->d_moe_out + (size_t)i * (size_t)nembd;
            int r, jj;
            if (ex < 0 || ex >= ne) ex = 0;
            for (r = 0; r < ff; r++)
                eg[r] = use_gate_act ? q4_row_dot_act(&axn, &L->e_gate, ex * ff + r)
                                     : q4_row_dot(s->xn, &L->e_gate, ex * ff + r);
            for (r = 0; r < ff; r++)
                eu[r] = use_gate_act ? q4_row_dot_act(&axn, &L->e_up, ex * ff + r)
                                     : q4_row_dot(s->xn, &L->e_up, ex * ff + r);
            for (jj = 0; jj < ff; jj++)
                eg[jj] = q4_silu(eg[jj]) * eu[jj];
            if (q4_act_supported(L->e_down.type, L->e_down.cols)) {
                unsigned char ds[Q4_ACT_SCRATCH_MAX];
                q4_act ad;
                q4_act_pack(&ad, eg, ff, ds);
                for (r = 0; r < nembd; r++)
                    eo[r] = q4_row_dot_act(&ad, &L->e_down, ex * nembd + r);
            } else {
                for (r = 0; r < nembd; r++)
                    eo[r] = q4_row_dot(eg, &L->e_down, ex * nembd + r);
            }
        }
      }
      Q4P_ADD(Q4P_MOE_ROUTED);
    }
    for (i = 0; i < k; i++) {
        float w = top[i].w;
        const float *eo = s->d_moe_out + (size_t)i * (size_t)nembd;
        for (j = 0; j < nembd; j++) s->moe_out[j] += w * eo[j];
    }
}
