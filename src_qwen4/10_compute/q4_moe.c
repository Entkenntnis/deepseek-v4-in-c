/* SPDX-License-Identifier: Apache-2.0 */
/* q4_moe.c - 256-expert top-8 MoE plus the shared expert. */
#include "q4_internal.h"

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
    q4_matvec(s->router, &L->router, s->xn);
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

    /* shared expert */
    q4_matvec(s->gate, &L->sh_gate, s->xn);
    q4_matvec(s->up, &L->sh_up, s->xn);
    for (j = 0; j < ff; j++) s->gate[j] = q4_silu(s->gate[j]) * s->up[j];
    q4_matvec(s->proj, &L->sh_down, s->gate);
    if (L->sh_gate_inp) {
        float g = 0.0f;
        for (j = 0; j < nembd; j++) g += s->xn[j] * L->sh_gate_inp[j];
        g = q4_sigmoid(g);
        for (j = 0; j < nembd; j++) s->proj[j] *= g;
    }
    memcpy(s->moe_out, s->proj, (size_t)nembd * 4);

    /* routed experts */
    for (i = 0; i < k; i++) {
        int ex = top[i].e;
        float w = top[i].w;
        if (ex < 0 || ex >= ne) ex = 0;
        q4_matvec_ex(s->gate, &L->e_gate, s->xn, ex * ff, (ex + 1) * ff);
        q4_matvec_ex(s->up, &L->e_up, s->xn, ex * ff, (ex + 1) * ff);
        for (j = 0; j < ff; j++) s->gate[j] = q4_silu(s->gate[j]) * s->up[j];
        q4_matvec_ex(s->proj, &L->e_down, s->gate, ex * nembd, (ex + 1) * nembd);
        for (j = 0; j < nembd; j++) s->moe_out[j] += w * s->proj[j];
    }
}
