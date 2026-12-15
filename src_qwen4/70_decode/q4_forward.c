/* SPDX-License-Identifier: Apache-2.0 */
/* q4_forward.c - one-token forward pass through all 40 layers. */
#include "q4_internal.h"

#include <string.h>

int q4_forward(q4_state *s, int token, int want_logits)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    int l, i;
    int nembd = c->n_embd, hc = s->hc;

    if (s->pos >= s->ctx) return -1;
    if (token < 0 || token >= c->vocab) return -2;
    s->hist[s->pos] = token;

    q4_dequant_row(s->x, m->tok_embd.type,
                   m->tok_embd.p + (size_t)token * (size_t)q4_row_bytes(m->tok_embd.type, m->tok_embd.cols),
                   nembd);
    for (i = 0; i < hc; i++)
        memcpy(s->res + (size_t)i * (size_t)nembd, s->x, (size_t)nembd * 4);

    for (l = 0; l < c->n_layer; l++) {
        const q4_layer *L = &m->layers[l];
        if (l == c->ple_layer) q4_ple_apply(s, l);

        q4_hc_mix(s->xn, s->inject, s->res, &L->hc_attn, nembd, hc, c->rms_eps, s->hc_scratch);
        if (L->is_linear) q4_gdn_forward(s, l);
        else q4_sa_forward(s, l);
        q4_hc_combine(s->res, s->proj, s->inject, nembd, hc);

        q4_hc_mix(s->xn, s->inject, s->res, &L->hc_ffn, nembd, hc, c->rms_eps, s->hc_scratch);
        q4_moe_forward(s, l);
        q4_hc_combine(s->res, s->moe_out, s->inject, nembd, hc);
    }

    q4_hc_mix(s->xn, NULL, s->res, &m->hc_head, nembd, hc, c->rms_eps, s->hc_scratch);
    if (want_logits) q4_matvec(s->logits, &m->lm_head, s->xn);
    s->pos++;
    return 0;
}
