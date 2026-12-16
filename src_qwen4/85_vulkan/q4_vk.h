/* SPDX-License-Identifier: Apache-2.0 */
#ifndef Q4_VK_H
#define Q4_VK_H

#include "q4.h"

typedef struct q4_vk q4_vk;

int q4_vk_init(q4_vk **out, const q4_model *m, int ctx, int max_batch,
               char *err, size_t errlen);
void q4_vk_free(q4_vk *v);
int q4_vk_prefill_chunk(q4_vk *v, q4_state *s, const int *tokens, int n_tok,
                        int want_logits, q4_prefill_progress_fn progress,
                        void *progress_user);

#endif
