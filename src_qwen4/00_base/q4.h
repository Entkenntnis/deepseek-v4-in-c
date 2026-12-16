/* SPDX-License-Identifier: Apache-2.0 */
/* q4.h - minimal direct-GGUF inference engine for Qwen4-35B-A3B.
 *
 * The C side only knows token ids, weights and a line protocol. Text,
 * tokenization and HTTP live in server/.
 */
#ifndef Q4_H
#define Q4_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ggml storage types used by the model. */
enum {
    Q4_F32    = 0,
    Q4_F16    = 1,
    Q4_Q8_0   = 8,
    Q4_Q4_K   = 12,
    Q4_Q5_K   = 13,
    Q4_Q6_K   = 14,
    Q4_IQ4_NL = 20,
    Q4_BF16   = 30,
    /* Runtime-converted 4-bit dense format: per 32 values, f32 scale and
     * sixteen code bytes (low nibble = value i, high nibble = value i+16). */
    Q4_D32    = 101
};

/* A row-major matrix view: rows of `cols` values at m->p. */
typedef struct {
    const uint8_t *p;
    int type;
    int cols;
    int rows;
} q4_mat;

typedef struct {
    int n_layer, n_embd, vocab;
    int gdn_qk_heads, gdn_v_heads, gdn_head_dim, gdn_conv;
    int q_heads, kv_heads, head_dim, rope_dim;
    int idx_heads, idx_head_dim;
    int idx_kpool, sparse_budget;
    int n_expert, expert_used, moe_ff;
    int hc, hc_rank;
    int ple_layer, ple_ngram, ple_per, ple_head_dim, ple_nheads;
    float rope_theta, rms_eps;
    int ctx_max;
    int token_eos;
} q4_cfg;

typedef struct {
    const float *norm;
    q4_mat up;       /* [hc*embd] rows x rank cols */
    q4_mat down;     /* [rank+hc] rows x hc*embd cols */
} q4_hc;

typedef struct {
    int is_linear;
    q4_hc hc_attn, hc_ffn;
    const float *sh_gate_inp;

    /* Gated DeltaNet */
    q4_mat qk, v, a, b, z, out;
    const float *conv_w, *dt_bias, *alog, *gdn_norm;

    /* Sparse attention + indexer */
    q4_mat wq, wk, wv, wo, idx_q, idx_k;
    const float *sa_qnorm, *sa_knorm, *idx_qnorm, *idx_knorm;

    /* MoE */
    q4_mat router, sh_gate, sh_up, sh_down;
    q4_mat e_gate, e_up, e_down;

    /* PLE (layer ple_layer only) */
    q4_mat ple_key, ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
} q4_layer;

typedef struct {
    char name[96];
    int type;
    int ndim;
    uint64_t ne[4];
    const uint8_t *data;
    uint64_t nbytes;
} q4_tensor;

typedef struct {
    q4_cfg cfg;
    void **maps;
    size_t *map_sizes;
    int n_maps;
    q4_tensor *tensors;
    int n_tensors;

    q4_mat tok_embd, lm_head, ple_table;
    q4_hc hc_head;
    q4_layer *layers;
    uint64_t ple_mult[8];
    uint64_t ple_off[64];
    uint64_t ple_size[64];
    uint8_t **owned;
    int n_owned, cap_owned;
} q4_model;

/* state */
#define Q4_PLE_HIST 10
#define Q4_ATTN_TILE 64

typedef struct {
    float *S;       /* [v_heads][dk][dk] */
    float *conv;    /* [conv_len][channels], newest first */
} q4_gdn_cache;

typedef struct {
    float *k, *v;       /* [ctx][kv_heads * head_dim] */
    float *idxk;        /* [ctx][idx_head_dim] */
    float *idxpool;     /* [nblk][idx_head_dim] */
    uint8_t *idxpool_ok;
    int idxpool_nblk;
} q4_sa_cache;

typedef struct {
    const q4_model *m;
    int ctx, pos, n_threads;
    int prefill_batch, batch_cap;
    q4_gdn_cache *gdn;
    q4_sa_cache *sa;
    int *hist;

    float *x, *xn, *proj, *moe_out;
    int hc, hc_dim;
    float *res, *hc_scratch, *inject;

    float *gqk, *gv, *ga, *gb, *gz, *gout, *comb;
    float *sq, *sqg, *sgate, *skv, *so, *sidx_q, *sidx_k, *idx_pool;
    float *scores_h, *hmx, *hsum;
    float *sa_dpart, *sa_dm, *sa_dl;
    int sa_dntiles, sa_dntasks, sa_dgroup;
    uint64_t *sa_heap;
    int nsel_cap;
    int *sel, *selblk;
    float *bscores;
    float *inv_freq;
    float *gate, *up, *logits, *router;

    float *ple_emb, *ple_k, *ple_n, *ple_q, *ple_v, *ple_g, *ple_hist;

    /* Batched-prefill scratch (layout: [batch][feature]). */
    float *b_res, *b_xn, *b_inject;
    float *b_xn_hc, *b_hc_lo, *b_hc_gate;
    float *b_ple_emb, *b_ple_k, *b_ple_v;
    float *b_gqk, *b_gv, *b_gz, *b_ga, *b_gb, *b_gout;
    float *b_proj, *b_so, *b_sqg, *b_sk, *b_sv, *b_sidx_q, *b_sidx_k;
    float *b_moe_out, *b_router, *b_sh_gate, *b_sh_up;
    int *b_top_e;
    float *b_top_w;
    int *b_ass_tok, *b_counts;
    float *b_ass_w;
    float *b_exp_x, *b_exp_g, *b_exp_u, *b_exp_d;

    /* Decode MoE scratch: one output slot and packed activation per expert. */
    float *d_moe_g, *d_moe_out;
    unsigned char *d_moe_act;
    int d_moe_k;
} q4_state;

/* 00_base / 10_compute */
float q4_half_to_f32(uint16_t h);
float q4_bf16_to_f32(uint16_t h);
uint64_t q4_row_bytes(int type, int cols);
uint64_t q4_block_size(int type);
void q4_dequant_row(float *dst, int type, const uint8_t *src, int cols);
float q4_dot_qrow(const float *x, int type, const uint8_t *src, int cols);
/* Packed int8 activation for the integer (AVX-VNNI) row kernels. The
 * activation is quantised once per matvec and reused for every row. */
typedef struct {
    const int8_t *q;
    const float *sc;       /* one scale per 32 values */
    const float *fsum;     /* sum of the original f32 values per 32 */
    const int32_t *sum16;  /* sum of int8 values per 16 */
    int cols, nb32, nb16;
} q4_act;
#define Q4_ACT_MAXCOLS 8192
#define Q4_ACT_SCRATCH_MAX (Q4_ACT_MAXCOLS + (Q4_ACT_MAXCOLS / 32) * 12 + \
                            (Q4_ACT_MAXCOLS / 16) * 4 + 64)
int q4_act_supported(int type, int cols);
size_t q4_act_scratch_bytes(int cols);
void q4_act_pack(q4_act *a, const float *x, int cols, void *scratch);
float q4_dot_qrow_act(const q4_act *a, int type, const uint8_t *src, int cols);
float q4_row_dot_act(const q4_act *a, const q4_mat *m, int row);
float q4_row_dot(const float *x, const q4_mat *m, int row);
void q4_matvec(float *out, const q4_mat *m, const float *x);
void q4_matvec_ex(float *out, const q4_mat *m, const float *x, int row0, int row1);
typedef struct {
    float *out;
    const q4_mat *m;
    const float *x;
} q4_matvec_job;
void q4_matvec_bundle(const q4_matvec_job *jobs, int n_jobs);
/* Batched matmul: x is [n_tok][x_stride] and out is [n_tok][nrows]. */
void q4_matmul_batch_ex(float *out, const q4_mat *m, const float *x, int n_tok,
                        int row0, int nrows, int x_stride);
void q4_matmul_batch_ex_serial(float *out, const q4_mat *m, const float *x, int n_tok,
                               int row0, int nrows, int x_stride);
void q4_matmul_batch(float *out, const q4_mat *m, const float *x, int n_tok);
float *q4_load_vec(const q4_tensor *t, int expected);

float q4_expf(float x);
float q4_sqrtf(float x);
float q4_silu(float x);
float q4_sigmoid(float x);
float q4_softplus(float x);
void q4_rmsnorm(float *out, const float *in, const float *w, int n, float eps);
void q4_vec_add(float *dst, const float *src, int n);
void q4_vec_axpy(float *dst, float a, const float *src, int n);
void q4_rope_apply(const q4_state *s, float *v, int n_heads, int hd, int pos);

void q4_hc_scratch_size(int n_embd, int hc, int rank, size_t *floats);
void q4_hc_mix(float *mixed, float *inject, const float *res, const q4_hc *h,
               int n_embd, int hc, float eps, float *scratch);
void q4_hc_combine(float *res, const float *delta, const float *inject,
                   int n_embd, int hc);

/* 40_io / 50_loader */
int q4_model_load(const char *path, q4_model *m, char *err, size_t errlen);
void q4_model_free(q4_model *m);
const q4_tensor *q4_tensor_find(const q4_model *m, const char *name);

/* 60_cache */
q4_state *q4_state_new(const q4_model *m, int ctx, int threads, int prefill_batch,
                       char *err, size_t errlen);
void q4_state_free(q4_state *s);
void q4_state_reset(q4_state *s);

typedef struct q4_prefix_cache q4_prefix_cache;
q4_prefix_cache *q4_prefix_cache_new(const q4_state *s, const char *dir, int n_slots);
void q4_prefix_cache_free(q4_prefix_cache *pc);
void q4_prefix_cache_apply(q4_prefix_cache *pc, q4_state *s,
                           const int *tokens, int nt,
                           int *cached_out, const char **source_out);
int q4_prefix_cache_store_ram(q4_prefix_cache *pc, const q4_state *s,
                              const int *tokens, int len);
int q4_prefix_cache_store_disk(q4_prefix_cache *pc, const q4_state *s,
                               const int *tokens, int len);

/* 70_decode / 80_prefill */
int q4_forward(q4_state *s, int token, int want_logits);
/* Optional progress callback for q4_prefill_chunk, invoked after every layer
 * with the number of completed layers and the fractional token progress
 * within the chunk. */
typedef void (*q4_prefill_progress_fn)(void *user, int layer, int layers,
                                      int done_tokens, int total_tokens);
/* Process one chunk of up to s->prefill_batch prompt tokens layer-major.
 * want_logits computes the head/lm_head for the last token of the chunk. */
int q4_prefill_chunk(q4_state *s, const int *tokens, int n_tok, int want_logits,
                     q4_prefill_progress_fn progress, void *progress_user);
float *q4_logits(q4_state *s);

/* sampling */
int q4_sample_token(const float *logits, int n, float temp, float top_p, int top_k,
                    uint64_t *rng);

#endif
