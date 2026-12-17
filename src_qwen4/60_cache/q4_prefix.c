/* SPDX-License-Identifier: Apache-2.0 */
/* q4_prefix.c - prompt prefix snapshots: one RAM slot plus persistent
 * system/tools slots managed by the engine.
 */
#include "q4.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define Q4_PREFIX_MAGIC   0x514F3450u /* "PQ4\0"-ish marker */
#define Q4_PREFIX_VERSION 2u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t model_fp;
    int32_t ctx;
    int32_t n_layer;
    int32_t len;
    int32_t has_ple;
    uint64_t total_size;
} q4_prefix_hdr;

typedef struct {
    char *path;
    int len;
    int *tokens;
    double last_used;
} q4_prefix_slot;

struct q4_prefix_cache {
    const q4_model *m;
    uint64_t model_fp;
    char *dir;
    int n_slots;
    q4_prefix_slot *slots;
    uint8_t *ram_blob;
    size_t ram_size;
    int ram_len;
};

typedef struct {
    uint8_t *p;
    size_t pos;
    size_t cap;
} q4_writer;

typedef struct {
    const uint8_t *p;
    size_t pos;
    size_t cap;
} q4_reader;

static void pc_warn(const q4_prefix_cache *pc, const char *fmt, ...)
{
    va_list ap;
    (void)pc;
    fprintf(stderr, "qwen4 prefix cache: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

static void fnv_bytes(uint64_t *h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    for (i = 0; i < n; i++) {
        *h ^= (uint64_t)p[i];
        *h *= 1099511628211ULL;
    }
}

static uint64_t model_fingerprint(const q4_model *m)
{
    const q4_cfg *c = &m->cfg;
    uint64_t h = 14695981039346656037ULL;
    int i;
    int cfg_vals[] = {
        c->n_layer, c->n_embd, c->vocab,
        c->gdn_qk_heads, c->gdn_v_heads, c->gdn_head_dim, c->gdn_conv,
        c->q_heads, c->kv_heads, c->head_dim, c->rope_dim,
        c->idx_heads, c->idx_head_dim, c->idx_kpool, c->sparse_budget,
        c->n_expert, c->expert_used, c->moe_ff,
        c->hc, c->hc_rank, c->ple_layer, c->ple_ngram, c->ple_per,
        c->ple_head_dim, c->ple_nheads
    };
    fnv_bytes(&h, cfg_vals, sizeof(cfg_vals));
    for (i = 0; i < m->n_tensors; i++) {
        const q4_tensor *t = &m->tensors[i];
        fnv_bytes(&h, t->name, strlen(t->name));
        fnv_bytes(&h, &t->type, sizeof(t->type));
        fnv_bytes(&h, t->ne, sizeof(t->ne));
        fnv_bytes(&h, &t->nbytes, sizeof(t->nbytes));
    }
    return h;
}

static int mkdir_p(const char *path)
{
    char *tmp;
    size_t len;
    char *p;
    if (!path || !*path) return -1;
    len = strlen(path);
    tmp = (char *)malloc(len + 1);
    if (!tmp) return -1;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = 0;
    for (p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { free(tmp); return -1; }
        *p = '/';
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { free(tmp); return -1; }
    free(tmp);
    return 0;
}

static void wr_bytes(q4_writer *w, const void *src, size_t n)
{
    if (n == 0) return;
    if (w->pos + n > w->cap) return;
    memcpy(w->p + w->pos, src, n);
    w->pos += n;
}

static void wr_ints(q4_writer *w, const int *src, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        int32_t v = (int32_t)src[i];
        wr_bytes(w, &v, sizeof(v));
    }
}

static int rd_bytes(q4_reader *r, void *dst, size_t n)
{
    if (n == 0) return 0;
    if (r->pos + n > r->cap) return -1;
    if (dst) memcpy(dst, r->p + r->pos, n);
    r->pos += n;
    return 0;
}

static int rd_ints(q4_reader *r, int *dst, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        int32_t v;
        if (rd_bytes(r, &v, sizeof(v)) != 0) return -1;
        if (dst) dst[i] = (int)v;
    }
    return 0;
}

static size_t prefix_blob_size(const q4_state *s, int len)
{
    const q4_cfg *c = &s->m->cfg;
    int l;
    size_t n = sizeof(q4_prefix_hdr) + (size_t)len * sizeof(int32_t);
    if (c->ple_layer >= 0)
        n += (size_t)s->hc_dim * (size_t)Q4_PLE_HIST * sizeof(float);
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) {
            int dk = c->gdn_head_dim;
            size_t ns = (size_t)c->gdn_v_heads * (size_t)dk * (size_t)dk;
            size_t ch = (size_t)(2 * c->gdn_qk_heads + c->gdn_v_heads) * (size_t)dk;
            n += ns * sizeof(float);
            n += ch * (size_t)c->gdn_conv * sizeof(float);
        } else {
            size_t kvd = (size_t)c->kv_heads * (size_t)c->head_dim;
            size_t ied = (size_t)c->idx_head_dim;
            int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
            int nb = len / block + 1;
            if (nb > s->sa[l].idxpool_nblk) nb = s->sa[l].idxpool_nblk;
            n += (size_t)len * (2 * kvd + ied) * sizeof(float);
            n += (size_t)nb * ied * sizeof(float);
            n += (size_t)nb;
        }
    }
    return n;
}

static uint8_t *prefix_serialize(const q4_state *s, const int *tokens, int len,
                                 size_t *out_size)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    size_t total = prefix_blob_size(s, len);
    q4_prefix_hdr hdr;
    q4_writer w;
    uint8_t *blob;
    int l;

    blob = (uint8_t *)malloc(total);
    if (!blob) return NULL;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_PREFIX_MAGIC;
    hdr.version = Q4_PREFIX_VERSION;
    hdr.model_fp = model_fingerprint(m);
    hdr.ctx = s->ctx;
    hdr.n_layer = c->n_layer;
    hdr.len = len;
    hdr.has_ple = c->ple_layer >= 0 ? 1 : 0;
    hdr.total_size = (uint64_t)total;

    w.p = blob;
    w.pos = 0;
    w.cap = total;
    wr_bytes(&w, &hdr, sizeof(hdr));
    wr_ints(&w, tokens, (size_t)len);
    if (c->ple_layer >= 0 && s->ple_hist)
        wr_bytes(&w, s->ple_hist,
                 (size_t)s->hc_dim * (size_t)Q4_PLE_HIST * sizeof(float));
    for (l = 0; l < c->n_layer; l++) {
        if (m->layers[l].is_linear) {
            int dk = c->gdn_head_dim;
            size_t ns = (size_t)c->gdn_v_heads * (size_t)dk * (size_t)dk;
            size_t ch = (size_t)(2 * c->gdn_qk_heads + c->gdn_v_heads) * (size_t)dk;
            wr_bytes(&w, s->gdn[l].S, ns * sizeof(float));
            wr_bytes(&w, s->gdn[l].conv,
                     ch * (size_t)c->gdn_conv * sizeof(float));
        } else {
            size_t kvd = (size_t)c->kv_heads * (size_t)c->head_dim;
            size_t ied = (size_t)c->idx_head_dim;
            int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
            int nb = len / block + 1;
            if (nb > s->sa[l].idxpool_nblk) nb = s->sa[l].idxpool_nblk;
            wr_bytes(&w, s->sa[l].k, (size_t)len * kvd * sizeof(float));
            wr_bytes(&w, s->sa[l].v, (size_t)len * kvd * sizeof(float));
            wr_bytes(&w, s->sa[l].idxk, (size_t)len * ied * sizeof(float));
            wr_bytes(&w, s->sa[l].idxpool, (size_t)nb * ied * sizeof(float));
            wr_bytes(&w, s->sa[l].idxpool_ok, (size_t)nb);
        }
    }
    if (w.pos != total) {
        free(blob);
        return NULL;
    }
    *out_size = total;
    return blob;
}

/* Validate a blob against the current model/context and the requested token
 * prefix.  Nothing in the state is modified until validation succeeds. */
static int prefix_validate(const q4_state *s, const uint8_t *blob, size_t size,
                           const int *tokens, int len)
{
    const q4_cfg *c = &s->m->cfg;
    q4_prefix_hdr hdr;
    q4_reader r;
    int i;

    if (!blob || size < sizeof(hdr)) return -1;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != Q4_PREFIX_MAGIC || hdr.version != Q4_PREFIX_VERSION) return -1;
    if (hdr.model_fp != model_fingerprint(s->m)) return -1;
    if (hdr.ctx != s->ctx || hdr.n_layer != c->n_layer) return -1;
    if (hdr.len != len || len <= 0 || len > s->ctx) return -1;
    if (hdr.has_ple != (c->ple_layer >= 0 ? 1 : 0)) return -1;
    if (hdr.total_size != (uint64_t)size) return -1;
    if (prefix_blob_size(s, len) != size) return -1;

    r.p = blob;
    r.pos = sizeof(hdr);
    r.cap = size;
    for (i = 0; i < len; i++) {
        int32_t v;
        if (rd_bytes(&r, &v, sizeof(v)) != 0) return -1;
        if ((int)v != tokens[i]) return -1;
    }
    return 0;
}

static void prefix_restore_copy(q4_state *s, const uint8_t *blob, size_t size,
                                const int *tokens, int len)
{
    const q4_model *m = s->m;
    const q4_cfg *c = &m->cfg;
    q4_reader r;
    int l;

    r.p = blob;
    r.pos = sizeof(q4_prefix_hdr);
    r.cap = size;
    (void)rd_ints(&r, NULL, (size_t)len);
    if (c->ple_layer >= 0 && s->ple_hist)
        (void)rd_bytes(&r, s->ple_hist,
                       (size_t)s->hc_dim * (size_t)Q4_PLE_HIST * sizeof(float));
    for (l = 0; l < c->n_layer; l++) {
        if (m->layers[l].is_linear) {
            int dk = c->gdn_head_dim;
            size_t ns = (size_t)c->gdn_v_heads * (size_t)dk * (size_t)dk;
            size_t ch = (size_t)(2 * c->gdn_qk_heads + c->gdn_v_heads) * (size_t)dk;
            (void)rd_bytes(&r, s->gdn[l].S, ns * sizeof(float));
            (void)rd_bytes(&r, s->gdn[l].conv,
                           ch * (size_t)c->gdn_conv * sizeof(float));
        } else {
            size_t kvd = (size_t)c->kv_heads * (size_t)c->head_dim;
            size_t ied = (size_t)c->idx_head_dim;
            int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
            int nb = len / block + 1;
            if (nb > s->sa[l].idxpool_nblk) nb = s->sa[l].idxpool_nblk;
            (void)rd_bytes(&r, s->sa[l].k, (size_t)len * kvd * sizeof(float));
            (void)rd_bytes(&r, s->sa[l].v, (size_t)len * kvd * sizeof(float));
            (void)rd_bytes(&r, s->sa[l].idxk, (size_t)len * ied * sizeof(float));
            (void)rd_bytes(&r, s->sa[l].idxpool, (size_t)nb * ied * sizeof(float));
            (void)rd_bytes(&r, s->sa[l].idxpool_ok, (size_t)nb);
        }
    }
    if (s->hist)
        memcpy(s->hist, tokens, (size_t)len * sizeof(int));
    s->pos = len;
}

static uint8_t *read_file(const char *path, size_t *out_size)
{
    struct stat st;
    FILE *f;
    uint8_t *buf;
    size_t got;

    if (stat(path, &st) != 0 || st.st_size <= 0) return NULL;
    f = fopen(path, "rb");
    if (!f) return NULL;
    buf = (uint8_t *)malloc((size_t)st.st_size);
    if (!buf) { fclose(f); return NULL; }
    got = fread(buf, 1, (size_t)st.st_size, f);
    fclose(f);
    if (got != (size_t)st.st_size) { free(buf); return NULL; }
    *out_size = (size_t)st.st_size;
    return buf;
}

static int read_slot_tokens(const q4_prefix_cache *pc, const char *path,
                            int **tokens_out, int *len_out, double *mtime_out)
{
    struct stat st;
    FILE *f;
    q4_prefix_hdr hdr;
    int len, i;
    int *toks;

    if (stat(path, &st) != 0 || st.st_size <= (off_t)sizeof(hdr)) return -1;
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { fclose(f); return -1; }
    if (hdr.magic != Q4_PREFIX_MAGIC || hdr.version != Q4_PREFIX_VERSION ||
        hdr.model_fp != pc->model_fp || hdr.n_layer != pc->m->cfg.n_layer ||
        hdr.len <= 0 || hdr.len > pc->m->cfg.ctx_max ||
        hdr.total_size != (uint64_t)st.st_size) {
        fclose(f);
        return -1;
    }
    len = hdr.len;
    toks = (int *)malloc((size_t)len * sizeof(int));
    if (!toks) { fclose(f); return -1; }
    for (i = 0; i < len; i++) {
        int32_t v;
        if (fread(&v, sizeof(v), 1, f) != 1) { free(toks); fclose(f); return -1; }
        toks[i] = (int)v;
    }
    fclose(f);
    *tokens_out = toks;
    *len_out = len;
    if (mtime_out) *mtime_out = (double)st.st_mtime;
    return 0;
}

q4_prefix_cache *q4_prefix_cache_new(const q4_state *s, const char *dir, int n_slots)
{
    q4_prefix_cache *pc;
    int i;

    if (!s || !s->m) return NULL;
    if (n_slots < 1) n_slots = 1;
    if (n_slots > 16) n_slots = 16;
    pc = (q4_prefix_cache *)calloc(1, sizeof(*pc));
    if (!pc) return NULL;
    pc->m = s->m;
    pc->model_fp = model_fingerprint(s->m);
    pc->n_slots = dir && *dir ? n_slots : 0;
    pc->dir = (dir && *dir) ? strdup(dir) : NULL;
    if (!pc->dir) { pc->n_slots = 0; return pc; }
    if (mkdir_p(pc->dir) != 0)
        pc_warn(pc, "cannot create directory %s: %s", pc->dir, strerror(errno));
    pc->slots = (q4_prefix_slot *)calloc((size_t)pc->n_slots, sizeof(q4_prefix_slot));
    if (!pc->slots) { pc->n_slots = 0; return pc; }
    for (i = 0; i < pc->n_slots; i++) {
        size_t plen = strlen(pc->dir) + 64;
        pc->slots[i].path = (char *)malloc(plen);
        if (!pc->slots[i].path) continue;
        snprintf(pc->slots[i].path, plen, "%s/system-tools-slot%d.bin",
                 pc->dir, i);
        if (read_slot_tokens(pc, pc->slots[i].path, &pc->slots[i].tokens,
                             &pc->slots[i].len, &pc->slots[i].last_used) != 0) {
            pc->slots[i].tokens = NULL;
            pc->slots[i].len = 0;
            pc->slots[i].last_used = 0.0;
        }
    }
    return pc;
}

void q4_prefix_cache_free(q4_prefix_cache *pc)
{
    int i;
    if (!pc) return;
    if (pc->slots) {
        for (i = 0; i < pc->n_slots; i++) {
            free(pc->slots[i].path);
            free(pc->slots[i].tokens);
        }
        free(pc->slots);
    }
    free(pc->ram_blob);
    free(pc->dir);
    free(pc);
}

static int tokens_prefix_match(const int *cached, int clen,
                               const int *tokens, int nt)
{
    if (clen <= 0 || clen >= nt) return 0; /* keep at least one suffix token */
    return memcmp(cached, tokens, (size_t)clen * sizeof(int)) == 0;
}

void q4_prefix_cache_apply(q4_prefix_cache *pc, q4_state *s,
                           const int *tokens, int nt,
                           int *cached_out, const char **source_out)
{
    int best_len = 0, best_slot = -1, best_ram = 0;
    const char *source = "none";
    int i;

    if (cached_out) *cached_out = 0;
    if (source_out) *source_out = "none";
    if (!s) return;

    if (pc && pc->ram_blob && pc->ram_size >= sizeof(q4_prefix_hdr)) {
        q4_prefix_hdr hdr;
        memcpy(&hdr, pc->ram_blob, sizeof(hdr));
        if (hdr.magic == Q4_PREFIX_MAGIC &&
            hdr.version == Q4_PREFIX_VERSION &&
            hdr.total_size == (uint64_t)pc->ram_size &&
            hdr.len > 0 && hdr.len < nt) {
            int match = 1;
            const uint8_t *tp = pc->ram_blob + sizeof(hdr);
            for (i = 0; i < hdr.len; i++) {
                int32_t v;
                memcpy(&v, tp + (size_t)i * sizeof(v), sizeof(v));
                if ((int)v != tokens[i]) { match = 0; break; }
            }
            if (match) {
                best_len = hdr.len;
                best_ram = 1;
            }
        }
    }
    if (pc && pc->slots) {
        for (i = 0; i < pc->n_slots; i++) {
            q4_prefix_slot *sl = &pc->slots[i];
            if (tokens_prefix_match(sl->tokens, sl->len, tokens, nt) &&
                sl->len > best_len) {
                best_len = sl->len;
                best_slot = i;
                best_ram = 0;
            }
        }
    }

    if (best_len <= 0) {
        q4_state_reset(s);
        return;
    }
    if (best_ram) {
        if (prefix_validate(s, pc->ram_blob, pc->ram_size, tokens, best_len) == 0) {
            q4_state_reset(s);
            prefix_restore_copy(s, pc->ram_blob, pc->ram_size, tokens, best_len);
            source = "ram";
        }
    } else if (best_slot >= 0) {
        q4_prefix_slot *sl = &pc->slots[best_slot];
        size_t bsize = 0;
        uint8_t *blob = read_file(sl->path, &bsize);
        if (blob && prefix_validate(s, blob, bsize, tokens, best_len) == 0) {
            q4_state_reset(s);
            prefix_restore_copy(s, blob, bsize, tokens, best_len);
            sl->last_used = (double)time(NULL);
            source = "disk";
        } else {
            pc_warn(pc, "slot %d unreadable or invalid; ignoring", best_slot);
            free(sl->tokens);
            sl->tokens = NULL;
            sl->len = 0;
            sl->last_used = 0.0;
        }
        free(blob);
    }

    if (strcmp(source, "none") == 0) {
        q4_state_reset(s);
        if (cached_out) *cached_out = 0;
        if (source_out) *source_out = "none";
        return;
    }
    if (cached_out) *cached_out = best_len;
    if (source_out) *source_out = source;
}

int q4_prefix_cache_store_ram(q4_prefix_cache *pc, const q4_state *s,
                              const int *tokens, int len)
{
    uint8_t *blob;
    size_t size = 0;
    if (!pc || !s || !tokens || len <= 0) return 0;
    free(pc->ram_blob);
    pc->ram_blob = NULL;
    pc->ram_size = 0;
    pc->ram_len = 0;
    blob = prefix_serialize(s, tokens, len, &size);
    if (!blob) return -1;
    pc->ram_blob = blob;
    pc->ram_size = size;
    pc->ram_len = len;
    return 0;
}

static int same_tokens(const int *a, int alen, const int *b, int blen)
{
    return alen == blen && alen > 0 &&
           memcmp(a, b, (size_t)alen * sizeof(int)) == 0;
}

int q4_prefix_cache_store_disk(q4_prefix_cache *pc, const q4_state *s,
                               const int *tokens, int len)
{
    uint8_t *blob;
    size_t size = 0, plen;
    char *tmp = NULL;
    FILE *f = NULL;
    int i, victim = -1;
    double oldest = 0.0;

    if (!pc || !s || !tokens || len <= 0 || !pc->dir || !pc->slots ||
        pc->n_slots <= 0)
        return 0;
    for (i = 0; i < pc->n_slots; i++) {
        q4_prefix_slot *sl = &pc->slots[i];
        if (same_tokens(sl->tokens, sl->len, tokens, len)) {
            sl->last_used = (double)time(NULL);
            return 0;
        }
    }
    for (i = 0; i < pc->n_slots; i++) {
        q4_prefix_slot *sl = &pc->slots[i];
        if (sl->len <= 0 || !sl->tokens) { victim = i; break; }
        if (victim < 0 || sl->last_used < oldest) {
            victim = i;
            oldest = sl->last_used;
        }
    }
    if (victim < 0) return -1;

    blob = prefix_serialize(s, tokens, len, &size);
    if (!blob) return -1;
    plen = strlen(pc->slots[victim].path) + 64;
    tmp = (char *)malloc(plen);
    if (!tmp) { free(blob); return -1; }
    snprintf(tmp, plen, "%s.tmp.%ld", pc->slots[victim].path, (long)getpid());
    f = fopen(tmp, "wb");
    if (!f) {
        pc_warn(pc, "cannot write %s: %s", tmp, strerror(errno));
        free(tmp); free(blob);
        return -1;
    }
    if (fwrite(blob, 1, size, f) != size || fflush(f) != 0) {
        pc_warn(pc, "write failed for %s: %s", tmp, strerror(errno));
        fclose(f); unlink(tmp); free(tmp); free(blob);
        return -1;
    }
    fclose(f);
    if (rename(tmp, pc->slots[victim].path) != 0) {
        pc_warn(pc, "rename failed for %s: %s", tmp, strerror(errno));
        unlink(tmp); free(tmp); free(blob);
        return -1;
    }
    free(tmp);
    free(blob);
    free(pc->slots[victim].tokens);
    pc->slots[victim].tokens = (int *)malloc((size_t)len * sizeof(int));
    if (pc->slots[victim].tokens)
        memcpy(pc->slots[victim].tokens, tokens, (size_t)len * sizeof(int));
    else
        pc->slots[victim].len = 0;
    if (pc->slots[victim].tokens) pc->slots[victim].len = len;
    pc->slots[victim].last_used = (double)time(NULL);
    return 0;
}
