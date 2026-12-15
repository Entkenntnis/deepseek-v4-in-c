/* SPDX-License-Identifier: Apache-2.0 */
/* q4_gguf.c - direct GGUF v3 reader for the split Qwen4 container.
 *
 * Only metadata and the tensor table are parsed. Tensor data stays mapped and
 * is dequantised row by row at use time, so no 36 GB duplicate is written.
 */
#define _GNU_SOURCE
#include "q4.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- little-endian cursor ------------------------------------------------ */
typedef struct { const uint8_t *p, *end; int bad; } cur;

static uint8_t u8(cur *c)
{
    if (c->p + 1 > c->end) { c->bad = 1; return 0; }
    return *c->p++;
}
static uint16_t u16(cur *c)
{
    uint16_t v;
    if (c->p + 2 > c->end) { c->bad = 1; return 0; }
    v = (uint16_t)(c->p[0] | (c->p[1] << 8)); c->p += 2; return v;
}
static uint32_t u32(cur *c)
{
    uint32_t v;
    if (c->p + 4 > c->end) { c->bad = 1; return 0; }
    v = (uint32_t)c->p[0] | ((uint32_t)c->p[1] << 8) |
        ((uint32_t)c->p[2] << 16) | ((uint32_t)c->p[3] << 24);
    c->p += 4; return v;
}
static uint64_t u64(cur *c)
{
    uint64_t lo = u32(c), hi = u32(c);
    return lo | (hi << 32);
}
static void skip(cur *c, uint64_t n)
{
    if (n > (uint64_t)(c->end - c->p)) { c->bad = 1; c->p = c->end; }
    else c->p += n;
}
static char *rstr(cur *c, size_t *len_out)
{
    uint64_t n = u64(c);
    char *s;
    if (c->bad || n > (uint64_t)(c->end - c->p)) { c->bad = 1; return strdup(""); }
    s = (char *)malloc((size_t)n + 1);
    if (!s) { c->bad = 1; return NULL; }
    memcpy(s, c->p, (size_t)n);
    s[n] = 0;
    if (len_out) *len_out = (size_t)n;
    c->p += n;
    return s;
}

static void skip_value(cur *c, uint32_t t);

static void skip_array(cur *c)
{
    uint32_t et = u32(c);
    uint64_t n = u64(c), i;
    if (c->bad) return;
    if (et == 8) {
        for (i = 0; i < n && !c->bad; i++) { uint64_t l = u64(c); skip(c, l); }
    } else if (et == 9) {
        for (i = 0; i < n && !c->bad; i++) skip_array(c);
    } else {
        uint64_t esz;
        switch (et) {
        case 0: case 1: case 7: esz = 1; break;
        case 2: case 3: esz = 2; break;
        case 4: case 5: case 6: esz = 4; break;
        case 10: case 11: case 12: esz = 8; break;
        default: c->bad = 1; return;
        }
        skip(c, n * esz);
    }
}

static void skip_value(cur *c, uint32_t t)
{
    switch (t) {
    case 0: case 1: case 7: skip(c, 1); break;
    case 2: case 3: skip(c, 2); break;
    case 4: case 5: case 6: skip(c, 4); break;
    case 10: case 11: case 12: skip(c, 8); break;
    case 8: { uint64_t l = u64(c); skip(c, l); break; }
    case 9: skip_array(c); break;
    default: c->bad = 1; break;
    }
}

static double scalar_value(cur *c, uint32_t t)
{
    switch (t) {
    case 0: return (double)u8(c);
    case 1: { int8_t v = (int8_t)u8(c); return (double)v; }
    case 2: return (double)(int16_t)u16(c);
    case 3: return (double)u16(c);
    case 4: return (double)u32(c);
    case 5: return (double)(int32_t)u32(c);
    case 6: { uint32_t bits = u32(c); float f; memcpy(&f, &bits, 4); return (double)f; }
    case 7: return (double)u8(c);
    case 10: return (double)u64(c);
    case 11: { int64_t v = (int64_t)u64(c); return (double)v; }
    case 12: { uint64_t bits = u64(c); double d; memcpy(&d, &bits, 8); return d; }
    default: skip_value(c, t); return 0.0;
    }
}

static void read_int_array(cur *c, uint64_t *out, int cap, int *count)
{
    uint32_t et = u32(c);
    uint64_t n = u64(c), i;
    if (count) *count = 0;
    for (i = 0; i < n && !c->bad; i++) {
        double v = scalar_value(c, et);
        if (out && i < (uint64_t)cap) out[i] = (uint64_t)(int64_t)v;
        if (count && i < (uint64_t)cap) *count = (int)i + 1;
    }
}

static void cfg_defaults(q4_cfg *c)
{
    memset(c, 0, sizeof(*c));
    c->n_layer = 40;
    c->n_embd = 2048;
    c->gdn_qk_heads = 16;
    c->gdn_v_heads = 32;
    c->gdn_head_dim = 128;
    c->gdn_conv = 4;
    c->q_heads = 16;
    c->kv_heads = 2;
    c->head_dim = 256;
    c->rope_dim = 64;
    c->idx_heads = 4;
    c->idx_head_dim = 128;
    c->idx_kpool = 4;
    c->sparse_budget = 2048;
    c->n_expert = 256;
    c->expert_used = 8;
    c->moe_ff = 512;
    c->hc = 4;
    c->hc_rank = 256;
    c->ple_layer = 1;
    c->ple_ngram = 3;
    c->ple_per = 8;
    c->ple_head_dim = 128;
    c->ple_nheads = 16;
    c->rope_theta = 10000000.0f;
    c->rms_eps = 1e-6f;
    c->ctx_max = 1048576;
    c->token_eos = 248044;
}

/* ---- file set resolution ------------------------------------------------- */
static int ends_with(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}

static char *read_gguf_json_path(const char *dirpath)
{
    char path[4096];
    FILE *f;
    char buf[16384];
    size_t n;
    char *p, *q, *out = NULL;
    snprintf(path, sizeof(path), "%s/gguf.json", dirpath);
    f = fopen(path, "rb");
    if (!f) return NULL;
    n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = 0;
    p = strstr(buf, "\"gguf\"");
    if (!p) return NULL;
    p = strchr(p + 6, '"');
    if (!p) return NULL;
    p++;
    q = strchr(p, '"');
    if (!q) return NULL;
    out = (char *)malloc((size_t)(q - p) + 1);
    memcpy(out, p, (size_t)(q - p));
    out[q - p] = 0;
    return out;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void scan_gguf(const char *dir, int depth, char ***list, int *n, int *cap)
{
    DIR *d = opendir(dir);
    struct dirent *de;
    if (!d || depth < 0) return;
    while ((de = readdir(d)) != NULL) {
        char path[4096];
        struct stat st;
        if (de->d_name[0] == '.') continue;
        snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        if (stat(path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan_gguf(path, depth - 1, list, n, cap);
        } else if (S_ISREG(st.st_mode) && ends_with(de->d_name, ".gguf") &&
                   !strstr(de->d_name, "mmproj")) {
            if (*n == *cap) {
                *cap = *cap ? *cap * 2 : 8;
                *list = (char **)realloc(*list, (size_t)*cap * sizeof(char *));
            }
            (*list)[(*n)++] = strdup(path);
        }
    }
    closedir(d);
}

/* If main is ...-00001-of-00002.gguf, build all shard names. */
static int expand_shards(const char *main_path, char ***out, int *n_out)
{
    const char *base = strrchr(main_path, '/');
    const char *tag;
    char prefix[4096], suffix[64];
    int total, i;
    base = base ? base + 1 : main_path;
    tag = strstr(base, "-00001-of-");
    if (!tag) return 0;
    {
        size_t plen = (size_t)(tag - main_path);
        const char *num = tag + 11;
        char *endp;
        long tot = strtol(num, &endp, 10);
        if (tot < 1 || tot > 99 || strcmp(endp, ".gguf") != 0) return 0;
        total = (int)tot;
        memcpy(prefix, main_path, plen);
        prefix[plen] = 0;
    }
    *out = (char **)calloc((size_t)total, sizeof(char *));
    for (i = 0; i < total; i++) {
        char buf[4096];
        snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", prefix, i + 1, total);
        (*out)[i] = strdup(buf);
    }
    *n_out = total;
    (void)suffix;
    return 1;
}

static int resolve_files(const char *model, char ***files, int *n_files, char *err, size_t errlen)
{
    char **list = NULL;
    *files = NULL; *n_files = 0;

    if (model && strstr(model, ".gguf") && access(model, R_OK) == 0) {
        char **sh = NULL;
        int ns = 0;
        if (expand_shards(model, &sh, &ns)) { *files = sh; *n_files = ns; return 0; }
        *files = (char **)calloc(1, sizeof(char *));
        (*files)[0] = strdup(model); *n_files = 1; return 0;
    }
    {
        struct stat st;
        if (stat(model, &st) != 0 || !S_ISDIR(st.st_mode)) {
            snprintf(err, errlen, "model path not found: %s", model);
            return -1;
        }
    }
    {
        char *gj = read_gguf_json_path(model);
        if (gj) {
            char **sh = NULL;
            int ns = 0;
            if (expand_shards(gj, &sh, &ns)) { free(gj); *files = sh; *n_files = ns; return 0; }
            *files = (char **)calloc(1, sizeof(char *));
            (*files)[0] = gj; *n_files = 1; return 0;
        }
    }
    {
        char *mainp = NULL;
        int tn = 0, tcap = 0;
        scan_gguf(model, 2, &list, &tn, &tcap);
        if (tn > 0) {
            qsort(list, (size_t)tn, sizeof(char *), cmp_str);
            mainp = strdup(list[0]);
            for (int i = 0; i < tn; i++) free(list[i]);
            free(list);
        }
        if (!mainp) { snprintf(err, errlen, "no .gguf found under %s", model); return -1; }
        {
            char **sh = NULL; int ns = 0;
            if (expand_shards(mainp, &sh, &ns)) { free(mainp); *files = sh; *n_files = ns; return 0; }
            *files = (char **)calloc(1, sizeof(char *));
            (*files)[0] = mainp; *n_files = 1; return 0;
        }
    }
}

/* ---- shard parsing ------------------------------------------------------- */
static int add_shard(q4_model *m, const char *path, char *err, size_t errlen)
{
    int fd;
    struct stat st;
    uint8_t *map;
    cur c;
    uint32_t ver;
    uint64_t nt, nkv, i;
    uint32_t alignment = 32;
    int nextn = 0;
    uint64_t meta_begin;
    q4_cfg *cfg = &m->cfg;
    int cfg_init_done = m->n_maps > 0;

    fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, errlen, "cannot open %s: %s", path, strerror(errno)); return -1; }
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        snprintf(err, errlen, "bad file %s", path); close(fd); return -1;
    }
    map = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { snprintf(err, errlen, "mmap failed for %s", path); return -1; }

    c.p = map; c.end = map + st.st_size; c.bad = 0;
    if (memcmp(c.p, "GGUF", 4) != 0) { snprintf(err, errlen, "%s: not a GGUF file", path); munmap(map, (size_t)st.st_size); return -1; }
    c.p += 4;
    ver = u32(&c);
    if (ver < 2 || ver > 3) { snprintf(err, errlen, "%s: unsupported GGUF version %u", path, ver); munmap(map, (size_t)st.st_size); return -1; }
    nt = u64(&c); nkv = u64(&c);
    if (!cfg_init_done) cfg_defaults(cfg);

    for (i = 0; i < nkv && !c.bad; i++) {
        char *key = rstr(&c, NULL);
        uint32_t vt = u32(&c);
        if (!key) break;
        if (vt == 9) {
            if (!strcmp(key, "qwen4exp.ple.head_offsets")) {
                read_int_array(&c, m->ple_off, 64, NULL);
            } else if (!strcmp(key, "qwen4exp.ple.head_vocab_sizes")) {
                read_int_array(&c, m->ple_size, 64, NULL);
            } else if (!strcmp(key, "qwen4exp.ple.layer_multipliers")) {
                read_int_array(&c, m->ple_mult, 8, NULL);
            } else if (!strcmp(key, "qwen4exp.ple.layers")) {
                uint64_t vals[8] = {0}; int cnt = 0;
                read_int_array(&c, vals, 8, &cnt);
                if (cnt > 0) cfg->ple_layer = (int)vals[0];
            } else {
                skip_array(&c);
            }
        } else if (vt == 8) {
            uint64_t l = u64(&c); skip(&c, l);
        } else {
            double v = scalar_value(&c, vt);
            if (!strcmp(key, "general.alignment")) { alignment = (uint32_t)v; }
            else if (!strcmp(key, "qwen4exp.block_count")) cfg->n_layer = (int)v;
            else if (!strcmp(key, "qwen4exp.nextn_predict_layers")) nextn = (int)v;
            else if (!strcmp(key, "qwen4exp.embedding_length")) cfg->n_embd = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.head_count")) cfg->q_heads = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.head_count_kv")) cfg->kv_heads = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.key_length")) cfg->head_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.value_length")) cfg->head_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.rope.freq_base")) cfg->rope_theta = (float)v;
            else if (!strcmp(key, "qwen4exp.rope.dimension_count")) cfg->rope_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon")) cfg->rms_eps = (float)v;
            else if (!strcmp(key, "qwen4exp.context_length")) cfg->ctx_max = (int)v;
            else if (!strcmp(key, "qwen4exp.expert_count")) cfg->n_expert = (int)v;
            else if (!strcmp(key, "qwen4exp.expert_used_count")) cfg->expert_used = (int)v;
            else if (!strcmp(key, "qwen4exp.expert_feed_forward_length")) cfg->moe_ff = (int)v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.count")) cfg->hc = (int)v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.low_rank")) cfg->hc_rank = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.head_count")) cfg->idx_heads = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.key_length")) cfg->idx_head_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.top_k")) cfg->sparse_budget = (int)v;
            else if (!strcmp(key, "qwen4exp.attention.full_attention_interval")) cfg->idx_kpool = (int)v;
            else if (!strcmp(key, "qwen4exp.ssm.group_count")) cfg->gdn_qk_heads = (int)v;
            else if (!strcmp(key, "qwen4exp.ssm.state_size")) cfg->gdn_head_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.ssm.inner_size")) cfg->gdn_v_heads = (int)v / cfg->gdn_head_dim;
            else if (!strcmp(key, "qwen4exp.ssm.conv_kernel")) cfg->gdn_conv = (int)v;
            else if (!strcmp(key, "qwen4exp.ple.ngram_size")) cfg->ple_ngram = (int)v;
            else if (!strcmp(key, "qwen4exp.ple.heads_per_ngram")) cfg->ple_per = (int)v;
            else if (!strcmp(key, "qwen4exp.embedding_length_per_layer_input")) cfg->ple_head_dim = (int)v;
            else if (!strcmp(key, "qwen4exp.ple.eos_token_id") ||
                     !strcmp(key, "tokenizer.ggml.eos_token_id")) cfg->token_eos = (int)v;
        }
        free(key);
    }
    if (c.bad) { snprintf(err, errlen, "%s: malformed metadata", path); munmap(map, (size_t)st.st_size); return -1; }
    if (!cfg_init_done && nextn > 0 && cfg->n_layer > nextn) cfg->n_layer -= nextn;

    meta_begin = (uint64_t)(c.p - map);

    /* tensor table */
    {
        q4_tensor *nts = (q4_tensor *)realloc(m->tensors,
                            (size_t)(m->n_tensors + (int)nt) * sizeof(q4_tensor));
        uint64_t data_start;
        int idx = 0;
        if (!nts) { snprintf(err, errlen, "out of memory"); munmap(map, (size_t)st.st_size); return -1; }
        m->tensors = nts;
        for (i = 0; i < nt && !c.bad; i++) {
            q4_tensor *t = &m->tensors[m->n_tensors + idx];
            memset(t, 0, sizeof(*t));
            {
                char *nm = rstr(&c, NULL);
                if (!nm) break;
                snprintf(t->name, sizeof(t->name), "%s", nm);
                free(nm);
            }
            t->ndim = (int)u32(&c);
            if (t->ndim < 0 || t->ndim > 4) { c.bad = 1; break; }
            for (int d = 0; d < 4; d++) t->ne[d] = d < t->ndim ? u64(&c) : 1;
            t->type = (int)u32(&c);
            t->data = NULL; /* offset resolved below */
            t->nbytes = u64(&c); /* temporarily store offset */
            idx++;
        }
        if (c.bad) { snprintf(err, errlen, "%s: malformed tensor table", path); munmap(map, (size_t)st.st_size); return -1; }
        data_start = ((uint64_t)(c.p - map) + alignment - 1) / alignment * alignment;
        for (int k = 0; k < idx; k++) {
            q4_tensor *t = &m->tensors[m->n_tensors + k];
            uint64_t off = t->nbytes;
            uint64_t rows = (uint64_t)t->ne[1] * t->ne[2] * t->ne[3];
            uint64_t rb = q4_row_bytes(t->type, (int)t->ne[0]);
            t->nbytes = rb ? rows * rb : 0;
            if (rb == 0 || (t->type >= Q4_Q8_0 && (t->ne[0] % q4_block_size(t->type)) != 0)) {
                snprintf(err, errlen, "%s: unsupported tensor type %d for %s", path, t->type, t->name);
                munmap(map, (size_t)st.st_size); return -1;
            }
            if (off > (uint64_t)st.st_size || data_start + off > (uint64_t)st.st_size ||
                t->nbytes > (uint64_t)st.st_size - (data_start + off)) {
                snprintf(err, errlen, "%s: tensor %s out of range", path, t->name);
                munmap(map, (size_t)st.st_size); return -1;
            }
            t->data = map + data_start + off;
        }
        m->n_tensors += idx;
    }
    (void)meta_begin;
    m->maps = (void **)realloc(m->maps, (size_t)(m->n_maps + 1) * sizeof(void *));
    m->map_sizes = (size_t *)realloc(m->map_sizes, (size_t)(m->n_maps + 1) * sizeof(size_t));
    m->maps[m->n_maps] = map;
    m->map_sizes[m->n_maps] = (size_t)st.st_size;
    m->n_maps++;
    return 0;
}

const q4_tensor *q4_tensor_find(const q4_model *m, const char *name)
{
    for (int i = 0; i < m->n_tensors; i++)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    return NULL;
}

static int mat_from_tensor(q4_mat *mat, const q4_tensor *t)
{
    if (!t) return -1;
    mat->p = t->data;
    mat->type = t->type;
    mat->cols = (int)t->ne[0];
    mat->rows = (int)(t->ne[1] * t->ne[2] * t->ne[3]);
    return 0;
}

static const q4_tensor *need(const q4_model *m, const char *name, char *err, size_t errlen)
{
    const q4_tensor *t = q4_tensor_find(m, name);
    if (!t && err && errlen) snprintf(err, errlen, "missing tensor %s", name);
    return t;
}

static int bind_model(q4_model *m, char *err, size_t errlen)
{
    q4_cfg *c = &m->cfg;
    const q4_tensor *t;
    int l;
    char nm[128];

    t = need(m, "token_embd.weight", err, errlen);
    if (!t || mat_from_tensor(&m->tok_embd, t)) return -1;
    c->vocab = m->tok_embd.rows;
    if (c->ple_nheads <= 0) c->ple_nheads = c->ple_per * (c->ple_ngram - 1);

    t = q4_tensor_find(m, "output.weight");
    if (!t) t = q4_tensor_find(m, "token_embd.weight");
    if (!t || mat_from_tensor(&m->lm_head, t)) { snprintf(err, errlen, "missing output projection"); return -1; }

    t = need(m, "output_hc_norm.weight", err, errlen); if (!t) return -1;
    m->hc_head.norm = q4_load_vec(t, c->hc * c->n_embd);
    t = need(m, "output_hc_up.weight", err, errlen); if (!t) return -1;
    mat_from_tensor(&m->hc_head.up, t);
    t = need(m, "output_hc_down.weight", err, errlen); if (!t) return -1;
    mat_from_tensor(&m->hc_head.down, t);
    if (!m->hc_head.norm) { snprintf(err, errlen, "bad hc_head norm"); return -1; }

    t = need(m, "per_layer_token_embd.weight", err, errlen);
    if (t) mat_from_tensor(&m->ple_table, t);

    m->layers = (q4_layer *)calloc((size_t)c->n_layer, sizeof(q4_layer));
    if (!m->layers) { snprintf(err, errlen, "out of memory"); return -1; }

    for (l = 0; l < c->n_layer; l++) {
        q4_layer *L = &m->layers[l];
        L->is_linear = ((l % 4) != 3);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1;
        L->hc_attn.norm = q4_load_vec(t, c->hc * c->n_embd);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->hc_attn.up, t);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->hc_attn.down, t);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1;
        L->hc_ffn.norm = q4_load_vec(t, c->hc * c->n_embd);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->hc_ffn.up, t);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->hc_ffn.down, t);

        if (L->is_linear) {
            int per, rb;
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1;
            mat_from_tensor(&L->qk, t);
            per = L->qk.rows / 3;
            rb = (int)q4_row_bytes(t->type, t->ne[0]);
            L->qk.rows = per;
            L->v.p = t->data + (size_t)per * rb; L->v.type = t->type; L->v.cols = (int)t->ne[0]; L->v.rows = per;
            L->z.p = t->data + (size_t)2 * per * rb; L->z.type = t->type; L->z.cols = (int)t->ne[0]; L->z.rows = per;

            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1;
            mat_from_tensor(&L->b, t);
            per = L->b.rows / 2;
            rb = (int)q4_row_bytes(t->type, t->ne[0]);
            L->b.rows = per;
            L->a.p = t->data + (size_t)per * rb; L->a.type = t->type; L->a.cols = (int)t->ne[0]; L->a.rows = per;

            snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->out, t);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1;
            L->conv_w = q4_load_vec(t, (2 * c->gdn_qk_heads * c->gdn_head_dim + c->gdn_v_heads * c->gdn_head_dim) * c->gdn_conv);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->dt_bias = q4_load_vec(t, c->gdn_v_heads);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->alog = q4_load_vec(t, c->gdn_v_heads);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->gdn_norm = q4_load_vec(t, c->gdn_head_dim);
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->wq, t);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->wk, t);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->wv, t);
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->wo, t);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->idx_q, t);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->idx_k, t);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->sa_qnorm = q4_load_vec(t, c->head_dim);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->sa_knorm = q4_load_vec(t, c->head_dim);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->idx_qnorm = q4_load_vec(t, c->idx_head_dim);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->idx_knorm = q4_load_vec(t, c->idx_head_dim);
        }

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->router, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->sh_gate, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->sh_up, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->sh_down, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->e_gate, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->e_up, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->e_down, t);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", l);
        t = need(m, nm, err, errlen); if (!t) return -1; L->sh_gate_inp = q4_load_vec(t, c->n_embd);

        if (l == c->ple_layer) {
            snprintf(nm, sizeof(nm), "blk.%d.ple_key.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->ple_key, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple_value.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; mat_from_tensor(&L->ple_value, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_key.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->ple_norm_key = q4_load_vec(t, c->hc * c->n_embd);
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_query.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->ple_norm_query = q4_load_vec(t, c->hc * c->n_embd);
            snprintf(nm, sizeof(nm), "blk.%d.ple_norm_conv.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1; L->ple_norm_conv = q4_load_vec(t, c->hc * c->n_embd);
            snprintf(nm, sizeof(nm), "blk.%d.ple_conv1d.weight", l);
            t = need(m, nm, err, errlen); if (!t) return -1;
            L->ple_conv1d = q4_load_vec(t, c->hc * c->n_embd * 4);
        }
    }
    return 0;
}

static int add_owned(q4_model *m, uint8_t *p)
{
    if (m->n_owned == m->cap_owned) {
        int cap = m->cap_owned ? m->cap_owned * 2 : 32;
        uint8_t **v = (uint8_t **)realloc(m->owned, (size_t)cap * sizeof(*v));
        if (!v) return -1;
        m->owned = v; m->cap_owned = cap;
    }
    m->owned[m->n_owned++] = p;
    return 0;
}

static uint16_t f32_to_half(float f)
{
    uint32_t x, sign, exp, mant;
    int e;
    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000u;
    exp = (x >> 23) & 0xFFu;
    mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 1u : 0u));
    e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        mant >>= (unsigned)(14 - e);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    mant += 0x1000u;
    if (mant & 0x800000u) { mant = 0; e++; }
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (mant >> 13));
}

static void quantize_dense_mat(q4_model *m, q4_mat *mat)
{
    int rows = mat->rows, cols = mat->cols, r, b, j;
    uint64_t old_rb;
    int new_rb;
    uint8_t *out;
    float row[Q4_ACT_MAXCOLS];
    if (!mat->p || rows <= 0 || cols <= 0 || cols % 32 || cols > Q4_ACT_MAXCOLS)
        return;
    if (mat->type != Q4_Q8_0 && mat->type != Q4_Q6_K && mat->type != Q4_Q5_K)
        return;
    old_rb = q4_row_bytes(mat->type, cols);
    new_rb = (cols / 32) * 20;
    out = (uint8_t *)malloc((size_t)rows * (size_t)new_rb);
    if (!out) return;
    if (add_owned(m, out) != 0) { free(out); return; }
    for (r = 0; r < rows; r++) {
        const uint8_t *src = mat->p + (size_t)r * (size_t)old_rb;
        uint8_t *dst = out + (size_t)r * (size_t)new_rb;
        q4_dequant_row(row, mat->type, src, cols);
        for (b = 0; b < cols / 32; b++) {
            const float *v = row + b * 32;
            float vmin = v[0], vmax = v[0], d;
            uint8_t *blk = dst + (size_t)b * 20;
            for (j = 1; j < 32; j++) {
                if (v[j] < vmin) vmin = v[j];
                if (v[j] > vmax) vmax = v[j];
            }
            d = (vmax - vmin) / 15.0f;
            if (d < 1e-12f) d = 1e-12f;
            blk[0] = (uint8_t)(f32_to_half(d) & 0xFF);
            blk[1] = (uint8_t)(f32_to_half(d) >> 8);
            blk[2] = (uint8_t)(f32_to_half(vmin) & 0xFF);
            blk[3] = (uint8_t)(f32_to_half(vmin) >> 8);
            for (j = 0; j < 16; j++) {
                int q0 = (int)lrintf((v[j] - vmin) / d);
                int q1 = (int)lrintf((v[j + 16] - vmin) / d);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                blk[4 + j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
    mat->p = out;
    mat->type = Q4_D32;
}

static void quantize_dense(q4_model *m)
{
    const char *e = getenv("QW4_DENSE_Q4");
    int do_hc, do_gdn, do_sa, do_sh;
    int l;
    if (!e) e = "gdn";
    if (e[0] == '0') return;
    if (strcmp(e, "all") == 0) {
        do_hc = do_gdn = do_sa = do_sh = 1;
    } else {
        do_hc = strstr(e, "hc") != NULL;
        do_gdn = strstr(e, "gdn") != NULL;
        do_sa = strstr(e, "sa") != NULL;
        do_sh = strstr(e, "sh") != NULL;
    }
    if (do_hc) {
        quantize_dense_mat(m, &m->hc_head.up);
        quantize_dense_mat(m, &m->hc_head.down);
    }
    for (l = 0; l < m->cfg.n_layer; l++) {
        q4_layer *L = &m->layers[l];
        if (do_hc) {
            quantize_dense_mat(m, &L->hc_attn.up);
            quantize_dense_mat(m, &L->hc_attn.down);
            quantize_dense_mat(m, &L->hc_ffn.up);
            quantize_dense_mat(m, &L->hc_ffn.down);
        }
        if (L->is_linear) {
            if (do_gdn) {
                quantize_dense_mat(m, &L->qk);
                quantize_dense_mat(m, &L->v);
                quantize_dense_mat(m, &L->a);
                quantize_dense_mat(m, &L->b);
                quantize_dense_mat(m, &L->z);
                quantize_dense_mat(m, &L->out);
            }
        } else if (do_sa) {
            quantize_dense_mat(m, &L->wq);
            quantize_dense_mat(m, &L->wk);
            quantize_dense_mat(m, &L->wv);
            quantize_dense_mat(m, &L->wo);
            quantize_dense_mat(m, &L->idx_q);
            quantize_dense_mat(m, &L->idx_k);
        }
        if (do_sh) {
            quantize_dense_mat(m, &L->sh_gate);
            quantize_dense_mat(m, &L->sh_up);
            quantize_dense_mat(m, &L->sh_down);
        }
    }
}

int q4_model_load(const char *path, q4_model *m, char *err, size_t errlen)
{
    char **files = NULL;
    int n = 0, i;
    memset(m, 0, sizeof(*m));
    if (err && errlen) err[0] = 0;
    if (resolve_files(path, &files, &n, err, errlen) != 0) return -1;
    for (i = 0; i < n; i++) {
        if (add_shard(m, files[i], err, errlen) != 0) {
            for (int j = 0; j < n; j++) free(files[j]);
            free(files);
            q4_model_free(m);
            return -1;
        }
        free(files[i]);
    }
    free(files);
    /* The file declares block_count including the MTP block. Find the highest
     * normal decoder block from the tensor names and cap there. */
    {
        int maxl = -1;
        for (i = 0; i < m->n_tensors; i++) {
            if (!strncmp(m->tensors[i].name, "blk.", 4)) {
                int l = atoi(m->tensors[i].name + 4);
                if (strstr(m->tensors[i].name, ".nextn.")) continue;
                if (l > maxl) maxl = l;
            }
        }
        if (maxl >= 0 && maxl + 1 < m->cfg.n_layer) m->cfg.n_layer = maxl + 1;
        if (m->cfg.n_layer > 40 && maxl >= 0) m->cfg.n_layer = maxl; /* drop MTP block */
    }
    if (bind_model(m, err, errlen) != 0) { q4_model_free(m); return -1; }
    quantize_dense(m);
    return 0;
}

void q4_model_free(q4_model *m)
{
    if (!m) return;
    for (int i = 0; i < m->n_maps; i++)
        if (m->maps[i]) munmap(m->maps[i], m->map_sizes[i]);
    free(m->maps); free(m->map_sizes);
    for (int i = 0; i < m->n_owned; i++) free(m->owned[i]);
    free(m->owned);
    free(m->tensors); free(m->layers);
    memset(m, 0, sizeof(*m));
}
