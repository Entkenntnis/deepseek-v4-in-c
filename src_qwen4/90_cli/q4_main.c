/* SPDX-License-Identifier: Apache-2.0 */
/* q4_main.c - CLI, line protocol and generation loop. */
#include "q4.h"
#include "q4_internal.h"
#include "q4_vk.h"

#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static volatile sig_atomic_t g_cancel = 0;
static void on_cancel(int sig) { (void)sig; g_cancel = 1; }

#ifdef _OPENMP
/* OpenMP has no portable setter API for the wait policy, thread binding or
 * places.  GCC's libgomp (and most other runtimes) reads these ICVs from the
 * environment before main(), so install defaults and re-exec once before any
 * OpenMP region is created.  Explicit user overrides are left untouched. */
static int q4_set_omp_default(const char *name, const char *value)
{
    const char *cur = getenv(name);
    if (cur && cur[0]) return 0;
    return setenv(name, value, 1) == 0;
}

static void q4_apply_omp_defaults(int argc, char **argv)
{
    const char *done = getenv("QW4_OMP_DEFAULTS_APPLIED");
    const char *user_bind = getenv("OMP_PROC_BIND");
    int changed = 0;
    (void)argc;
    if (done && done[0]) return;
    /* libgomp binds the main thread to one place before main() when
     * OMP_PROC_BIND is set at startup.  Re-execing after that would inherit
     * the single-CPU mask, so let an explicit binding take full control. */
    if (user_bind && user_bind[0]) return;
    changed |= q4_set_omp_default("OMP_PROC_BIND", "close");
    changed |= q4_set_omp_default("OMP_PLACES", "cores");
    /* Use a finite spin instead of OMP_WAIT_POLICY=active (which spins
     * forever).  This keeps back-to-back decode parallel regions fast, but
     * lets workers sleep while the GPU prefills or the server waits for the
     * next request.  An explicit GOMP_SPINCOUNT or OMP_WAIT_POLICY wins. */
    {
        const char *spin = getenv("GOMP_SPINCOUNT");
        const char *wait = getenv("OMP_WAIT_POLICY");
        if ((!spin || !spin[0]) && (!wait || !wait[0]))
            changed |= q4_set_omp_default("GOMP_SPINCOUNT", "1000000");
    }
    if (!changed) return;
    if (setenv("QW4_OMP_DEFAULTS_APPLIED", "1", 1) != 0) return;
#ifdef __linux__
    execv("/proc/self/exe", argv);
#endif
    execvp(argv[0], argv);
    /* If exec fails, continue without the defaults instead of failing. */
}
#endif

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void emit_error(const char *fmt, ...)
{
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    fputs("error msg=hex:", stdout);
    for (const unsigned char *p = (const unsigned char *)msg; *p; p++)
        printf("%02x", *p);
    fputc('\n', stdout);
    fflush(stdout);
}

static int parse_ints(const char *s, int **out, int *n_out)
{
    int n = 0, cap = 16;
    int *a;
    if (!s) return -1;
    a = (int *)malloc((size_t)cap * sizeof(int));
    if (!a) return -1;
    if (!strcmp(s, "-1")) { *out = a; *n_out = 0; return 0; }
    {
        const char *p = s;
        while (*p) {
            char *end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p || v < 0 || v > 0x7fffffffL) { free(a); return -1; }
            if (n == cap) {
                cap *= 2;
                a = (int *)realloc(a, (size_t)cap * sizeof(int));
                if (!a) return -1;
            }
            a[n++] = (int)v;
            p = end;
            if (*p == ',') p++;
            else if (*p) { free(a); return -1; }
        }
    }
    *out = a; *n_out = n;
    return 0;
}

static int is_eos(int tok, const int *eos, int neos)
{
    for (int i = 0; i < neos; i++) if (tok == eos[i]) return 1;
    return 0;
}

typedef struct {
    double start;
    double last_emit;
    int base;
    int total;
} prefill_progress_ctx;

static void print_prefill_progress(double elapsed, int done, int total,
                                   int layer, int layers)
{
    if (layers > 0)
        printf("prefill done=%d total=%d elapsed=%.4f layer=%d layers=%d\n",
               done, total, elapsed, layer, layers);
    else
        printf("prefill done=%d total=%d elapsed=%.4f\n", done, total, elapsed);
    fflush(stdout);
}

static void on_prefill_layer(void *ud, int layer, int layers,
                             int done_tokens, int total_tokens)
{
    prefill_progress_ctx *p = (prefill_progress_ctx *)ud;
    double elapsed;
    int done;
    (void)total_tokens;
    done = p->base + done_tokens;
    if (done >= p->total) return;
    elapsed = now_sec() - p->start;
    if (elapsed - p->last_emit < 0.05) return;
    print_prefill_progress(elapsed, done, p->total, layer, layers);
    p->last_emit = elapsed;
}

static void run_generate(q4_state *s, q4_prefix_cache *pc, q4_vk *vk, char *args)
{
    const q4_model *m = s->m;
    int *tokens = NULL, nt = 0, *eos = NULL, neos = 0;
    int gen = 128, top_k = 20, system_len = 0;
    float temp = 0.7f, top_p = 0.95f;
    uint64_t seed = 42;
    char *save = NULL, *tok;
    int rc = 0, generated = 0, cached = 0, saved_system = 0;
    int system_cache;
    const char *cache_src = "none";
    const char *reason = "length";
    double t0, t_prefill, prefill_elapsed;

    for (tok = strtok_r(args, " \t\r\n", &save); tok; tok = strtok_r(NULL, " \t\r\n", &save)) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = 0;
        const char *k = tok, *v = eq + 1;
        if (!strcmp(k, "tokens")) { if (parse_ints(v, &tokens, &nt) != 0) rc = -1; }
        else if (!strcmp(k, "gen")) gen = atoi(v);
        else if (!strcmp(k, "eos")) { if (parse_ints(v, &eos, &neos) != 0) rc = -1; }
        else if (!strcmp(k, "temp")) temp = (float)atof(v);
        else if (!strcmp(k, "top_p")) top_p = (float)atof(v);
        else if (!strcmp(k, "top_k")) top_k = atoi(v);
        else if (!strcmp(k, "seed")) seed = strtoull(v, NULL, 10);
        else if (!strcmp(k, "system_len")) system_len = atoi(v);
    }
    if (rc != 0 || !tokens || nt <= 0) {
        emit_error("generate needs a non-empty tokens= list");
        free(tokens); free(eos);
        return;
    }
    if (gen < 0) gen = 0;
    if (gen > 100000) gen = 100000;
    if (s->ctx < nt + gen) gen = s->ctx - nt;
    if (gen < 0) gen = 0;
    if (system_len < 0 || system_len > nt) system_len = 0;
    /* Tiny chat-template headers are not worth a cache slot or an extra
     * prefill chunk (which would force another weight pass on the GPU). */
    system_cache = system_len;
    if (system_cache < 128 || system_cache >= nt) system_cache = 0;

    t0 = now_sec();
    if (pc) q4_prefix_cache_apply(pc, s, tokens, nt, &cached, &cache_src);
    else q4_state_reset(s);
    if (cached < 0 || cached >= nt) {
        cached = 0;
        cache_src = "none";
        q4_state_reset(s);
    }
    g_cancel = 0;
    printf("start prompt_tokens=%d gen=%d cached_tokens=%d cache_source=%s\n",
           nt, gen, cached, cache_src);
    fflush(stdout);

    if (pc && system_cache > 0 && system_cache == cached && cached > 0) {
        q4_prefix_cache_store_disk(pc, s, tokens, system_cache);
        saved_system = 1;
    }

    /* Prefill throughput excludes cache restore and snapshot saves; total
     * request time (done elapsed/TTFT) still includes them. */
    t_prefill = now_sec();
    prefill_progress_ctx progress = { t_prefill, 0.0, cached, nt };

    if (s->prefill_batch <= 1 || s->batch_cap <= 0) {
        for (int i = cached; i < nt; i++) {
            int r = q4_forward(s, tokens[i], i == nt - 1);
            if (r != 0) {
                emit_error("prompt forward failed at token %d (pos=%d ctx=%d, rc=%d)", i, s->pos, s->ctx, r);
                free(tokens); free(eos);
                return;
            }
            if (pc && !saved_system && system_cache > 0 && i + 1 == system_cache) {
                double ts = now_sec();
                q4_prefix_cache_store_disk(pc, s, tokens, system_cache);
                t_prefill += now_sec() - ts;
                saved_system = 1;
            }
            printf("prefill done=%d total=%d elapsed=%.4f\n",
                   i + 1, nt, now_sec() - t_prefill);
            fflush(stdout);
        }
    } else {
        int chunk = s->prefill_batch;
        int i = cached;
        while (i < nt) {
            int stop = nt;
            int n, want, r;
            if (pc && !saved_system && system_cache > i && system_cache < stop)
                stop = system_cache;
            n = stop - i;
            if (n > chunk) n = chunk;
            want = (i + n == nt);
            progress.base = i;
            progress.start = t_prefill;
            if (vk) r = q4_vk_prefill_chunk(vk, s, tokens + i, n, want,
                                             on_prefill_layer, &progress);
            else r = q4_prefill_chunk(s, tokens + i, n, want,
                                      on_prefill_layer, &progress);
            if (r != 0) {
                emit_error("prompt prefill failed at token %d (pos=%d ctx=%d, rc=%d)", i, s->pos, s->ctx, r);
                free(tokens); free(eos);
                return;
            }
            i += n;
            if (pc && !saved_system && system_cache > 0 && i == system_cache) {
                double ts = now_sec();
                q4_prefix_cache_store_disk(pc, s, tokens, system_cache);
                t_prefill += now_sec() - ts;
                saved_system = 1;
            }
            print_prefill_progress(now_sec() - t_prefill, i, nt, 0, 0);
        }
    }

    prefill_elapsed = now_sec() - t_prefill;
    if (pc) q4_prefix_cache_store_ram(pc, s, tokens, nt);
    printf("prefill_done elapsed=%.4f\n", prefill_elapsed);
    fflush(stdout);

    {
        uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
        while (generated < gen) {
            int next;
            if (g_cancel) { reason = "cancel"; break; }
            next = q4_sample_token(s->logits, m->cfg.vocab, temp, top_p, top_k, &rng);
            if (is_eos(next, eos, neos)) { reason = "eos"; break; }
            printf("token id=%d index=%d\n", next, generated);
            fflush(stdout);
            generated++;
            if (generated >= gen) { reason = "length"; break; }
            if (s->pos >= s->ctx) { reason = "length"; break; }
            if (q4_forward(s, next, 1) != 0) { reason = "length"; break; }
        }
    }
    printf("done prompt_tokens=%d generated=%d reason=%s elapsed=%.4f\n",
           nt, generated, reason, now_sec() - t0);
    fflush(stdout);
    free(tokens); free(eos);
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *prefix_dir = NULL;
    int ctx = 65536, threads = 0, prefill_batch = 1024, prefix_slots = 3;
    char err[512];
    q4_model model;
    q4_state *state;
    q4_prefix_cache *prefix_cache = NULL;
    q4_vk *vk = NULL;
#ifdef Q4_ENABLE_VK
    int want_vk = 1, require_vk = 0;
#else
    int want_vk = 0, require_vk = 0;
#endif
    char *line = NULL;
    size_t cap = 0;
    ssize_t nread;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-batch") && i + 1 < argc) prefill_batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefix-cache-dir") && i + 1 < argc) prefix_dir = argv[++i];
        else if (!strcmp(argv[i], "--prefix-cache-slots") && i + 1 < argc) prefix_slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vk-prefill")) { want_vk = 1; require_vk = 1; }
        else if (!strcmp(argv[i], "--no-vk-prefill")) want_vk = 0;
        else if (!strcmp(argv[i], "--help")) {
            printf("usage: %s --model <dir-or-gguf> [--ctx N] [--threads N] [--prefill-batch N]"
                   " [--prefix-cache-dir DIR] [--prefix-cache-slots N]"
                   " [--vk-prefill|--no-vk-prefill]\n", argv[0]);
            return 0;
        }
    }
    if (!model_path) { fprintf(stderr, "qwen4: --model is required\n"); return 2; }
    if (ctx <= 0) ctx = 65536;
    if (prefill_batch < 1) prefill_batch = 1;
#ifdef _OPENMP
    q4_apply_omp_defaults(argc, argv);
    omp_set_dynamic(0);
    if (threads > 0) omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    signal(SIGUSR1, on_cancel);

    if (q4_model_load(model_path, &model, err, sizeof(err)) != 0) {
        fprintf(stderr, "qwen4: load failed: %s\n", err);
        emit_error("model load failed: %s", err);
        return 1;
    }
    state = q4_state_new(&model, ctx, threads, prefill_batch, err, sizeof(err));
    if (!state) {
        fprintf(stderr, "qwen4: state failed: %s\n", err);
        emit_error("state allocation failed: %s", err);
        q4_model_free(&model);
        return 1;
    }
    if (want_vk) {
        if (q4_vk_init(&vk, &model, ctx, prefill_batch, err, sizeof(err)) != 0) {
            if (require_vk) {
                fprintf(stderr, "qwen4: Vulkan prefill unavailable: %s\n", err);
                q4_state_free(state);
                q4_model_free(&model);
                return 1;
            }
            fprintf(stderr, "qwen4: Vulkan prefill unavailable (%s); using CPU prefill\n", err);
        } else {
            fprintf(stderr, "qwen4: VK prefill enabled\n");
        }
    }
    if (prefix_dir && *prefix_dir) {
        prefix_cache = q4_prefix_cache_new(state, prefix_dir, prefix_slots);
        if (!prefix_cache)
            fprintf(stderr, "qwen4: prefix cache unavailable, continuing without it\n");
    }
    printf("ready ctx=%d layers=%d\n", ctx, model.cfg.n_layer);
    fflush(stdout);

    while ((nread = getline(&line, &cap, stdin)) >= 0) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        p[strcspn(p, "\r\n")] = 0;
        if (!*p) continue;
        if (!strncmp(p, "generate", 8) && (p[8] == ' ' || p[8] == 0)) {
            run_generate(state, prefix_cache, vk, p + 8);
        } else if (!strcmp(p, "reset")) {
            q4_state_reset(state);
        } else if (!strcmp(p, "ping")) {
            printf("pong\n"); fflush(stdout);
        } else if (!strcmp(p, "quit")) {
            break;
        } else {
            emit_error("unknown command");
        }
    }
    free(line);
    q4_prefix_cache_free(prefix_cache);
    q4_vk_free(vk);
    q4_state_free(state);
    q4_model_free(&model);
    return 0;
}
