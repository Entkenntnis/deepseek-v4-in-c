/* SPDX-License-Identifier: Apache-2.0 */
/* q4_gemv.c - scalar row dot plus an OpenMP-over-rows matvec. */
#include "q4.h"

#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define Q4_BATCH_TILE 64
#define Q4_BATCH_MAXCOLS 8192
#define Q4_GEMM_KBLOCK 2048

static inline float q4_dot_f32(const float *a, const float *b, int n)
{
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                               _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
    {
        __m256 acc = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        float sum = _mm_cvtss_f32(s);
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }
#else
    float acc = 0.0f;
    int i;
    for (i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
#endif
}

#if defined(__AVX2__)
static inline void q4_dot_2rows(
    const float *b0, const float *b1,
    const float *const *a, int nt,
    int n, float *o0, float *o1)
{
    int i = 0;
    if (nt == 4) {
        const float *a0 = a[0], *a1 = a[1], *a2 = a[2], *a3 = a[3];
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 w0 = _mm256_loadu_ps(b0 + i);
            __m256 w1 = _mm256_loadu_ps(b1 + i);
            __m256 x = _mm256_loadu_ps(a0 + i);
            c00 = _mm256_fmadd_ps(x, w0, c00); c10 = _mm256_fmadd_ps(x, w1, c10);
            x = _mm256_loadu_ps(a1 + i);
            c01 = _mm256_fmadd_ps(x, w0, c01); c11 = _mm256_fmadd_ps(x, w1, c11);
            x = _mm256_loadu_ps(a2 + i);
            c02 = _mm256_fmadd_ps(x, w0, c02); c12 = _mm256_fmadd_ps(x, w1, c12);
            x = _mm256_loadu_ps(a3 + i);
            c03 = _mm256_fmadd_ps(x, w0, c03); c13 = _mm256_fmadd_ps(x, w1, c13);
        }
        __m256 cs[8] = { c00, c01, c02, c03, c10, c11, c12, c13 };
        for (int t = 0; t < 8; t++) {
            __m128 lo = _mm256_castps256_ps128(cs[t]);
            __m128 hi = _mm256_extractf128_ps(cs[t], 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            if (t < 4) o0[t] = _mm_cvtss_f32(s);
            else o1[t - 4] = _mm_cvtss_f32(s);
        }
    } else if (nt == 2) {
        const float *a0 = a[0], *a1 = a[1];
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 w0 = _mm256_loadu_ps(b0 + i);
            __m256 w1 = _mm256_loadu_ps(b1 + i);
            __m256 x = _mm256_loadu_ps(a0 + i);
            c00 = _mm256_fmadd_ps(x, w0, c00); c10 = _mm256_fmadd_ps(x, w1, c10);
            x = _mm256_loadu_ps(a1 + i);
            c01 = _mm256_fmadd_ps(x, w0, c01); c11 = _mm256_fmadd_ps(x, w1, c11);
        }
        __m256 cs[4] = { c00, c01, c10, c11 };
        for (int t = 0; t < 4; t++) {
            __m128 lo = _mm256_castps256_ps128(cs[t]);
            __m128 hi = _mm256_extractf128_ps(cs[t], 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            if (t < 2) o0[t] = _mm_cvtss_f32(s);
            else o1[t - 2] = _mm_cvtss_f32(s);
        }
    } else {
        const float *a0 = a[0];
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 w0 = _mm256_loadu_ps(b0 + i);
            __m256 w1 = _mm256_loadu_ps(b1 + i);
            __m256 x = _mm256_loadu_ps(a0 + i);
            c0 = _mm256_fmadd_ps(x, w0, c0);
            c1 = _mm256_fmadd_ps(x, w1, c1);
        }
        __m256 cs[2] = { c0, c1 };
        for (int t = 0; t < 2; t++) {
            __m128 lo = _mm256_castps256_ps128(cs[t]);
            __m128 hi = _mm256_extractf128_ps(cs[t], 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            if (t == 0) o0[0] = _mm_cvtss_f32(s);
            else o1[0] = _mm_cvtss_f32(s);
        }
    }
    for (int j = i; j < n; j++) {
        float w0 = b0[j], w1 = b1[j];
        for (int t = 0; t < nt; t++) {
            o0[t] += a[t][j] * w0;
            o1[t] += a[t][j] * w1;
        }
    }
}

static inline void q4_dot_f32x8(const float *a0, const float *a1,
                                const float *a2, const float *a3,
                                const float *a4, const float *a5,
                                const float *a6, const float *a7,
                                const float *b, int n, float out[8])
{
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps();
    __m256 c6 = _mm256_setzero_ps(), c7 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 w = _mm256_loadu_ps(b + i);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), w, c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), w, c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), w, c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), w, c3);
        c4 = _mm256_fmadd_ps(_mm256_loadu_ps(a4 + i), w, c4);
        c5 = _mm256_fmadd_ps(_mm256_loadu_ps(a5 + i), w, c5);
        c6 = _mm256_fmadd_ps(_mm256_loadu_ps(a6 + i), w, c6);
        c7 = _mm256_fmadd_ps(_mm256_loadu_ps(a7 + i), w, c7);
    }
    {
        __m256 cs[8];
        cs[0] = c0; cs[1] = c1; cs[2] = c2; cs[3] = c3;
        cs[4] = c4; cs[5] = c5; cs[6] = c6; cs[7] = c7;
        for (int t = 0; t < 8; t++) {
            __m128 lo = _mm256_castps256_ps128(cs[t]);
            __m128 hi = _mm256_extractf128_ps(cs[t], 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            out[t] = _mm_cvtss_f32(s);
        }
        for (int j = i; j < n; j++) {
            float w = b[j];
            out[0] += a0[j] * w; out[1] += a1[j] * w;
            out[2] += a2[j] * w; out[3] += a3[j] * w;
            out[4] += a4[j] * w; out[5] += a5[j] * w;
            out[6] += a6[j] * w; out[7] += a7[j] * w;
        }
    }
}

static inline void q4_dot_f32x4(const float *a0, const float *a1,
                                const float *a2, const float *a3,
                                const float *b, int n, float out[4])
{
    __m256 c0a = _mm256_setzero_ps(), c0b = _mm256_setzero_ps();
    __m256 c1a = _mm256_setzero_ps(), c1b = _mm256_setzero_ps();
    __m256 c2a = _mm256_setzero_ps(), c2b = _mm256_setzero_ps();
    __m256 c3a = _mm256_setzero_ps(), c3b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_loadu_ps(b + i);
        __m256 w1 = _mm256_loadu_ps(b + i + 8);
        c0a = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), w0, c0a);
        c0b = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i + 8), w1, c0b);
        c1a = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), w0, c1a);
        c1b = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i + 8), w1, c1b);
        c2a = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), w0, c2a);
        c2b = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i + 8), w1, c2b);
        c3a = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), w0, c3a);
        c3b = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i + 8), w1, c3b);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 w0 = _mm256_loadu_ps(b + i);
        c0a = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), w0, c0a);
        c1a = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), w0, c1a);
        c2a = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), w0, c2a);
        c3a = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), w0, c3a);
    }
    {
        __m256 cs[4];
        cs[0] = _mm256_add_ps(c0a, c0b);
        cs[1] = _mm256_add_ps(c1a, c1b);
        cs[2] = _mm256_add_ps(c2a, c2b);
        cs[3] = _mm256_add_ps(c3a, c3b);
        for (int t = 0; t < 4; t++) {
            __m128 lo = _mm256_castps256_ps128(cs[t]);
            __m128 hi = _mm256_extractf128_ps(cs[t], 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            out[t] = _mm_cvtss_f32(s);
        }
        for (int j = i; j < n; j++) {
            out[0] += a0[j] * b[j];
            out[1] += a1[j] * b[j];
            out[2] += a2[j] * b[j];
            out[3] += a3[j] * b[j];
        }
    }
}
#endif


#if defined(__GNUC__)
static inline void q4_prefetch_row_bytes(const uint8_t *p, uint64_t rb)
{
    size_t off;
    for (off = 0; off < (size_t)rb; off += 64)
        __builtin_prefetch(p + off, 0, 1);
}

#endif

float q4_row_dot(const float *x, const q4_mat *m, int row)
{
    const uint8_t *p = m->p + (size_t)row * (size_t)q4_row_bytes(m->type, m->cols);
    int cols = m->cols;
    if (cols <= Q4_BATCH_MAXCOLS) {
        if (m->type == Q4_F32)
            return q4_dot_f32(x, (const float *)p, cols);
        if (m->type == Q4_Q8_0 || m->type == Q4_Q4_K ||
            m->type == Q4_Q5_K || m->type == Q4_Q6_K)
            return q4_dot_qrow(x, m->type, p, cols);
        {
            float rowbuf[Q4_BATCH_MAXCOLS];
            q4_dequant_row(rowbuf, m->type, p, cols);
            return q4_dot_f32(x, rowbuf, cols);
        }
    }
    {
        int bs = (int)q4_block_size(m->type);
        int bb = (int)(q4_row_bytes(m->type, bs));
        float tmp[256];
        int off;
        float acc = 0.0f;
        for (off = 0; off < cols; off += bs) {
            int n = cols - off < bs ? cols - off : bs;
            q4_dequant_row(tmp, m->type, p + (size_t)(off / bs) * (size_t)bb, n);
            acc += q4_dot_f32(x + off, tmp, n);
        }
        return acc;
    }
}

void q4_matvec_ex(float *out, const q4_mat *m, const float *x, int row0, int row1)
{
    int rows = row1 - row0, r;
    uint64_t rb = q4_row_bytes(m->type, m->cols);
    unsigned char scratch[Q4_ACT_SCRATCH_MAX];
    q4_act act;
    int use_act = q4_act_supported(m->type, m->cols);
    if (rows <= 0) return;
    if (use_act) q4_act_pack(&act, x, m->cols, scratch);
#ifdef _OPENMP
    if (rows >= 8)
#pragma omp parallel for schedule(guided,8)
#endif
    for (r = 0; r < rows; r++) {
#if defined(__GNUC__)
        if (rows >= 128 && rb > 0 && rb <= 4096 &&
            (size_t)(row0 + r + 2) < (size_t)row1) {
            q4_prefetch_row_bytes(m->p + (size_t)(row0 + r + 2) * (size_t)rb, rb);
        }
#endif
        out[r] = use_act ? q4_row_dot_act(&act, m, row0 + r)
                         : q4_row_dot(x, m, row0 + r);
    }
}

void q4_matvec(float *out, const q4_mat *m, const float *x)
{
    q4_matvec_ex(out, m, x, 0, m->rows);
}

#define Q4_BUNDLE_MAX_JOBS 8
void q4_matvec_bundle(const q4_matvec_job *jobs, int n_jobs)
{
    int j;
    q4_act acts[Q4_BUNDLE_MAX_JOBS];
    unsigned char scratch[Q4_BUNDLE_MAX_JOBS][Q4_ACT_SCRATCH_MAX];
    int use[Q4_BUNDLE_MAX_JOBS];
    if (!jobs || n_jobs <= 0) return;
    memset(use, 0, sizeof(use));
    for (j = 0; j < n_jobs && j < Q4_BUNDLE_MAX_JOBS; j++) {
        const q4_mat *m = jobs[j].m;
        if (!q4_act_supported(m->type, m->cols)) continue;
        if (q4_act_scratch_bytes(m->cols) > Q4_ACT_SCRATCH_MAX) continue;
        q4_act_pack(&acts[j], jobs[j].x, m->cols, scratch[j]);
        use[j] = 1;
    }
#ifdef _OPENMP
#pragma omp parallel
    {
        int jj;
        for (jj = 0; jj < n_jobs; jj++) {
            const q4_mat *m = jobs[jj].m;
            float *out = jobs[jj].out;
            const float *x = jobs[jj].x;
            int r, rows = m->rows;
            uint64_t rb = q4_row_bytes(m->type, m->cols);
            if (rows < 8) continue;
#pragma omp for schedule(guided, 8) nowait
            for (r = 0; r < rows; r++) {
#if defined(__GNUC__)
                if (rows >= 128 && rb > 0 && rb <= 4096 && (size_t)(r + 2) < (size_t)rows)
                    q4_prefetch_row_bytes(m->p + (size_t)(r + 2) * (size_t)rb, rb);
#endif
                out[r] = (jj < Q4_BUNDLE_MAX_JOBS && use[jj])
                             ? q4_row_dot_act(&acts[jj], m, r)
                             : q4_row_dot(x, m, r);
            }
        }
    }
#endif
    for (j = 0; j < n_jobs; j++) {
        const q4_mat *m = jobs[j].m;
        float *out = jobs[j].out;
        const float *x = jobs[j].x;
        int r, rows = m->rows;
        if (rows >= 8) continue;
        for (r = 0; r < rows; r++)
            out[r] = (j < Q4_BUNDLE_MAX_JOBS && use[j])
                         ? q4_row_dot_act(&acts[j], m, r)
                         : q4_row_dot(x, m, r);
    }
}

/* Batched matmul: dequantise each weight row once per token tile and reuse it
 * for TILE tokens. Per-token accumulation order is identical to q4_row_dot. */

static void matmul_batch_impl(float *out, const q4_mat *m, const float *x, int n_tok,
                              int row0, int nrows, int x_stride, int allow_omp)
{
    int cols = m->cols, t0;
    uint64_t row_bytes = q4_row_bytes(m->type, cols);
    if (n_tok <= 0 || nrows <= 0 || cols <= 0) return;
    if (cols > Q4_BATCH_MAXCOLS) {
        /* Fallback for unexpected wide matrices. */
        for (int t = 0; t < n_tok; t++)
            for (int rr = 0; rr < nrows; rr++)
                out[(size_t)t * nrows + rr] =
                    q4_row_dot(x + (size_t)t * x_stride, m, row0 + rr);
        return;
    }
    for (t0 = 0; t0 < n_tok; t0 += Q4_BATCH_TILE) {
        int ntt = n_tok - t0;
        int npairs = (nrows + 1) / 2;
        if (ntt > Q4_BATCH_TILE) ntt = Q4_BATCH_TILE;
#ifdef _OPENMP
#pragma omp parallel for schedule(guided,8) if(allow_omp && nrows >= 8)
#endif
        for (int rp = 0; rp < npairs; rp++) {
            int r = rp * 2;
#if defined(__AVX2__)
            if (r + 1 < nrows) {
                float buf0[Q4_GEMM_KBLOCK], buf1[Q4_GEMM_KBLOCK];
                float acc0[Q4_BATCH_TILE], acc1[Q4_BATCH_TILE];
                const uint8_t *p0 = m->p + (size_t)(row0 + r) * (size_t)row_bytes;
                const uint8_t *p1 = m->p + (size_t)(row0 + r + 1) * (size_t)row_bytes;
                int bs = (int)q4_block_size(m->type);
                uint64_t bb = q4_row_bytes(m->type, bs);
                int tt, kb;
                for (tt = 0; tt < ntt; tt++) { acc0[tt] = 0.0f; acc1[tt] = 0.0f; }
                for (kb = 0; kb < cols; kb += Q4_GEMM_KBLOCK) {
                    int n = cols - kb;
                    uint64_t coff = (uint64_t)(kb / bs) * bb;
                    if (n > Q4_GEMM_KBLOCK) n = Q4_GEMM_KBLOCK;
                    q4_dequant_row(buf0, m->type, p0 + coff, n);
                    q4_dequant_row(buf1, m->type, p1 + coff, n);
                    tt = 0;
                    for (; tt + 4 <= ntt; tt += 4) {
                        const float *a[4] = {
                            x + (size_t)(t0 + tt + 0) * (size_t)x_stride + kb,
                            x + (size_t)(t0 + tt + 1) * (size_t)x_stride + kb,
                            x + (size_t)(t0 + tt + 2) * (size_t)x_stride + kb,
                            x + (size_t)(t0 + tt + 3) * (size_t)x_stride + kb
                        };
                        float o0[4], o1[4];
                        q4_dot_2rows(buf0, buf1, a, 4, n, o0, o1);
                        for (int g = 0; g < 4; g++) {
                            acc0[tt + g] += o0[g];
                            acc1[tt + g] += o1[g];
                        }
                    }
                    for (; tt + 2 <= ntt; tt += 2) {
                        const float *a[2] = {
                            x + (size_t)(t0 + tt + 0) * (size_t)x_stride + kb,
                            x + (size_t)(t0 + tt + 1) * (size_t)x_stride + kb
                        };
                        float o0[2], o1[2];
                        q4_dot_2rows(buf0, buf1, a, 2, n, o0, o1);
                        for (int g = 0; g < 2; g++) {
                            acc0[tt + g] += o0[g];
                            acc1[tt + g] += o1[g];
                        }
                    }
                    for (; tt < ntt; tt++) {
                        const float *a[1] = {
                            x + (size_t)(t0 + tt) * (size_t)x_stride + kb
                        };
                        float o0[1], o1[1];
                        q4_dot_2rows(buf0, buf1, a, 1, n, o0, o1);
                        acc0[tt] += o0[0];
                        acc1[tt] += o1[0];
                    }
                }
                for (tt = 0; tt < ntt; tt++) {
                    size_t base = (size_t)(t0 + tt) * (size_t)nrows;
                    out[base + (size_t)r] = acc0[tt];
                    out[base + (size_t)r + 1] = acc1[tt];
                }
                r += 2;
                continue;
            }
#endif
            {
                float row[Q4_BATCH_MAXCOLS];
                const uint8_t *p = m->p + (size_t)(row0 + r) * (size_t)row_bytes;
                int tt;
                q4_dequant_row(row, m->type, p, cols);
                tt = 0;
#if defined(__AVX2__)
                for (; tt + 8 <= ntt; tt += 8) {
                    const float *a0 = x + (size_t)(t0 + tt + 0) * (size_t)x_stride;
                    const float *a1 = x + (size_t)(t0 + tt + 1) * (size_t)x_stride;
                    const float *a2 = x + (size_t)(t0 + tt + 2) * (size_t)x_stride;
                    const float *a3 = x + (size_t)(t0 + tt + 3) * (size_t)x_stride;
                    const float *a4 = x + (size_t)(t0 + tt + 4) * (size_t)x_stride;
                    const float *a5 = x + (size_t)(t0 + tt + 5) * (size_t)x_stride;
                    const float *a6 = x + (size_t)(t0 + tt + 6) * (size_t)x_stride;
                    const float *a7 = x + (size_t)(t0 + tt + 7) * (size_t)x_stride;
                    float o[8];
                    q4_dot_f32x8(a0, a1, a2, a3, a4, a5, a6, a7, row, cols, o);
                    for (int g = 0; g < 8; g++)
                        out[(size_t)(t0 + tt + g) * (size_t)nrows + (size_t)r] = o[g];
                }
                for (; tt + 4 <= ntt; tt += 4) {
                    const float *a0 = x + (size_t)(t0 + tt + 0) * (size_t)x_stride;
                    const float *a1 = x + (size_t)(t0 + tt + 1) * (size_t)x_stride;
                    const float *a2 = x + (size_t)(t0 + tt + 2) * (size_t)x_stride;
                    const float *a3 = x + (size_t)(t0 + tt + 3) * (size_t)x_stride;
                    float o[4];
                    q4_dot_f32x4(a0, a1, a2, a3, row, cols, o);
                    out[(size_t)(t0 + tt + 0) * (size_t)nrows + (size_t)r] = o[0];
                    out[(size_t)(t0 + tt + 1) * (size_t)nrows + (size_t)r] = o[1];
                    out[(size_t)(t0 + tt + 2) * (size_t)nrows + (size_t)r] = o[2];
                    out[(size_t)(t0 + tt + 3) * (size_t)nrows + (size_t)r] = o[3];
                }
#endif
                for (; tt < ntt; tt++) {
                    const float *xt = x + (size_t)(t0 + tt) * (size_t)x_stride;
                    out[(size_t)(t0 + tt) * (size_t)nrows + (size_t)r] =
                        q4_dot_f32(xt, row, cols);
                }
            }
        }
    }
}

void q4_matmul_batch_ex(float *out, const q4_mat *m, const float *x, int n_tok,
                        int row0, int nrows, int x_stride)
{
    matmul_batch_impl(out, m, x, n_tok, row0, nrows, x_stride, 1);
}

void q4_matmul_batch_ex_serial(float *out, const q4_mat *m, const float *x, int n_tok,
                               int row0, int nrows, int x_stride)
{
    matmul_batch_impl(out, m, x, n_tok, row0, nrows, x_stride, 0);
}

void q4_matmul_batch(float *out, const q4_mat *m, const float *x, int n_tok)
{
    q4_matmul_batch_ex(out, m, x, n_tok, 0, m->rows, m->cols);
}

float *q4_load_vec(const q4_tensor *t, int expected)
{
    int cols = (int)t->ne[0];
    if (t->ndim >= 2) cols = (int)(t->ne[0] * t->ne[1]);
    if (expected > 0 && cols != expected) return NULL;
    float *v = (float *)malloc((size_t)cols * sizeof(float));
    if (!v) return NULL;
    if (t->type == Q4_F32) {
        memcpy(v, t->data, (size_t)cols * 4);
    } else if (t->type == Q4_F16) {
        for (int i = 0; i < cols; i++) v[i] = q4_half_to_f32((uint16_t)(t->data[2*i] | (t->data[2*i+1] << 8)));
    } else if (t->type == Q4_BF16) {
        for (int i = 0; i < cols; i++) v[i] = q4_bf16_to_f32((uint16_t)(t->data[2*i] | (t->data[2*i+1] << 8)));
    } else {
        q4_dequant_row(v, t->type, t->data, cols);
    }
    return v;
}
