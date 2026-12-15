/* SPDX-License-Identifier: Apache-2.0 */
/* q4_dequant.c - scalar dequantisation for the ggml types in the model. */
#include "q4.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
static inline float q4_hsum_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static inline float q4_hsum_max_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
#endif

#if defined(__F16C__)
static inline float q4_half_fast(uint16_t h) { return _cvtsh_ss(h); }
#else
static inline float q4_half_fast(uint16_t h) { return q4_half_to_f32(h); }
#endif

float q4_half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FFu, bits;
    float f;
    if (e == 0) {
        if (!m) { bits = sign; }
        else {
            e = 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((uint32_t)(e + 112) << 23) | (m << 13);
    }
    memcpy(&f, &bits, 4);
    return f;
}

float q4_bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

uint64_t q4_block_size(int type)
{
    switch (type) {
    case Q4_F32: return 1;
    case Q4_F16: case Q4_BF16: return 1;
    case Q4_Q8_0: case Q4_IQ4_NL: case Q4_D32: return 32;
    case Q4_Q4_K: case Q4_Q5_K: case Q4_Q6_K: return 256;
    default: return 1;
    }
}

/* bytes per row for `cols` values */
uint64_t q4_row_bytes(int type, int cols)
{
    uint64_t n = (uint64_t)cols;
    switch (type) {
    case Q4_F32: return n * 4;
    case Q4_F16: case Q4_BF16: return n * 2;
    case Q4_Q8_0: return (n / 32) * 34;
    case Q4_IQ4_NL: return (n / 32) * 18;
    case Q4_D32: return (n / 32) * 20;
    case Q4_Q4_K: return (n / 256) * 144;
    case Q4_Q5_K: return (n / 256) * 176;
    case Q4_Q6_K: return (n / 256) * 210;
    default: return 0;
    }
}

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static void k_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

#if defined(__AVX2__)
static inline void store_8u8_scaled(float *dst, __m128i bytes, float d, float negm)
{
    __m256i iv = _mm256_cvtepu8_epi32(bytes);
    __m256 f = _mm256_cvtepi32_ps(iv);
    f = _mm256_fmadd_ps(f, _mm256_set1_ps(d), _mm256_set1_ps(negm));
    _mm256_storeu_ps(dst, f);
}

static inline void store_32u8_scaled(float *dst, __m256i bytes, float d, float negm)
{
    __m128i lo = _mm256_castsi256_si128(bytes);
    __m128i hi = _mm256_extracti128_si256(bytes, 1);
    store_8u8_scaled(dst + 0, lo, d, negm);
    store_8u8_scaled(dst + 8, _mm_srli_si128(lo, 8), d, negm);
    store_8u8_scaled(dst + 16, hi, d, negm);
    store_8u8_scaled(dst + 24, _mm_srli_si128(hi, 8), d, negm);
}
#endif

void q4_dequant_row(float *dst, int type, const uint8_t *src, int cols)
{
    int i, j, b;
    switch (type) {
    case Q4_F32:
        memcpy(dst, src, (size_t)cols * 4);
        break;
    case Q4_F16:
#if defined(__AVX2__) && defined(__F16C__)
        for (i = 0; i + 8 <= cols; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(src + 2 * i));
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
        }
        for (; i < cols; i++) dst[i] = q4_half_fast(rd16(src + 2 * i));
#else
        for (i = 0; i < cols; i++) dst[i] = q4_half_fast(rd16(src + 2 * i));
#endif
        break;
    case Q4_BF16:
#if defined(__AVX2__)
        for (i = 0; i + 8 <= cols; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(src + 2 * i));
            __m256i iv = _mm256_cvtepu16_epi32(h);
            __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(iv, 16));
            _mm256_storeu_ps(dst + i, f);
        }
        for (; i < cols; i++) dst[i] = q4_bf16_to_f32(rd16(src + 2 * i));
#else
        for (i = 0; i < cols; i++) dst[i] = q4_bf16_to_f32(rd16(src + 2 * i));
#endif
        break;
    case Q4_Q8_0: {
        int nb = cols / 32;
#if defined(__AVX2__)
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34;
            float d = q4_half_fast(rd16(blk));
            __m256i bytes = _mm256_loadu_si256((const __m256i *)(blk + 2));
            __m128i lo = _mm256_castsi256_si128(bytes);
            __m128i hi = _mm256_extracti128_si256(bytes, 1);
            __m256 vd = _mm256_set1_ps(d);
            float *out = dst + (size_t)b * 32;
            __m256i i0 = _mm256_cvtepi8_epi32(lo);
            __m256i i1 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8));
            __m256i i2 = _mm256_cvtepi8_epi32(hi);
            __m256i i3 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8));
            _mm256_storeu_ps(out + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(i0), vd));
            _mm256_storeu_ps(out + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(i1), vd));
            _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(i2), vd));
            _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(i3), vd));
        }
#else
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34;
            float d = q4_half_fast(rd16(blk));
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)qs[j];
        }
#endif
        break;
    }
    case Q4_IQ4_NL: {
        int nb = cols / 32;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 18;
            float d = q4_half_fast(rd16(blk));
            const uint8_t *qs = blk + 2;
            for (j = 0; j < 16; j++) {
                dst[b * 32 + j] = d * (float)kvalues_iq4nl[qs[j] & 0xF];
                dst[b * 32 + j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        break;
    }
    case Q4_D32: {
        int nb = cols / 32;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 20;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            for (j = 0; j < 16; j++) {
                uint8_t c = blk[4 + j];
                dst[b * 32 + j] = mn + d * (float)(c & 0xF);
                dst[b * 32 + j + 16] = mn + d * (float)(c >> 4);
            }
        }
        break;
    }
    case Q4_Q4_K: {
        int nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 144;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            const uint8_t *sc = blk + 4, *q = blk + 16;
            int is = 0, base = b * 256;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                float d1, m1f, d2, m2f;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                d1 = d * (float)s1; m1f = -mn * (float)m1;
                d2 = d * (float)s2; m2f = -mn * (float)m2;
#if defined(__AVX2__)
                {
                    __m256i qv = _mm256_loadu_si256((const __m256i *)q);
                    __m256i mask = _mm256_set1_epi8(0x0F);
                    __m256i qlo = _mm256_and_si256(qv, mask);
                    __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                    store_32u8_scaled(dst + base + j, qlo, d1, m1f);
                    store_32u8_scaled(dst + base + j + 32, qhi, d2, m2f);
                }
#else
                for (i = 0; i < 32; i++)
                    dst[base + j + i] = d1 * (float)(q[i] & 0xF) + m1f;
                for (i = 0; i < 32; i++)
                    dst[base + j + 32 + i] = d2 * (float)(q[i] >> 4) + m2f;
#endif
                q += 32; is += 2;
            }
        }
        break;
    }
    case Q4_Q5_K: {
        int nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 176;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
            int is = 0, base = b * 256;
            uint8_t u1 = 1, u2 = 2;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                float d1, m1f, d2, m2f;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                d1 = d * (float)s1; m1f = -mn * (float)m1;
                d2 = d * (float)s2; m2f = -mn * (float)m2;
#if defined(__AVX2__)
                {
                    __m256i qlv = _mm256_loadu_si256((const __m256i *)ql);
                    __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
                    __m256i mask = _mm256_set1_epi8(0x0F);
                    __m256i one = _mm256_set1_epi8(1);
                    __m256i qlo = _mm256_and_si256(qlv, mask);
                    __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qlv, 4), mask);
                    __m256i b1 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u1));
                    __m256i b2 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u2));
                    b1 = _mm256_slli_epi16(_mm256_min_epu8(b1, one), 4);
                    b2 = _mm256_slli_epi16(_mm256_min_epu8(b2, one), 4);
                    qlo = _mm256_add_epi8(qlo, b1);
                    qhi = _mm256_add_epi8(qhi, b2);
                    store_32u8_scaled(dst + base + j, qlo, d1, m1f);
                    store_32u8_scaled(dst + base + j + 32, qhi, d2, m2f);
                }
#else
                for (i = 0; i < 32; i++)
                    dst[base + j + i] = d1 * (float)((ql[i] & 0xF) + ((qh[i] & u1) ? 16 : 0)) + m1f;
                for (i = 0; i < 32; i++)
                    dst[base + j + 32 + i] = d2 * (float)((ql[i] >> 4) + ((qh[i] & u2) ? 16 : 0)) + m2f;
#endif
                ql += 32; is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
        break;
    }
    case Q4_Q6_K: {
        int nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = q4_half_fast(rd16(blk + 208));
            int base = b * 256, n;
            for (n = 0; n < 256; n += 128) {
#if defined(__AVX2__)
                const __m128i mask0f = _mm_set1_epi8(0x0F);
                const __m128i mask03 = _mm_set1_epi16(0x0303);
                const __m128i c32 = _mm_set1_epi8(32);
                for (i = 0; i < 32; i += 8) {
                    int is = i / 16;
                    __m128i ql1 = _mm_loadl_epi64((const __m128i *)(ql + i));
                    __m128i ql2 = _mm_loadl_epi64((const __m128i *)(ql + i + 32));
                    __m128i qh8 = _mm_loadl_epi64((const __m128i *)(qh + i));
                    __m128i a1 = _mm_and_si128(ql1, mask0f);
                    __m128i a2 = _mm_and_si128(ql2, mask0f);
                    __m128i b1 = _mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f);
                    __m128i b2 = _mm_and_si128(_mm_srli_epi16(ql2, 4), mask0f);
                    __m128i h1 = _mm_slli_epi16(_mm_and_si128(qh8, mask03), 4);
                    __m128i h2 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 2), mask03), 4);
                    __m128i h3 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 4), mask03), 4);
                    __m128i h4 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 6), mask03), 4);
                    __m128i v1 = _mm_sub_epi8(_mm_or_si128(a1, h1), c32);
                    __m128i v2 = _mm_sub_epi8(_mm_or_si128(a2, h2), c32);
                    __m128i v3 = _mm_sub_epi8(_mm_or_si128(b1, h3), c32);
                    __m128i v4 = _mm_sub_epi8(_mm_or_si128(b2, h4), c32);
                    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
                    __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2));
                    __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3));
                    __m256 f4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v4));
                    f1 = _mm256_mul_ps(f1, _mm256_set1_ps(d * (float)sc[is + 0]));
                    f2 = _mm256_mul_ps(f2, _mm256_set1_ps(d * (float)sc[is + 2]));
                    f3 = _mm256_mul_ps(f3, _mm256_set1_ps(d * (float)sc[is + 4]));
                    f4 = _mm256_mul_ps(f4, _mm256_set1_ps(d * (float)sc[is + 6]));
                    _mm256_storeu_ps(dst + base + n + i + 0, f1);
                    _mm256_storeu_ps(dst + base + n + i + 32, f2);
                    _mm256_storeu_ps(dst + base + n + i + 64, f3);
                    _mm256_storeu_ps(dst + base + n + i + 96, f4);
                }
#else
                for (i = 0; i < 32; i++) {
                    int is = i / 16;
                    int q1 = (int)((ql[i] & 0xF) | ((qh[i] >> 0) & 3) << 4) - 32;
                    int q2 = (int)((ql[i + 32] & 0xF) | ((qh[i] >> 2) & 3) << 4) - 32;
                    int q3 = (int)((ql[i] >> 4) | ((qh[i] >> 4) & 3) << 4) - 32;
                    int q4 = (int)((ql[i + 32] >> 4) | ((qh[i] >> 6) & 3) << 4) - 32;
                    dst[base + n + i] = d * (float)sc[is + 0] * (float)q1;
                    dst[base + n + i + 32] = d * (float)sc[is + 2] * (float)q2;
                    dst[base + n + i + 64] = d * (float)sc[is + 4] * (float)q3;
                    dst[base + n + i + 96] = d * (float)sc[is + 6] * (float)q4;
                }
#endif
                ql += 64; qh += 32; sc += 8;
            }
        }
        break;
    }
    default:
        memset(dst, 0, (size_t)cols * sizeof(float));
        break;
    }
}

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m256 madd8_u8(__m128i bytes, __m256 vd, __m256 vo,
                              const float *x, __m256 acc)
{
    __m256i iv = _mm256_cvtepu8_epi32(bytes);
    __m256 f = _mm256_cvtepi32_ps(iv);
    f = _mm256_fmadd_ps(f, vd, vo);
    return _mm256_fmadd_ps(f, _mm256_loadu_ps(x), acc);
}

static inline __m256 madd8_i8(__m128i bytes, __m256 vd, const float *x, __m256 acc)
{
    __m256i iv = _mm256_cvtepi8_epi32(bytes);
    __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(iv), vd);
    return _mm256_fmadd_ps(f, _mm256_loadu_ps(x), acc);
}

static inline void madd32_u8(__m256i bytes, __m256 vd, __m256 vo,
                             const float *x, __m256 *a0, __m256 *a1,
                             __m256 *a2, __m256 *a3)
{
    __m128i lo = _mm256_castsi256_si128(bytes);
    __m128i hi = _mm256_extracti128_si256(bytes, 1);
    *a0 = madd8_u8(lo, vd, vo, x + 0, *a0);
    *a1 = madd8_u8(_mm_srli_si128(lo, 8), vd, vo, x + 8, *a1);
    *a2 = madd8_u8(hi, vd, vo, x + 16, *a2);
    *a3 = madd8_u8(_mm_srli_si128(hi, 8), vd, vo, x + 24, *a3);
}
#endif

static float q4_dot_qrow_fallback(const float *x, int type,
                                  const uint8_t *src, int cols)
{
    float tmp[256];
    int bs = (int)q4_block_size(type);
    int bb = (int)(q4_row_bytes(type, bs));
    int off;
    float acc = 0.0f;
    if (bs <= 0 || bs > 256) return 0.0f;
    for (off = 0; off < cols; off += bs) {
        int n = cols - off < bs ? cols - off : bs;
        int i;
        float part = 0.0f;
        q4_dequant_row(tmp, type, src + (size_t)(off / bs) * (size_t)bb, n);
        for (i = 0; i < n; i++) part += x[off + i] * tmp[i];
        acc += part;
    }
    return acc;
}

static int q4_act_i8_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("QW4_ACT_I8");
        cached = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return cached;
}

int q4_act_supported(int type, int cols)
{
#if defined(__AVXVNNI__) && defined(__AVX2__)
    if (!q4_act_i8_enabled()) return 0;
    if (cols <= 0 || cols > Q4_ACT_MAXCOLS) return 0;
    if (type == Q4_Q8_0 || type == Q4_D32) return cols % 32 == 0;
    if (type == Q4_Q4_K || type == Q4_Q5_K || type == Q4_Q6_K)
        return cols % 256 == 0;
    return 0;
#else
    (void)type; (void)cols;
    return 0;
#endif
}

size_t q4_act_scratch_bytes(int cols)
{
    int nb32 = (cols + 31) / 32, nb16 = (cols + 15) / 16;
    return (size_t)cols + 16 + (size_t)nb32 * 8 + (size_t)nb16 * 4;
}

void q4_act_pack(q4_act *a, const float *x, int cols, void *scratch)
{
    unsigned char *p = (unsigned char *)scratch;
    int8_t *q = (int8_t *)p;
    float *sc, *fsum;
    int32_t *sum16;
    int nb32 = (cols + 31) / 32, nb16 = (cols + 15) / 16;
    int b, i;
    p += cols;
    p = (unsigned char *)(((uintptr_t)p + 3u) & ~(uintptr_t)3u);
    sc = (float *)p; p += (size_t)nb32 * 4;
    fsum = (float *)p; p += (size_t)nb32 * 4;
    sum16 = (int32_t *)p;

    for (b = 0; b < nb32; b++) {
        int off = b * 32;
        int n = cols - off < 32 ? cols - off : 32;
        float amax = 0.0f, s, fs = 0.0f;
        int k;
#if defined(__AVX2__)
        if (n == 32) {
            __m256 am = _mm256_setzero_ps();
            __m256 sign = _mm256_set1_ps(-0.0f);
            for (i = 0; i < 32; i += 8) {
                __m256 v = _mm256_loadu_ps(x + off + i);
                fs += q4_hsum_ps(v);
                am = _mm256_max_ps(am, _mm256_andnot_ps(sign, v));
            }
            amax = q4_hsum_max_ps(am);
            s = amax / 127.0f;
            if (s < 1e-12f) s = 1e-12f;
            __m256 vinv = _mm256_set1_ps(1.0f / s);
            __m256i a0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 0), vinv));
            __m256i a1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 8), vinv));
            __m256i a2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16), vinv));
            __m256i a3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24), vinv));
            __m256i ab = _mm256_packs_epi32(a0, a1);
            __m256i cd = _mm256_packs_epi32(a2, a3);
            __m256i abcd = _mm256_packs_epi16(ab, cd);
            abcd = _mm256_permutevar8x32_epi32(abcd, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256((__m256i *)(q + off), abcd);
            for (k = 0; k < 2; k++) {
                int t = 0;
                for (i = 0; i < 16; i++) t += q[off + k * 16 + i];
                sum16[b * 2 + k] = t;
            }
        } else
#endif
        {
            for (i = 0; i < n; i++) {
                float v = x[off + i], av = v < 0 ? -v : v;
                if (av > amax) amax = av;
                fs += v;
            }
            s = amax / 127.0f;
            if (s < 1e-12f) s = 1e-12f;
            {
                float inv = 1.0f / s;
                for (i = 0; i < n; i++) {
                    int v = (int)lrintf(x[off + i] * inv);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    q[off + i] = (int8_t)v;
                }
            }
            for (k = 0; k < nb16 - b * 2 && k < 2; k++) {
                int t = 0, n16 = n - k * 16 < 16 ? n - k * 16 : 16;
                for (i = 0; i < n16; i++) t += q[off + k * 16 + i];
                sum16[b * 2 + k] = t;
            }
        }
        sc[b] = s;
        fsum[b] = fs;
    }
    a->q = q; a->sc = sc; a->fsum = fsum; a->sum16 = sum16;
    a->cols = cols; a->nb32 = nb32; a->nb16 = nb16;
}

float q4_dot_qrow_act(const q4_act *a, int type, const uint8_t *src, int cols)
{
#if defined(__AVXVNNI__) && defined(__AVX2__)
    const int8_t *xq = a->q;
    if (type == Q4_D32) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float bias = 0.0f;
        int b, nb = cols / 32;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 20;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            __m128i pk = _mm_loadu_si128((const __m128i *)(blk + 4));
            __m128i lo = _mm_and_si128(pk, mask0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
            __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (size_t)b * 32));
            __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv);
            float k = d * a->sc[b];
            if (b & 1)
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k), acc1);
            else
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k), acc0);
            bias += mn * a->fsum[b];
        }
        return hsum256_ps(_mm256_add_ps(acc0, acc1)) + bias;
    }
    if (type == Q4_Q8_0) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float off = 0.0f;
        int b, nb = cols / 32;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34;
            float d = q4_half_fast(rd16(blk));
            __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
            w = _mm256_xor_si256(w, _mm256_set1_epi8((char)0x80));
            __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (size_t)b * 32));
            __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv);
            float k = d * a->sc[b];
            if (b & 1)
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k), acc1);
            else
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k), acc0);
            off += k * 128.0f * (float)(a->sum16[b * 2] + a->sum16[b * 2 + 1]);
        }
        return hsum256_ps(_mm256_add_ps(acc0, acc1)) - off;
    }
    if (type == Q4_Q4_K || type == Q4_Q5_K) {
        int is5 = type == Q4_Q5_K;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float off = 0.0f;
        int b, j, nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * (is5 ? 176 : 144);
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            const uint8_t *sc = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *q = is5 ? blk + 48 : blk + 16;
            int is = 0, base = b * 256;
            uint8_t u1 = 1, u2 = 2;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                __m256i qv, qlo, qhi;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                qv = _mm256_loadu_si256((const __m256i *)q);
                if (!is5) {
                    __m256i mask = _mm256_set1_epi8(0x0F);
                    qlo = _mm256_and_si256(qv, mask);
                    qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                } else {
                    __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
                    __m256i mask = _mm256_set1_epi8(0x0F);
                    __m256i one = _mm256_set1_epi8(1);
                    __m256i b1, b2;
                    qlo = _mm256_and_si256(qv, mask);
                    qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                    b1 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u1));
                    b2 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u2));
                    b1 = _mm256_slli_epi16(_mm256_min_epu8(b1, one), 4);
                    b2 = _mm256_slli_epi16(_mm256_min_epu8(b2, one), 4);
                    qlo = _mm256_add_epi8(qlo, b1);
                    qhi = _mm256_add_epi8(qhi, b2);
                }
                {
                    __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + base + j));
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qlo, x0);
                    float k1 = d * (float)s1 * a->sc[(base + j) / 32];
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k1), acc0);
                    off += mn * (float)m1 * a->fsum[(base + j) / 32];
                }
                {
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + base + j + 32));
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qhi, x1);
                    float k2 = d * (float)s2 * a->sc[(base + j + 32) / 32];
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(k2), acc1);
                    off += mn * (float)m2 * a->fsum[(base + j + 32) / 32];
                }
                q += 32; is += 2;
                if (is5) { u1 <<= 2; u2 <<= 2; }
            }
        }
        return hsum256_ps(_mm256_add_ps(acc0, acc1)) - off;
    }
    if (type == Q4_Q6_K) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float off = 0.0f;
        int b, n, i, nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = q4_half_fast(rd16(blk + 208));
            int base = b * 256;
            for (n = 0; n < 256; n += 128) {
                __m256i ql1 = _mm256_loadu_si256((const __m256i *)ql);
                __m256i ql2 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
                __m256i mask0f = _mm256_set1_epi8(0x0F);
                __m256i mask03 = _mm256_set1_epi8(0x03);
                __m256i qb[4];
                qb[0] = _mm256_or_si256(_mm256_and_si256(ql1, mask0f),
                                        _mm256_slli_epi16(_mm256_and_si256(qhv, mask03), 4));
                qb[1] = _mm256_or_si256(_mm256_and_si256(ql2, mask0f),
                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask03), 4));
                qb[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask03), 4));
                qb[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql2, 4), mask0f),
                                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask03), 4));
                for (i = 0; i < 4; i++) {
                    int pos = base + n + i * 32;
                    int blk32 = pos / 32, blk16 = pos / 16;
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + pos));
                    __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qb[i], xv);
                    float k0 = d * (float)sc[2 * i + 0] * a->sc[blk32];
                    float k1 = d * (float)sc[2 * i + 1] * a->sc[blk32];
                    __m256 sv = _mm256_set_m128(_mm_set1_ps(k1), _mm_set1_ps(k0));
                    if (i & 1)
                        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sv, acc1);
                    else
                        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sv, acc0);
                    off += 32.0f * (k0 * (float)a->sum16[blk16] +
                                    k1 * (float)a->sum16[blk16 + 1]);
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        return hsum256_ps(_mm256_add_ps(acc0, acc1)) - off;
    }
#endif
    (void)a; (void)type; (void)src; (void)cols;
    return 0.0f;
}

float q4_row_dot_act(const q4_act *a, const q4_mat *m, int row)
{
    const uint8_t *p = m->p + (size_t)row * (size_t)q4_row_bytes(m->type, m->cols);
    return q4_dot_qrow_act(a, m->type, p, m->cols);
}

float q4_dot_qrow(const float *x, int type, const uint8_t *src, int cols)
{
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    switch (type) {
    case Q4_Q8_0: {
        int b, nb = cols / 32;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34;
            float d = q4_half_fast(rd16(blk));
            __m256 vd = _mm256_set1_ps(d);
            __m256i bytes = _mm256_loadu_si256((const __m256i *)(blk + 2));
            __m128i lo = _mm256_castsi256_si128(bytes);
            __m128i hi = _mm256_extracti128_si256(bytes, 1);
            const float *xp = x + (size_t)b * 32;
            a0 = madd8_i8(lo, vd, xp + 0, a0);
            a1 = madd8_i8(_mm_srli_si128(lo, 8), vd, xp + 8, a1);
            a2 = madd8_i8(hi, vd, xp + 16, a2);
            a3 = madd8_i8(_mm_srli_si128(hi, 8), vd, xp + 24, a3);
        }
        break;
    }
    case Q4_Q4_K: {
        int b, j, nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 144;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            const uint8_t *sc = blk + 4, *q = blk + 16;
            int is = 0, base = b * 256;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                __m256i qv, qlo, qhi, mask;
                __m256 vd1, vo1, vd2, vo2;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                vd1 = _mm256_set1_ps(d * (float)s1);
                vo1 = _mm256_set1_ps(-mn * (float)m1);
                vd2 = _mm256_set1_ps(d * (float)s2);
                vo2 = _mm256_set1_ps(-mn * (float)m2);
                qv = _mm256_loadu_si256((const __m256i *)q);
                mask = _mm256_set1_epi8(0x0F);
                qlo = _mm256_and_si256(qv, mask);
                qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                madd32_u8(qlo, vd1, vo1, x + base + j, &a0, &a1, &a2, &a3);
                madd32_u8(qhi, vd2, vo2, x + base + j + 32, &a0, &a1, &a2, &a3);
                q += 32;
                is += 2;
            }
        }
        break;
    }
    case Q4_Q5_K: {
        int b, j, nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 176;
            float d = q4_half_fast(rd16(blk));
            float mn = q4_half_fast(rd16(blk + 2));
            const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
            int is = 0, base = b * 256;
            uint8_t u1 = 1, u2 = 2;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                __m256i qlv, qhv, mask, one, qlo, qhi, b1, b2;
                __m256 vd1, vo1, vd2, vo2;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                vd1 = _mm256_set1_ps(d * (float)s1);
                vo1 = _mm256_set1_ps(-mn * (float)m1);
                vd2 = _mm256_set1_ps(d * (float)s2);
                vo2 = _mm256_set1_ps(-mn * (float)m2);
                qlv = _mm256_loadu_si256((const __m256i *)ql);
                qhv = _mm256_loadu_si256((const __m256i *)qh);
                mask = _mm256_set1_epi8(0x0F);
                one = _mm256_set1_epi8(1);
                qlo = _mm256_and_si256(qlv, mask);
                qhi = _mm256_and_si256(_mm256_srli_epi16(qlv, 4), mask);
                b1 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u1));
                b2 = _mm256_and_si256(qhv, _mm256_set1_epi8((char)u2));
                b1 = _mm256_slli_epi16(_mm256_min_epu8(b1, one), 4);
                b2 = _mm256_slli_epi16(_mm256_min_epu8(b2, one), 4);
                qlo = _mm256_add_epi8(qlo, b1);
                qhi = _mm256_add_epi8(qhi, b2);
                madd32_u8(qlo, vd1, vo1, x + base + j, &a0, &a1, &a2, &a3);
                madd32_u8(qhi, vd2, vo2, x + base + j + 32, &a0, &a1, &a2, &a3);
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        break;
    }
    case Q4_Q6_K: {
        int b, nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = q4_half_fast(rd16(blk + 208));
            int base = b * 256, n, i;
            for (n = 0; n < 256; n += 128) {
                const __m128i mask0f = _mm_set1_epi8(0x0F);
                const __m128i mask03 = _mm_set1_epi16(0x0303);
                const __m128i c32 = _mm_set1_epi8(32);
                for (i = 0; i < 32; i += 8) {
                    int is = i / 16;
                    __m128i ql1 = _mm_loadl_epi64((const __m128i *)(ql + i));
                    __m128i ql2 = _mm_loadl_epi64((const __m128i *)(ql + i + 32));
                    __m128i qh8 = _mm_loadl_epi64((const __m128i *)(qh + i));
                    __m128i x1 = _mm_and_si128(ql1, mask0f);
                    __m128i x2 = _mm_and_si128(ql2, mask0f);
                    __m128i y1 = _mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f);
                    __m128i y2 = _mm_and_si128(_mm_srli_epi16(ql2, 4), mask0f);
                    __m128i h1 = _mm_slli_epi16(_mm_and_si128(qh8, mask03), 4);
                    __m128i h2 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 2), mask03), 4);
                    __m128i h3 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 4), mask03), 4);
                    __m128i h4 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 6), mask03), 4);
                    __m128i v1 = _mm_sub_epi8(_mm_or_si128(x1, h1), c32);
                    __m128i v2 = _mm_sub_epi8(_mm_or_si128(x2, h2), c32);
                    __m128i v3 = _mm_sub_epi8(_mm_or_si128(y1, h3), c32);
                    __m128i v4 = _mm_sub_epi8(_mm_or_si128(y2, h4), c32);
                    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
                    __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2));
                    __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3));
                    __m256 f4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v4));
                    f1 = _mm256_mul_ps(f1, _mm256_set1_ps(d * (float)sc[is + 0]));
                    f2 = _mm256_mul_ps(f2, _mm256_set1_ps(d * (float)sc[is + 2]));
                    f3 = _mm256_mul_ps(f3, _mm256_set1_ps(d * (float)sc[is + 4]));
                    f4 = _mm256_mul_ps(f4, _mm256_set1_ps(d * (float)sc[is + 6]));
                    const float *xp = x + base + n + i;
                    a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 0), a0);
                    a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 32), a1);
                    a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 64), a2);
                    a3 = _mm256_fmadd_ps(f4, _mm256_loadu_ps(xp + 96), a3);
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        break;
    }
    default:
        return q4_dot_qrow_fallback(x, type, src, cols);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                    _mm256_add_ps(a2, a3)));
#else
    return q4_dot_qrow_fallback(x, type, src, cols);
#endif
}
