/* SPDX-License-Identifier: Apache-2.0 */
/* q4_dequant.c - scalar dequantisation for the ggml types in the model. */
#include "q4.h"

#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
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
    case Q4_Q8_0: case Q4_IQ4_NL: return 32;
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
        for (; i < cols; i++) dst[i] = q4_half_to_f32(rd16(src + 2 * i));
#else
        for (i = 0; i < cols; i++) dst[i] = q4_half_to_f32(rd16(src + 2 * i));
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
            float d = q4_half_to_f32(rd16(blk));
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
            float d = q4_half_to_f32(rd16(blk));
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
            float d = q4_half_to_f32(rd16(blk));
            const uint8_t *qs = blk + 2;
            for (j = 0; j < 16; j++) {
                dst[b * 32 + j] = d * (float)kvalues_iq4nl[qs[j] & 0xF];
                dst[b * 32 + j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        break;
    }
    case Q4_Q4_K: {
        int nb = cols / 256;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 144;
            float d = q4_half_to_f32(rd16(blk));
            float mn = q4_half_to_f32(rd16(blk + 2));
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
            float d = q4_half_to_f32(rd16(blk));
            float mn = q4_half_to_f32(rd16(blk + 2));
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
            float d = q4_half_to_f32(rd16(blk + 208));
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
