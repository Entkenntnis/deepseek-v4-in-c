#include "q4_common.glsl"
layout(local_size_x = 256) in;
shared vec4 sxv[64 * 9];
shared vec4 swv[32 * 8];

#ifndef GEMM_TYPE
#define GEMM_TYPE 99
#endif

uint load4u(uint o) {
    uint i = o >> 2u;
    uint sh = (o & 3u) * 8u;
    if (sh == 0u) return e0[i];
    return (e0[i] >> sh) | (e0[i + 1u] << (32u - sh));
}
float sb(uint w, uint i) { return float(i8((w >> (i * 8u)) & 255u)); }

#if GEMM_TYPE == 12
float dec_w(uint base, uint k) {
    uint blk = k >> 8u;
    uint w = k & 255u;
    uint b = base + blk * 144u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint j = w & 31u;
    uint idx = (g << 1u) | half32;
    uint sd, sm;
    if (idx < 4u) {
        sd = u8w(b + 4u + idx) & 63u;
        sm = u8w(b + 8u + idx) & 63u;
    } else {
        uint qj = u8w(b + 4u + idx);
        uint qj4 = u8w(b + 8u + idx);
        uint qjm4 = u8w(b + idx);
        sd = (qj4 & 15u) | ((qjm4 >> 6) << 4);
        sm = (qj4 >> 4) | ((qj >> 6) << 4);
    }
    uint qb = u8w(b + 16u + g * 32u + j);
    uint nib = half32 == 0u ? (qb & 15u) : (qb >> 4u);
    return dm.x * float(sd) * float(nib) - dm.y * float(sm);
}
#elif GEMM_TYPE == 13
float dec_w(uint base, uint k) {
    uint blk = k >> 8u;
    uint w = k & 255u;
    uint b = base + blk * 176u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint j = w & 31u;
    uint idx = (g << 1u) | half32;
    uint sd, sm;
    if (idx < 4u) {
        sd = u8w(b + 4u + idx) & 63u;
        sm = u8w(b + 8u + idx) & 63u;
    } else {
        uint qj = u8w(b + 4u + idx);
        uint qj4 = u8w(b + 8u + idx);
        uint qjm4 = u8w(b + idx);
        sd = (qj4 & 15u) | ((qjm4 >> 6) << 4);
        sm = (qj4 >> 4) | ((qj >> 6) << 4);
    }
    uint qlb = u8w(b + 48u + g * 32u + j);
    uint nib = half32 == 0u ? (qlb & 15u) : (qlb >> 4u);
    uint hb = u8w(b + 16u + j);
    if (((hb >> idx) & 1u) != 0u) nib += 16u;
    return dm.x * float(sd) * float(nib) - dm.y * float(sm);
}
#elif GEMM_TYPE == 14
float dec_w(uint base, uint k) {
    uint blk = k >> 8u;
    uint w = k & 255u;
    uint b = base + blk * 210u;
    uint o = b + 208u;
    vec2 dh = unpackHalf2x16(e0[o >> 2u]);
    float d = ((o & 2u) != 0u) ? dh.y : dh.x;
    uint nblk = w >> 7u;
    uint r = w & 127u;
    uint which = r >> 5u;
    uint i = r & 31u;
    uint ql = b + nblk * 64u;
    uint qh = b + 128u + nblk * 32u;
    uint scb = b + 192u + nblk * 8u;
    uint lb = u8w(ql + i + ((which & 1u) << 5u));
    uint qlb = (lb >> ((which >> 1u) * 4u)) & 15u;
    uint hb = u8w(qh + i);
    uint q = qlb | (((hb >> (which * 2u)) & 3u) << 4u);
    int qs = int(q) - 32;
    uint sidx = (i >> 4u) + which * 2u;
    int scv = i8(u8w(scb + sidx));
    return d * float(scv) * float(qs);
}
#elif GEMM_TYPE == 101
float dec_w(uint base, uint k) {
    uint blk = k >> 5u;
    uint j = k & 31u;
    uint b = base + blk * 20u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint qb = u8w(b + 4u + (j & 15u));
    uint nib = j < 16u ? (qb & 15u) : (qb >> 4u);
    return dm.y + dm.x * float(nib);
}
#elif GEMM_TYPE == 8
float dec_w(uint base, uint k) {
    uint blk = k >> 5u;
    uint j = k & 31u;
    uint b = base + blk * 34u;
    uint o = b;
    vec2 dh = unpackHalf2x16(e0[o >> 2u]);
    float d = ((o & 2u) != 0u) ? dh.y : dh.x;
    return d * float(i8(u8w(b + 2u + j)));
}
#elif GEMM_TYPE == 30
float dec_w(uint base, uint k) {
    uint o = base + k * 2u;
    uint wd = e0[o >> 2u];
    uint bits = ((o & 2u) != 0u) ? (wd & 0xFFFF0000u) : (wd << 16u);
    return uintBitsToFloat(bits);
}
#elif GEMM_TYPE == 0
float dec_w(uint base, uint k) {
    return uintBitsToFloat(e0[(base >> 2u) + k]);
}
#else
float dec_w(uint base, uint k) {
    return decode_w(P(3), base, k);
}
#endif


#if GEMM_TYPE == 12
vec4 dec_w4(uint base, uint k0) {
    uint blk = k0 >> 8u;
    uint w = k0 & 255u;
    uint b = base + blk * 144u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint j = w & 31u;
    uint idx = (g << 1u) | half32;
    uint sd, sm;
    if (idx < 4u) {
        sd = u8w(b + 4u + idx) & 63u;
        sm = u8w(b + 8u + idx) & 63u;
    } else {
        uint qj = u8w(b + 4u + idx);
        uint qj4 = u8w(b + 8u + idx);
        uint qjm4 = u8w(b + idx);
        sd = (qj4 & 15u) | ((qjm4 >> 6) << 4);
        sm = (qj4 >> 4) | ((qj >> 6) << 4);
    }
    uint qb = load4u(b + 16u + g * 32u + j);
    uint sh = half32 * 4u;
    vec4 nib = vec4(float((qb >> (0u + sh)) & 15u),
                    float((qb >> (8u + sh)) & 15u),
                    float((qb >> (16u + sh)) & 15u),
                    float((qb >> (24u + sh)) & 15u));
    return nib * (dm.x * float(sd)) - dm.y * float(sm);
}
#elif GEMM_TYPE == 13
vec4 dec_w4(uint base, uint k0) {
    uint blk = k0 >> 8u;
    uint w = k0 & 255u;
    uint b = base + blk * 176u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint j = w & 31u;
    uint idx = (g << 1u) | half32;
    uint sd, sm;
    if (idx < 4u) {
        sd = u8w(b + 4u + idx) & 63u;
        sm = u8w(b + 8u + idx) & 63u;
    } else {
        uint qj = u8w(b + 4u + idx);
        uint qj4 = u8w(b + 8u + idx);
        uint qjm4 = u8w(b + idx);
        sd = (qj4 & 15u) | ((qjm4 >> 6) << 4);
        sm = (qj4 >> 4) | ((qj >> 6) << 4);
    }
    uint qlb = load4u(b + 48u + g * 32u + j);
    uint hbw = load4u(b + 16u + j);
    uint sh = half32 * 4u;
    uint nib0 = ((qlb >> (0u + sh)) & 15u) | (((hbw >> (idx + 0u)) & 1u) << 4);
    uint nib1 = ((qlb >> (8u + sh)) & 15u) | (((hbw >> (idx + 8u)) & 1u) << 4);
    uint nib2 = ((qlb >> (16u + sh)) & 15u) | (((hbw >> (idx + 16u)) & 1u) << 4);
    uint nib3 = ((qlb >> (24u + sh)) & 15u) | (((hbw >> (idx + 24u)) & 1u) << 4);
    vec4 nib = vec4(float(nib0), float(nib1), float(nib2), float(nib3));
    return nib * (dm.x * float(sd)) - dm.y * float(sm);
}
#elif GEMM_TYPE == 14
vec4 dec_w4(uint base, uint k0) {
    uint blk = k0 >> 8u;
    uint w = k0 & 255u;
    uint b = base + blk * 210u;
    uint o = b + 208u;
    vec2 dh = unpackHalf2x16(e0[o >> 2u]);
    float d = ((o & 2u) != 0u) ? dh.y : dh.x;
    uint nblk = w >> 7u;
    uint r = w & 127u;
    uint which = r >> 5u;
    uint i = r & 31u;
    uint ql = b + nblk * 64u + ((which & 1u) << 5u);
    uint qh = b + 128u + nblk * 32u;
    uint scb = b + 192u + nblk * 8u;
    uint lw = load4u(ql + i);
    uint hw = load4u(qh + i);
    uint lsh = (which >> 1u) * 4u;
    uint hsh = which * 2u;
    uint q0 = ((lw >> (0u + lsh)) & 15u) | (((hw >> (0u + hsh)) & 3u) << 4);
    uint q1 = ((lw >> (8u + lsh)) & 15u) | (((hw >> (8u + hsh)) & 3u) << 4);
    uint q2 = ((lw >> (16u + lsh)) & 15u) | (((hw >> (16u + hsh)) & 3u) << 4);
    uint q3 = ((lw >> (24u + lsh)) & 15u) | (((hw >> (24u + hsh)) & 3u) << 4);
    uint sidx = (i >> 4u) + which * 2u;
    int scv = i8(u8w(scb + sidx));
    float sc = d * float(scv);
    return vec4(sc * (float(q0) - 32.0), sc * (float(q1) - 32.0),
                sc * (float(q2) - 32.0), sc * (float(q3) - 32.0));
}
#elif GEMM_TYPE == 101
vec4 dec_w4(uint base, uint k0) {
    uint blk = k0 >> 5u;
    uint j = k0 & 31u;
    uint b = base + blk * 20u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint qw = load4u(b + 4u + (j & 15u));
    uint sh = j >= 16u ? 4u : 0u;
    vec4 nib = vec4(float((qw >> (0u + sh)) & 15u),
                    float((qw >> (8u + sh)) & 15u),
                    float((qw >> (16u + sh)) & 15u),
                    float((qw >> (24u + sh)) & 15u));
    return vec4(dm.y) + nib * dm.x;
}
#elif GEMM_TYPE == 8
vec4 dec_w4(uint base, uint k0) {
    uint blk = k0 >> 5u;
    uint j = k0 & 31u;
    uint b = base + blk * 34u;
    uint o = b;
    vec2 dh = unpackHalf2x16(e0[o >> 2u]);
    float d = ((o & 2u) != 0u) ? dh.y : dh.x;
    uint qw = load4u(b + 2u + j);
    return vec4(sb(qw, 0u), sb(qw, 1u), sb(qw, 2u), sb(qw, 3u)) * d;
}
#elif GEMM_TYPE == 30
vec4 dec_w4(uint base, uint k0) {
    uint o = base + k0 * 2u;
    uint i = o >> 2u;
    uint w0 = e0[i], w1 = e0[i + 1u];
    return vec4(uintBitsToFloat(w0 << 16u), uintBitsToFloat(w0 & 0xFFFF0000u),
                uintBitsToFloat(w1 << 16u), uintBitsToFloat(w1 & 0xFFFF0000u));
}
#elif GEMM_TYPE == 0
vec4 dec_w4(uint base, uint k0) {
    uint i = (base >> 2u) + k0;
    return vec4(uintBitsToFloat(e0[i]), uintBitsToFloat(e0[i + 1u]),
                uintBitsToFloat(e0[i + 2u]), uintBitsToFloat(e0[i + 3u]));
}
#else
vec4 dec_w4(uint base, uint k0) {
    return vec4(dec_w(base, k0), dec_w(base, k0 + 1u),
                dec_w(base, k0 + 2u), dec_w(base, k0 + 3u));
}
#endif

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint rows = P(0), cols = P(1), n_tok = P(2), type = P(3);
    uint w_off = P(4), w_row0 = P(5);
    uint x_stride = P(6), y_stride = P(7);
    uint x_off = P(8), y_off = P(9);
    uint t0 = gl_WorkGroupID.x * 64u;
    uint r0 = gl_WorkGroupID.y * 32u;
    float a00 = 0.0, a01 = 0.0;
    float a10 = 0.0, a11 = 0.0;
    float a20 = 0.0, a21 = 0.0;
    float a30 = 0.0, a31 = 0.0;
    uint ntile = n_tok > t0 ? n_tok - t0 : 0u;
    if (ntile > 64u) ntile = 64u;
    uint nx = ntile * 32u;
    bool q1 = ntile > 32u;
    uint rb = q4_row_bytes(type, cols);
    for (uint kb = 0; kb < cols; kb += 32u) {
        uint nx4 = ntile * 8u;
        for (uint idx = tid; idx < nx4; idx += 256u) {
            uint xt = idx >> 3u;
            uint k4 = idx & 7u;
            uint t = t0 + xt;
            uint k = kb + (k4 << 2u);
            uint o = x_off + t * x_stride + k;
            vec4 v = vec4(0.0);
            if (k + 3u < cols) {
                v.x = F1(o);
                v.y = F1(o + 1u);
                v.z = F1(o + 2u);
                v.w = F1(o + 3u);
            } else {
                if (k < cols) v.x = F1(o);
                if (k + 1u < cols) v.y = F1(o + 1u);
                if (k + 2u < cols) v.z = F1(o + 2u);
                if (k + 3u < cols) v.w = F1(o + 3u);
            }
            sxv[xt * 9u + k4] = v;
        }
        {
            uint wr = tid >> 3u;
            uint k4 = tid & 7u;
            uint r = r0 + wr;
            uint kb0 = kb + (k4 << 2u);
            vec4 v = vec4(0.0);
            if (r < rows && kb0 < cols) {
                uint base = w_off + (w_row0 + r) * rb;
                if (kb0 + 3u < cols) {
                    v = dec_w4(base, kb0);
                } else {
                    v.x = dec_w(base, kb0);
                    if (kb0 + 1u < cols) v.y = dec_w(base, kb0 + 1u);
                    if (kb0 + 2u < cols) v.z = dec_w(base, kb0 + 2u);
                    if (kb0 + 3u < cols) v.w = dec_w(base, kb0 + 3u);
                }
            }
            swv[wr * 8u + k4] = v;
        }
        barrier();
        for (uint k4 = 0; k4 < 8u; k4++) {
            vec4 x0 = sxv[lane * 9u + k4];
            vec4 w0 = swv[(warp +  0u) * 8u + k4];
            vec4 w1 = swv[(warp +  8u) * 8u + k4];
            vec4 w2 = swv[(warp + 16u) * 8u + k4];
            vec4 w3 = swv[(warp + 24u) * 8u + k4];
            a00 += dot(x0, w0); a10 += dot(x0, w1);
            a20 += dot(x0, w2); a30 += dot(x0, w3);
            if (q1) {
                vec4 x1 = sxv[(lane + 32u) * 9u + k4];
                a01 += dot(x1, w0); a11 += dot(x1, w1);
                a21 += dot(x1, w2); a31 += dot(x1, w3);
            }
        }
        barrier();
    }
    uint tok0 = t0 + lane;
    uint tok1 = tok0 + 32u;
    uint row0 = r0 + warp;
    uint row1 = row0 + 8u, row2 = row0 + 16u, row3 = row0 + 24u;
    if (row0 < rows) {
        if (tok0 < n_tok) S2(y_off + tok0 * y_stride + row0, a00);
        if (tok1 < n_tok) S2(y_off + tok1 * y_stride + row0, a01);
    }
    if (row1 < rows) {
        if (tok0 < n_tok) S2(y_off + tok0 * y_stride + row1, a10);
        if (tok1 < n_tok) S2(y_off + tok1 * y_stride + row1, a11);
    }
    if (row2 < rows) {
        if (tok0 < n_tok) S2(y_off + tok0 * y_stride + row2, a20);
        if (tok1 < n_tok) S2(y_off + tok1 * y_stride + row2, a21);
    }
    if (row3 < rows) {
        if (tok0 < n_tok) S2(y_off + tok0 * y_stride + row3, a30);
        if (tok1 < n_tok) S2(y_off + tok1 * y_stride + row3, a31);
    }
}
