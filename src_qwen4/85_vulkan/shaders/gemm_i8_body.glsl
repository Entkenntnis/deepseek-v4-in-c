#include "q4_common.glsl"
layout(local_size_x = 256) in;
#if GEMM_TYPE == 101 || GEMM_TYPE == 8
shared uvec4 wsw[64 * 2];
shared float ws0[64];
shared float ws1[64];
shared float wb[64];
#else
shared uvec4 wsw[32 * 2];
shared float ws0[32];
shared float ws1[32];
shared float wb[32];
#endif
shared uvec4 xsw[64 * 3];
shared float xsc[64];
shared float xfs[64];

#ifndef GEMM_TYPE
#define GEMM_TYPE 101
#endif

uint load4u(uint o) {
    uint i = o >> 2u;
    uint sh = (o & 3u) * 8u;
    if (sh == 0u) return e0[i];
    return (e0[i] >> sh) | (e0[i + 1u] << (32u - sh));
}

float half_at(uint o) {
    uint w = e0[o >> 2u];
    vec2 h = unpackHalf2x16(w);
    return ((o & 2u) != 0u) ? h.y : h.x;
}

int pack_i32(uint u) { return floatBitsToInt(uintBitsToFloat(u)); }
int pdot(uint w, uint x) {
    return dotPacked4x8EXT(pack_i32(w), pack_i32(x));
}

#if GEMM_TYPE == 101
uint w_word(uint base, uint kb, uint k4) {
    uint b = base + (kb >> 5u) * 20u;
    uint raw = e0[(b + 4u + (k4 & 3u) * 4u) >> 2u];
    return (k4 < 4u) ? (raw & 0x0F0F0F0Fu) : ((raw >> 4u) & 0x0F0F0F0Fu);
}
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    uint b = base + (kb >> 5u) * 20u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    s0 = dm.x; s1 = 0.0; bias = dm.y;
}
#elif GEMM_TYPE == 8
uint w_word(uint base, uint kb, uint k4) {
    uint b = base + (kb >> 5u) * 34u;
    return load4u(b + 2u + k4 * 4u);
}
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    uint b = base + (kb >> 5u) * 34u;
    s0 = half_at(b); s1 = 0.0; bias = 0.0;
}
#elif GEMM_TYPE == 12
uint w_word(uint base, uint kb, uint k4) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 144u;
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint raw = e0[(b + 16u + g * 32u + k4 * 4u) >> 2u];
    return half32 == 0u ? (raw & 0x0F0F0F0Fu) : ((raw >> 4u) & 0x0F0F0F0Fu);
}
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 144u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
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
    s0 = dm.x * float(sd);
    s1 = 0.0;
    bias = -dm.y * float(sm);
}
#elif GEMM_TYPE == 13
uint w_word(uint base, uint kb, uint k4) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 176u;
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
    uint idx = (g << 1u) | half32;
    uint raw = e0[(b + 48u + g * 32u + k4 * 4u) >> 2u];
    uint ln = half32 == 0u ? (raw & 0x0F0F0F0Fu) : ((raw >> 4u) & 0x0F0F0F0Fu);
    uint qh = e0[(b + 16u + k4 * 4u) >> 2u];
    uint hb = ((qh >> idx) & 0x01010101u) << 4u;
    return ln | hb;
}
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 176u;
    vec2 dm = unpackHalf2x16(e0[b >> 2u]);
    uint g = w >> 6u;
    uint half32 = (w >> 5u) & 1u;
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
    s0 = dm.x * float(sd);
    s1 = 0.0;
    bias = -dm.y * float(sm);
}
#elif GEMM_TYPE == 14
uint w_word(uint base, uint kb, uint k4) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 210u;
    uint nblk = w >> 7u;
    uint r = w & 127u;
    uint which = r >> 5u;
    uint i = k4 * 4u;
    uint qs = b + nblk * 64u + ((which & 1u) << 5u) + i;
    uint qh = b + 128u + nblk * 32u + i;
    uint lw = load4u(qs);
    uint hw = load4u(qh);
    uint ln = (which >= 2u) ? ((lw >> 4u) & 0x0F0F0F0Fu) : (lw & 0x0F0F0F0Fu);
    uint hb = (hw >> (which * 2u)) & 0x03030303u;
    uint qb = ln | (hb << 4u);
    uint b0 = qb & 255u, b1 = (qb >> 8u) & 255u;
    uint b2 = (qb >> 16u) & 255u, b3 = (qb >> 24u) & 255u;
    uint s0 = b0 < 32u ? b0 + 224u : b0 - 32u;
    uint s1 = b1 < 32u ? b1 + 224u : b1 - 32u;
    uint s2 = b2 < 32u ? b2 + 224u : b2 - 32u;
    uint s3 = b3 < 32u ? b3 + 224u : b3 - 32u;
    return s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
}
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    uint blk = kb >> 8u;
    uint w = kb & 255u;
    uint b = base + blk * 210u;
    uint nblk = w >> 7u;
    uint r = w & 127u;
    uint which = r >> 5u;
    uint scb = b + 192u + nblk * 8u;
    int sc0 = i8(u8w(scb + which * 2u));
    int sc1 = i8(u8w(scb + which * 2u + 1u));
    float d = half_at(b + 208u);
    s0 = d * float(sc0);
    s1 = d * float(sc1);
    bias = 0.0;
}
#else
uint w_word(uint base, uint kb, uint k4) { return 0u; }
void w_meta(uint base, uint kb, out float s0, out float s1, out float bias) {
    s0 = 0.0; s1 = 0.0; bias = 0.0;
}
#endif

#if GEMM_TYPE == 101 || GEMM_TYPE == 8
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint rows = P(0), cols = P(1), n_tok = P(2), type = P(3);
    uint w_off = P(4), w_row0 = P(5);
    uint y_stride = P(6), y_off = P(7);
    uint t0 = gl_WorkGroupID.x * 64u;
    uint r0 = gl_WorkGroupID.y * 64u;
    uint ntile = n_tok > t0 ? n_tok - t0 : 0u;
    if (ntile > 64u) ntile = 64u;
    bool q1 = ntile > 32u;
    uint rb = q4_row_bytes(type, cols);
    uint nb32 = cols >> 5u;
    uint qwords = cols >> 2u;
    float a00 = 0.0;
    float a01 = 0.0;
    float a10 = 0.0;
    float a11 = 0.0;
    float a20 = 0.0;
    float a21 = 0.0;
    float a30 = 0.0;
    float a31 = 0.0;
    float a40 = 0.0;
    float a41 = 0.0;
    float a50 = 0.0;
    float a51 = 0.0;
    float a60 = 0.0;
    float a61 = 0.0;
    float a70 = 0.0;
    float a71 = 0.0;
    for (uint kb = 0; kb < cols; kb += 32u) {
        uint wk_base = kb >> 2u;
        uint wb_base = kb >> 5u;
        for (uint idx = tid; idx < 512u; idx += 256u) {
            uint wr = idx >> 3u;
            uint k4 = idx & 7u;
            uint r = r0 + wr;
            uint word = 0u;
            float s0 = 0.0, s1 = 0.0, bias = 0.0;
            if (r < rows) {
                uint base = w_off + (w_row0 + r) * rb;
                word = w_word(base, kb, k4);
                if (k4 == 0u) w_meta(base, kb, s0, s1, bias);
            }
            wsw[wr * 2u + (k4 >> 2u)][k4 & 3u] = word;
            if (k4 == 0u) { ws0[wr] = s0; ws1[wr] = s1; wb[wr] = bias; }
        }
        {
            uint nw = ntile * 8u;
            for (uint idx = tid; idx < nw; idx += 256u) {
                uint xt = idx >> 3u;
                uint w = idx & 7u;
                uint tok = t0 + xt;
                xsw[xt * 3u + (w >> 2u)][w & 3u] = e1[tok * qwords + wk_base + w];
            }
            if (tid < ntile) {
                uint bi = (t0 + tid) * nb32 + wb_base;
                xsc[tid] = F3(bi);
                xfs[tid] = F4(bi);
            }
        }
        barrier();
#if GEMM_TYPE == 14
        int l00 = 0, h00 = 0;
        int l01 = 0, h01 = 0;
        int l10 = 0, h10 = 0;
        int l11 = 0, h11 = 0;
        int l20 = 0, h20 = 0;
        int l21 = 0, h21 = 0;
        int l30 = 0, h30 = 0;
        int l31 = 0, h31 = 0;
        int l40 = 0, h40 = 0;
        int l41 = 0, h41 = 0;
        int l50 = 0, h50 = 0;
        int l51 = 0, h51 = 0;
        int l60 = 0, h60 = 0;
        int l61 = 0, h61 = 0;
        int l70 = 0, h70 = 0;
        int l71 = 0, h71 = 0;
        for (uint g = 0u; g < 2u; g++) {
            uvec4 x0 = xsw[lane * 3u + g];
            uvec4 x1 = uvec4(0u);
            if (q1) x1 = xsw[(lane + 32u) * 3u + g];
            uvec4 w0 = wsw[(warp + 0u) * 2u + g];
            uvec4 w1 = wsw[(warp + 8u) * 2u + g];
            uvec4 w2 = wsw[(warp + 16u) * 2u + g];
            uvec4 w3 = wsw[(warp + 24u) * 2u + g];
            uvec4 w4 = wsw[(warp + 32u) * 2u + g];
            uvec4 w5 = wsw[(warp + 40u) * 2u + g];
            uvec4 w6 = wsw[(warp + 48u) * 2u + g];
            uvec4 w7 = wsw[(warp + 56u) * 2u + g];
            if (g == 0u) {
                l00 += pdot(w0.x,x0.x)+pdot(w0.y,x0.y)+pdot(w0.z,x0.z)+pdot(w0.w,x0.w);
                if (q1) l01 += pdot(w0.x,x1.x)+pdot(w0.y,x1.y)+pdot(w0.z,x1.z)+pdot(w0.w,x1.w);
                l10 += pdot(w1.x,x0.x)+pdot(w1.y,x0.y)+pdot(w1.z,x0.z)+pdot(w1.w,x0.w);
                if (q1) l11 += pdot(w1.x,x1.x)+pdot(w1.y,x1.y)+pdot(w1.z,x1.z)+pdot(w1.w,x1.w);
                l20 += pdot(w2.x,x0.x)+pdot(w2.y,x0.y)+pdot(w2.z,x0.z)+pdot(w2.w,x0.w);
                if (q1) l21 += pdot(w2.x,x1.x)+pdot(w2.y,x1.y)+pdot(w2.z,x1.z)+pdot(w2.w,x1.w);
                l30 += pdot(w3.x,x0.x)+pdot(w3.y,x0.y)+pdot(w3.z,x0.z)+pdot(w3.w,x0.w);
                if (q1) l31 += pdot(w3.x,x1.x)+pdot(w3.y,x1.y)+pdot(w3.z,x1.z)+pdot(w3.w,x1.w);
                l40 += pdot(w4.x,x0.x)+pdot(w4.y,x0.y)+pdot(w4.z,x0.z)+pdot(w4.w,x0.w);
                if (q1) l41 += pdot(w4.x,x1.x)+pdot(w4.y,x1.y)+pdot(w4.z,x1.z)+pdot(w4.w,x1.w);
                l50 += pdot(w5.x,x0.x)+pdot(w5.y,x0.y)+pdot(w5.z,x0.z)+pdot(w5.w,x0.w);
                if (q1) l51 += pdot(w5.x,x1.x)+pdot(w5.y,x1.y)+pdot(w5.z,x1.z)+pdot(w5.w,x1.w);
                l60 += pdot(w6.x,x0.x)+pdot(w6.y,x0.y)+pdot(w6.z,x0.z)+pdot(w6.w,x0.w);
                if (q1) l61 += pdot(w6.x,x1.x)+pdot(w6.y,x1.y)+pdot(w6.z,x1.z)+pdot(w6.w,x1.w);
                l70 += pdot(w7.x,x0.x)+pdot(w7.y,x0.y)+pdot(w7.z,x0.z)+pdot(w7.w,x0.w);
                if (q1) l71 += pdot(w7.x,x1.x)+pdot(w7.y,x1.y)+pdot(w7.z,x1.z)+pdot(w7.w,x1.w);
            } else {
                h00 += pdot(w0.x,x0.x)+pdot(w0.y,x0.y)+pdot(w0.z,x0.z)+pdot(w0.w,x0.w);
                if (q1) h01 += pdot(w0.x,x1.x)+pdot(w0.y,x1.y)+pdot(w0.z,x1.z)+pdot(w0.w,x1.w);
                h10 += pdot(w1.x,x0.x)+pdot(w1.y,x0.y)+pdot(w1.z,x0.z)+pdot(w1.w,x0.w);
                if (q1) h11 += pdot(w1.x,x1.x)+pdot(w1.y,x1.y)+pdot(w1.z,x1.z)+pdot(w1.w,x1.w);
                h20 += pdot(w2.x,x0.x)+pdot(w2.y,x0.y)+pdot(w2.z,x0.z)+pdot(w2.w,x0.w);
                if (q1) h21 += pdot(w2.x,x1.x)+pdot(w2.y,x1.y)+pdot(w2.z,x1.z)+pdot(w2.w,x1.w);
                h30 += pdot(w3.x,x0.x)+pdot(w3.y,x0.y)+pdot(w3.z,x0.z)+pdot(w3.w,x0.w);
                if (q1) h31 += pdot(w3.x,x1.x)+pdot(w3.y,x1.y)+pdot(w3.z,x1.z)+pdot(w3.w,x1.w);
                h40 += pdot(w4.x,x0.x)+pdot(w4.y,x0.y)+pdot(w4.z,x0.z)+pdot(w4.w,x0.w);
                if (q1) h41 += pdot(w4.x,x1.x)+pdot(w4.y,x1.y)+pdot(w4.z,x1.z)+pdot(w4.w,x1.w);
                h50 += pdot(w5.x,x0.x)+pdot(w5.y,x0.y)+pdot(w5.z,x0.z)+pdot(w5.w,x0.w);
                if (q1) h51 += pdot(w5.x,x1.x)+pdot(w5.y,x1.y)+pdot(w5.z,x1.z)+pdot(w5.w,x1.w);
                h60 += pdot(w6.x,x0.x)+pdot(w6.y,x0.y)+pdot(w6.z,x0.z)+pdot(w6.w,x0.w);
                if (q1) h61 += pdot(w6.x,x1.x)+pdot(w6.y,x1.y)+pdot(w6.z,x1.z)+pdot(w6.w,x1.w);
                h70 += pdot(w7.x,x0.x)+pdot(w7.y,x0.y)+pdot(w7.z,x0.z)+pdot(w7.w,x0.w);
                if (q1) h71 += pdot(w7.x,x1.x)+pdot(w7.y,x1.y)+pdot(w7.z,x1.z)+pdot(w7.w,x1.w);
            }
        }
        {
            float xs0 = xsc[lane];
            float xs1 = q1 ? xsc[lane + 32u] : 0.0;
            float s00 = ws0[warp + 0u], s01 = ws1[warp + 0u];
            a00 += float(l00) * (s00 * xs0) + float(h00) * (s01 * xs0);
            if (q1) a01 += float(l01) * (s00 * xs1) + float(h01) * (s01 * xs1);
            float s10 = ws0[warp + 8u], s11 = ws1[warp + 8u];
            a10 += float(l10) * (s10 * xs0) + float(h10) * (s11 * xs0);
            if (q1) a11 += float(l11) * (s10 * xs1) + float(h11) * (s11 * xs1);
            float s20 = ws0[warp + 16u], s21 = ws1[warp + 16u];
            a20 += float(l20) * (s20 * xs0) + float(h20) * (s21 * xs0);
            if (q1) a21 += float(l21) * (s20 * xs1) + float(h21) * (s21 * xs1);
            float s30 = ws0[warp + 24u], s31 = ws1[warp + 24u];
            a30 += float(l30) * (s30 * xs0) + float(h30) * (s31 * xs0);
            if (q1) a31 += float(l31) * (s30 * xs1) + float(h31) * (s31 * xs1);
            float s40 = ws0[warp + 32u], s41 = ws1[warp + 32u];
            a40 += float(l40) * (s40 * xs0) + float(h40) * (s41 * xs0);
            if (q1) a41 += float(l41) * (s40 * xs1) + float(h41) * (s41 * xs1);
            float s50 = ws0[warp + 40u], s51 = ws1[warp + 40u];
            a50 += float(l50) * (s50 * xs0) + float(h50) * (s51 * xs0);
            if (q1) a51 += float(l51) * (s50 * xs1) + float(h51) * (s51 * xs1);
            float s60 = ws0[warp + 48u], s61 = ws1[warp + 48u];
            a60 += float(l60) * (s60 * xs0) + float(h60) * (s61 * xs0);
            if (q1) a61 += float(l61) * (s60 * xs1) + float(h61) * (s61 * xs1);
            float s70 = ws0[warp + 56u], s71 = ws1[warp + 56u];
            a70 += float(l70) * (s70 * xs0) + float(h70) * (s71 * xs0);
            if (q1) a71 += float(l71) * (s70 * xs1) + float(h71) * (s71 * xs1);
        }
#else
        int d00 = 0;
        int d01 = 0;
        int d10 = 0;
        int d11 = 0;
        int d20 = 0;
        int d21 = 0;
        int d30 = 0;
        int d31 = 0;
        int d40 = 0;
        int d41 = 0;
        int d50 = 0;
        int d51 = 0;
        int d60 = 0;
        int d61 = 0;
        int d70 = 0;
        int d71 = 0;
        for (uint g = 0u; g < 2u; g++) {
            uvec4 x0 = xsw[lane * 3u + g];
            uvec4 x1 = uvec4(0u);
            if (q1) x1 = xsw[(lane + 32u) * 3u + g];
            uvec4 w0 = wsw[(warp + 0u) * 2u + g];
            d00 += pdot(w0.x,x0.x)+pdot(w0.y,x0.y)+pdot(w0.z,x0.z)+pdot(w0.w,x0.w);
            if (q1) d01 += pdot(w0.x,x1.x)+pdot(w0.y,x1.y)+pdot(w0.z,x1.z)+pdot(w0.w,x1.w);
            uvec4 w1 = wsw[(warp + 8u) * 2u + g];
            d10 += pdot(w1.x,x0.x)+pdot(w1.y,x0.y)+pdot(w1.z,x0.z)+pdot(w1.w,x0.w);
            if (q1) d11 += pdot(w1.x,x1.x)+pdot(w1.y,x1.y)+pdot(w1.z,x1.z)+pdot(w1.w,x1.w);
            uvec4 w2 = wsw[(warp + 16u) * 2u + g];
            d20 += pdot(w2.x,x0.x)+pdot(w2.y,x0.y)+pdot(w2.z,x0.z)+pdot(w2.w,x0.w);
            if (q1) d21 += pdot(w2.x,x1.x)+pdot(w2.y,x1.y)+pdot(w2.z,x1.z)+pdot(w2.w,x1.w);
            uvec4 w3 = wsw[(warp + 24u) * 2u + g];
            d30 += pdot(w3.x,x0.x)+pdot(w3.y,x0.y)+pdot(w3.z,x0.z)+pdot(w3.w,x0.w);
            if (q1) d31 += pdot(w3.x,x1.x)+pdot(w3.y,x1.y)+pdot(w3.z,x1.z)+pdot(w3.w,x1.w);
            uvec4 w4 = wsw[(warp + 32u) * 2u + g];
            d40 += pdot(w4.x,x0.x)+pdot(w4.y,x0.y)+pdot(w4.z,x0.z)+pdot(w4.w,x0.w);
            if (q1) d41 += pdot(w4.x,x1.x)+pdot(w4.y,x1.y)+pdot(w4.z,x1.z)+pdot(w4.w,x1.w);
            uvec4 w5 = wsw[(warp + 40u) * 2u + g];
            d50 += pdot(w5.x,x0.x)+pdot(w5.y,x0.y)+pdot(w5.z,x0.z)+pdot(w5.w,x0.w);
            if (q1) d51 += pdot(w5.x,x1.x)+pdot(w5.y,x1.y)+pdot(w5.z,x1.z)+pdot(w5.w,x1.w);
            uvec4 w6 = wsw[(warp + 48u) * 2u + g];
            d60 += pdot(w6.x,x0.x)+pdot(w6.y,x0.y)+pdot(w6.z,x0.z)+pdot(w6.w,x0.w);
            if (q1) d61 += pdot(w6.x,x1.x)+pdot(w6.y,x1.y)+pdot(w6.z,x1.z)+pdot(w6.w,x1.w);
            uvec4 w7 = wsw[(warp + 56u) * 2u + g];
            d70 += pdot(w7.x,x0.x)+pdot(w7.y,x0.y)+pdot(w7.z,x0.z)+pdot(w7.w,x0.w);
            if (q1) d71 += pdot(w7.x,x1.x)+pdot(w7.y,x1.y)+pdot(w7.z,x1.z)+pdot(w7.w,x1.w);
        }
        {
            float xs0 = xsc[lane], xf0 = xfs[lane];
            float xs1 = q1 ? xsc[lane + 32u] : 0.0;
            float xf1 = q1 ? xfs[lane + 32u] : 0.0;
            float s0 = ws0[warp + 0u], b0 = wb[warp + 0u];
            a00 += float(d00) * (s0 * xs0) + b0 * xf0;
            if (q1) a01 += float(d01) * (s0 * xs1) + b0 * xf1;
            float s1 = ws0[warp + 8u], b1 = wb[warp + 8u];
            a10 += float(d10) * (s1 * xs0) + b1 * xf0;
            if (q1) a11 += float(d11) * (s1 * xs1) + b1 * xf1;
            float s2 = ws0[warp + 16u], b2 = wb[warp + 16u];
            a20 += float(d20) * (s2 * xs0) + b2 * xf0;
            if (q1) a21 += float(d21) * (s2 * xs1) + b2 * xf1;
            float s3 = ws0[warp + 24u], b3 = wb[warp + 24u];
            a30 += float(d30) * (s3 * xs0) + b3 * xf0;
            if (q1) a31 += float(d31) * (s3 * xs1) + b3 * xf1;
            float s4 = ws0[warp + 32u], b4 = wb[warp + 32u];
            a40 += float(d40) * (s4 * xs0) + b4 * xf0;
            if (q1) a41 += float(d41) * (s4 * xs1) + b4 * xf1;
            float s5 = ws0[warp + 40u], b5 = wb[warp + 40u];
            a50 += float(d50) * (s5 * xs0) + b5 * xf0;
            if (q1) a51 += float(d51) * (s5 * xs1) + b5 * xf1;
            float s6 = ws0[warp + 48u], b6 = wb[warp + 48u];
            a60 += float(d60) * (s6 * xs0) + b6 * xf0;
            if (q1) a61 += float(d61) * (s6 * xs1) + b6 * xf1;
            float s7 = ws0[warp + 56u], b7 = wb[warp + 56u];
            a70 += float(d70) * (s7 * xs0) + b7 * xf0;
            if (q1) a71 += float(d71) * (s7 * xs1) + b7 * xf1;
        }
#endif
        barrier();
    }
    uint tok0 = t0 + lane;
    uint tok1 = tok0 + 32u;
    bool v0 = lane < ntile;
    bool v1 = lane + 32u < ntile;
    uint row0 = r0 + warp + 0u;
    if (row0 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row0, a00);
        if (v1) S2(y_off + tok1 * y_stride + row0, a01);
    }
    uint row1 = r0 + warp + 8u;
    if (row1 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row1, a10);
        if (v1) S2(y_off + tok1 * y_stride + row1, a11);
    }
    uint row2 = r0 + warp + 16u;
    if (row2 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row2, a20);
        if (v1) S2(y_off + tok1 * y_stride + row2, a21);
    }
    uint row3 = r0 + warp + 24u;
    if (row3 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row3, a30);
        if (v1) S2(y_off + tok1 * y_stride + row3, a31);
    }
    uint row4 = r0 + warp + 32u;
    if (row4 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row4, a40);
        if (v1) S2(y_off + tok1 * y_stride + row4, a41);
    }
    uint row5 = r0 + warp + 40u;
    if (row5 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row5, a50);
        if (v1) S2(y_off + tok1 * y_stride + row5, a51);
    }
    uint row6 = r0 + warp + 48u;
    if (row6 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row6, a60);
        if (v1) S2(y_off + tok1 * y_stride + row6, a61);
    }
    uint row7 = r0 + warp + 56u;
    if (row7 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row7, a70);
        if (v1) S2(y_off + tok1 * y_stride + row7, a71);
    }
}

#else
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint rows = P(0), cols = P(1), n_tok = P(2), type = P(3);
    uint w_off = P(4), w_row0 = P(5);
    uint y_stride = P(6), y_off = P(7);
    uint t0 = gl_WorkGroupID.x * 64u;
    uint r0 = gl_WorkGroupID.y * 32u;
    uint ntile = n_tok > t0 ? n_tok - t0 : 0u;
    if (ntile > 64u) ntile = 64u;
    bool q1 = ntile > 32u;
    uint rb = q4_row_bytes(type, cols);
    uint nb32 = cols >> 5u;
    uint qwords = cols >> 2u;
    float a00 = 0.0, a01 = 0.0;
    float a10 = 0.0, a11 = 0.0;
    float a20 = 0.0, a21 = 0.0;
    float a30 = 0.0, a31 = 0.0;
    for (uint kb = 0; kb < cols; kb += 32u) {
        uint wk_base = kb >> 2u;
        uint wb_base = kb >> 5u;
        {
            uint wr = tid >> 3u;
            uint k4 = tid & 7u;
            uint r = r0 + wr;
            uint word = 0u;
            float s0 = 0.0, s1 = 0.0, bias = 0.0;
            if (r < rows) {
                uint base = w_off + (w_row0 + r) * rb;
                word = w_word(base, kb, k4);
                if (k4 == 0u) w_meta(base, kb, s0, s1, bias);
            }
            wsw[wr * 2u + (k4 >> 2u)][k4 & 3u] = word;
            if (k4 == 0u) {
                ws0[wr] = s0; ws1[wr] = s1; wb[wr] = bias;
            }
        }
        {
            uint nw = ntile * 8u;
            for (uint idx = tid; idx < nw; idx += 256u) {
                uint xt = idx >> 3u;
                uint w = idx & 7u;
                uint tok = t0 + xt;
                xsw[xt * 3u + (w >> 2u)][w & 3u] = e1[tok * qwords + wk_base + w];
            }
            if (tid < ntile) {
                uint bi = (t0 + tid) * nb32 + wb_base;
                xsc[tid] = F3(bi);
                xfs[tid] = F4(bi);
            }
        }
        barrier();
        uvec4 x0a = xsw[lane * 3u + 0u];
        uvec4 x0b = xsw[lane * 3u + 1u];
        uvec4 x1a = uvec4(0u), x1b = uvec4(0u);
        if (q1) {
            x1a = xsw[(lane + 32u) * 3u + 0u];
            x1b = xsw[(lane + 32u) * 3u + 1u];
        }
        uvec4 w0a = wsw[(warp +  0u) * 2u + 0u];
        uvec4 w0b = wsw[(warp +  0u) * 2u + 1u];
        uvec4 w1a = wsw[(warp +  8u) * 2u + 0u];
        uvec4 w1b = wsw[(warp +  8u) * 2u + 1u];
        uvec4 w2a = wsw[(warp + 16u) * 2u + 0u];
        uvec4 w2b = wsw[(warp + 16u) * 2u + 1u];
        uvec4 w3a = wsw[(warp + 24u) * 2u + 0u];
        uvec4 w3b = wsw[(warp + 24u) * 2u + 1u];
#define PD4(W,X) (pdot((W).x,(X).x) + pdot((W).y,(X).y) + pdot((W).z,(X).z) + pdot((W).w,(X).w))
        int l00 = PD4(w0a, x0a), l01 = q1 ? PD4(w0a, x1a) : 0;
        int l10 = PD4(w1a, x0a), l11 = q1 ? PD4(w1a, x1a) : 0;
        int l20 = PD4(w2a, x0a), l21 = q1 ? PD4(w2a, x1a) : 0;
        int l30 = PD4(w3a, x0a), l31 = q1 ? PD4(w3a, x1a) : 0;
        int h00 = PD4(w0b, x0b), h01 = q1 ? PD4(w0b, x1b) : 0;
        int h10 = PD4(w1b, x0b), h11 = q1 ? PD4(w1b, x1b) : 0;
        int h20 = PD4(w2b, x0b), h21 = q1 ? PD4(w2b, x1b) : 0;
        int h30 = PD4(w3b, x0b), h31 = q1 ? PD4(w3b, x1b) : 0;
#undef PD4
        {
            float xs0 = xsc[lane], xf0 = xfs[lane];
            float r00 = ws0[warp + 0u], b0 = wb[warp + 0u];
            float r10 = ws0[warp + 8u], b1 = wb[warp + 8u];
            float r20 = ws0[warp + 16u], b2 = wb[warp + 16u];
            float r30 = ws0[warp + 24u], b3 = wb[warp + 24u];
#if GEMM_TYPE == 14
            float t00 = ws1[warp + 0u], t10 = ws1[warp + 8u];
            float t20 = ws1[warp + 16u], t30 = ws1[warp + 24u];
            a00 += float(l00) * (r00 * xs0) + float(h00) * (t00 * xs0);
            a10 += float(l10) * (r10 * xs0) + float(h10) * (t10 * xs0);
            a20 += float(l20) * (r20 * xs0) + float(h20) * (t20 * xs0);
            a30 += float(l30) * (r30 * xs0) + float(h30) * (t30 * xs0);
#else
            a00 += float(l00 + h00) * (r00 * xs0) + b0 * xf0;
            a10 += float(l10 + h10) * (r10 * xs0) + b1 * xf0;
            a20 += float(l20 + h20) * (r20 * xs0) + b2 * xf0;
            a30 += float(l30 + h30) * (r30 * xs0) + b3 * xf0;
#endif
            if (q1) {
                float xs1 = xsc[lane + 32u], xf1 = xfs[lane + 32u];
#if GEMM_TYPE == 14
                a01 += float(l01) * (r00 * xs1) + float(h01) * (t00 * xs1);
                a11 += float(l11) * (r10 * xs1) + float(h11) * (t10 * xs1);
                a21 += float(l21) * (r20 * xs1) + float(h21) * (t20 * xs1);
                a31 += float(l31) * (r30 * xs1) + float(h31) * (t30 * xs1);
#else
                a01 += float(l01 + h01) * (r00 * xs1) + b0 * xf1;
                a11 += float(l11 + h11) * (r10 * xs1) + b1 * xf1;
                a21 += float(l21 + h21) * (r20 * xs1) + b2 * xf1;
                a31 += float(l31 + h31) * (r30 * xs1) + b3 * xf1;
#endif
            }
        }
        barrier();
    }
    uint tok0 = t0 + lane;
    uint tok1 = tok0 + 32u;
    uint row0 = r0 + warp;
    uint row1 = row0 + 8u, row2 = row0 + 16u, row3 = row0 + 24u;
    bool v0 = lane < ntile;
    bool v1 = lane + 32u < ntile;
    if (row0 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row0, a00);
        if (v1) S2(y_off + tok1 * y_stride + row0, a01);
    }
    if (row1 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row1, a10);
        if (v1) S2(y_off + tok1 * y_stride + row1, a11);
    }
    if (row2 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row2, a20);
        if (v1) S2(y_off + tok1 * y_stride + row2, a21);
    }
    if (row3 < rows) {
        if (v0) S2(y_off + tok0 * y_stride + row3, a30);
        if (v1) S2(y_off + tok1 * y_stride + row3, a31);
    }
}

#endif
