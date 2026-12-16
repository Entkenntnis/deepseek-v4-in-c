#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(std430, set = 0, binding = 0)  buffer B0  { uint e0[];  };
layout(std430, set = 0, binding = 1)  buffer B1  { uint e1[];  };
layout(std430, set = 0, binding = 2)  buffer B2  { uint e2[];  };
layout(std430, set = 0, binding = 3)  buffer B3  { uint e3[];  };
layout(std430, set = 0, binding = 4)  buffer B4  { uint e4[];  };
layout(std430, set = 0, binding = 5)  buffer B5  { uint e5[];  };
layout(std430, set = 0, binding = 6)  buffer B6  { uint e6[];  };
layout(std430, set = 0, binding = 7)  buffer B7  { uint e7[];  };
layout(std430, set = 0, binding = 8)  buffer B8  { uint e8[];  };
layout(std430, set = 0, binding = 9)  buffer B9  { uint e9[];  };
layout(std430, set = 0, binding = 10) buffer B10 { uint e10[]; };
layout(std430, set = 0, binding = 11) buffer B11 { uint e11[]; };
layout(std430, set = 0, binding = 12) buffer B12 { uint e12[]; };
layout(std430, set = 0, binding = 13) buffer B13 { uint e13[]; };
layout(std430, set = 0, binding = 14) buffer B14 { uint e14[]; };
layout(std430, set = 0, binding = 15) buffer B15 { uint e15[]; };
layout(push_constant) uniform PC { uint a[24]; } pc;

#define P(i)  (pc.a[i])
#define PF(i) uintBitsToFloat(pc.a[i])
#define F0(i)  uintBitsToFloat(e0[i])
#define F1(i)  uintBitsToFloat(e1[i])
#define F2(i)  uintBitsToFloat(e2[i])
#define F3(i)  uintBitsToFloat(e3[i])
#define F4(i)  uintBitsToFloat(e4[i])
#define F5(i)  uintBitsToFloat(e5[i])
#define F6(i)  uintBitsToFloat(e6[i])
#define F7(i)  uintBitsToFloat(e7[i])
#define F8(i)  uintBitsToFloat(e8[i])
#define F9(i)  uintBitsToFloat(e9[i])
#define F10(i) uintBitsToFloat(e10[i])
#define F11(i) uintBitsToFloat(e11[i])
#define F12(i) uintBitsToFloat(e12[i])
#define F13(i) uintBitsToFloat(e13[i])
#define F14(i) uintBitsToFloat(e14[i])
#define F15(i) uintBitsToFloat(e15[i])
#define S1(i,v)  (e1[i]  = floatBitsToUint(v))
#define S2(i,v)  (e2[i]  = floatBitsToUint(v))
#define S3(i,v)  (e3[i]  = floatBitsToUint(v))
#define S4(i,v)  (e4[i]  = floatBitsToUint(v))
#define S5(i,v)  (e5[i]  = floatBitsToUint(v))
#define S6(i,v)  (e6[i]  = floatBitsToUint(v))
#define S7(i,v)  (e7[i]  = floatBitsToUint(v))
#define S8(i,v)  (e8[i]  = floatBitsToUint(v))
#define S9(i,v)  (e9[i]  = floatBitsToUint(v))
#define S10(i,v) (e10[i] = floatBitsToUint(v))
#define S11(i,v) (e11[i] = floatBitsToUint(v))
#define S12(i,v) (e12[i] = floatBitsToUint(v))
#define S13(i,v) (e13[i] = floatBitsToUint(v))
#define S14(i,v) (e14[i] = floatBitsToUint(v))
#define S15(i,v) (e15[i] = floatBitsToUint(v))

float sigmoidf(float x) { return 1.0 / (1.0 + exp(-x)); }
float siluf(float x) { return x / (1.0 + exp(-x)); }
float softplusf(float x) {
    if (x > 20.0) return x;
    if (x < -20.0) return exp(x);
    return log(1.0 + exp(x));
}

float half_to_float(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint e = (h >> 10) & 31u;
    uint m = h & 1023u;
    uint bits;
    if (e == 0u) {
        if (m == 0u) bits = sign;
        else {
            e = 1u;
            while ((m & 1024u) == 0u) { m <<= 1; e--; }
            m &= 1023u;
            bits = sign | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    return uintBitsToFloat(bits);
}

uint u8w(uint o) { return (e0[o >> 2] >> ((o & 3u) * 8u)) & 255u; }
uint rd16(uint o) { return u8w(o) | (u8w(o + 1u) << 8); }
int i8(uint v) { return (v >= 128u) ? int(v) - 256 : int(v); }

uint q4_row_bytes(uint type, uint cols) {
    if (type == 0u) return cols * 4u;
    if (type == 1u || type == 30u) return cols * 2u;
    if (type == 8u) return (cols / 32u) * 34u;
    if (type == 20u) return (cols / 32u) * 18u;
    if (type == 101u) return (cols / 32u) * 20u;
    if (type == 12u) return (cols / 256u) * 144u;
    if (type == 13u) return (cols / 256u) * 176u;
    if (type == 14u) return (cols / 256u) * 210u;
    return 0u;
}

void k_scale_min(int j, uint sc, out uint d, out uint m) {
    if (j < 4) {
        d = u8w(sc + uint(j)) & 63u;
        m = u8w(sc + uint(j) + 4u) & 63u;
    } else {
        uint qj = u8w(sc + uint(j));
        uint qj4 = u8w(sc + uint(j) + 4u);
        uint qjm4 = u8w(sc + uint(j) - 4u);
        d = (qj4 & 15u) | ((qjm4 >> 6) << 4);
        m = (qj4 >> 4) | ((qj >> 6) << 4);
    }
}

const int kvals[16] = int[16](-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);

float decode_w(uint type, uint base, uint k) {
    if (type == 0u) {
        uint o = base + k * 4u;
        return uintBitsToFloat(e0[o >> 2]);
    }
    if (type == 1u) {
        return half_to_float(rd16(base + k * 2u));
    }
    if (type == 30u) {
        uint o = base + k * 2u;
        return uintBitsToFloat(rd16(o) << 16);
    }
    if (type == 8u) {
        uint blk = k / 32u;
        uint j = k - blk * 32u;
        uint b = base + blk * 34u;
        float d = half_to_float(rd16(b));
        return d * float(i8(u8w(b + 2u + j)));
    }
    if (type == 20u) {
        uint blk = k / 32u;
        uint j = k - blk * 32u;
        uint b = base + blk * 18u;
        float d = half_to_float(rd16(b));
        uint q = u8w(b + 2u + (j & 15u));
        uint nib = (j < 16u) ? (q & 15u) : (q >> 4);
        return d * float(kvals[nib]);
    }
    if (type == 101u) {
        uint blk = k / 32u;
        uint j = k - blk * 32u;
        uint b = base + blk * 20u;
        float d = half_to_float(rd16(b));
        float mn = half_to_float(rd16(b + 2u));
        uint q = u8w(b + 4u + (j & 15u));
        uint nib = (j < 16u) ? (q & 15u) : (q >> 4);
        return mn + d * float(nib);
    }
    if (type == 12u) {
        uint blk = k / 256u;
        uint w = k - blk * 256u;
        uint b = base + blk * 144u;
        float d = half_to_float(rd16(b));
        float mn = half_to_float(rd16(b + 2u));
        uint g = w / 64u;
        uint in64 = w - g * 64u;
        uint half32 = (in64 >= 32u) ? 1u : 0u;
        uint j = in64 & 31u;
        uint sd, sm;
        k_scale_min(int(g * 2u + half32), b + 4u, sd, sm);
        uint qb = u8w(b + 16u + g * 32u + j);
        uint nib = half32 == 0u ? (qb & 15u) : (qb >> 4);
        return d * float(sd) * float(nib) - mn * float(sm);
    }
    if (type == 13u) {
        uint blk = k / 256u;
        uint w = k - blk * 256u;
        uint b = base + blk * 176u;
        float d = half_to_float(rd16(b));
        float mn = half_to_float(rd16(b + 2u));
        uint g = w / 64u;
        uint in64 = w - g * 64u;
        uint half32 = (in64 >= 32u) ? 1u : 0u;
        uint j = in64 & 31u;
        uint sd, sm;
        k_scale_min(int(g * 2u + half32), b + 4u, sd, sm);
        uint qlb = u8w(b + 48u + g * 32u + j);
        uint nib = half32 == 0u ? (qlb & 15u) : (qlb >> 4);
        uint hb = u8w(b + 16u + j);
        uint bit = g * 2u + half32;
        if (((hb >> bit) & 1u) != 0u) nib += 16u;
        return d * float(sd) * float(nib) - mn * float(sm);
    }
    if (type == 14u) {
        uint blk = k / 256u;
        uint w = k - blk * 256u;
        uint b = base + blk * 210u;
        float d = half_to_float(rd16(b + 208u));
        uint nblk = w / 128u;
        uint r = w - nblk * 128u;
        uint which = r / 32u;
        uint i = r & 31u;
        uint ql = b + nblk * 64u;
        uint qh = b + 128u + nblk * 32u;
        uint scb = b + 192u + nblk * 8u;
        uint q;
        if (which == 0u) {
            q = (u8w(ql + i) & 15u) | (((u8w(qh + i) >> 0u) & 3u) << 4);
        } else if (which == 1u) {
            q = (u8w(ql + i + 32u) & 15u) | (((u8w(qh + i) >> 2u) & 3u) << 4);
        } else if (which == 2u) {
            q = (u8w(ql + i) >> 4) | (((u8w(qh + i) >> 4u) & 3u) << 4);
        } else {
            q = (u8w(ql + i + 32u) >> 4) | (((u8w(qh + i) >> 6u) & 3u) << 4);
        }
        int qs = int(q) - 32;
        uint is = i / 16u;
        uint sidx = is + which * 2u;
        int scv = i8(u8w(scb + sidx));
        return d * float(scv) * float(qs);
    }
    return 0.0;
}
