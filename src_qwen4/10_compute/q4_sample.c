/* SPDX-License-Identifier: Apache-2.0 */
/* q4_sample.c - greedy / temperature / top-k / top-p sampler. */
#include "q4.h"

#include <stdlib.h>

static uint64_t splitmix64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float frand(uint64_t *st)
{
    return (float)((splitmix64(st) >> 11) & ((1ULL << 53) - 1)) / (float)(1ULL << 53);
}

typedef struct { float p; int id; } pick;

int q4_sample_token(const float *logits, int n, float temp, float top_p, int top_k,
                    uint64_t *rng)
{
    int k = top_k > 0 ? top_k : n, i, j, nh = 0;
    pick small[256], *h = small;
    float inv;

    if (temp <= 0.0f) {
        int best = 0;
        for (i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    if (k > n) k = n;
    if (k > 256) {
        h = (pick *)malloc((size_t)k * sizeof(pick));
        if (!h) return 0;
    }
    inv = 1.0f / temp;
    for (i = 0; i < n; i++) {
        float v = logits[i] * inv;
        if (nh < k) {
            int c = nh++;
            h[c].p = v; h[c].id = i;
            while (c > 0) {
                int p = (c - 1) / 2;
                if (h[p].p <= h[c].p) break;
                { pick t = h[p]; h[p] = h[c]; h[c] = t; }
                c = p;
            }
        } else if (v > h[0].p) {
            int c = 0;
            h[0].p = v; h[0].id = i;
            for (;;) {
                int a = 2 * c + 1, b = 2 * c + 2, sm = c;
                if (a < nh && h[a].p < h[sm].p) sm = a;
                if (b < nh && h[b].p < h[sm].p) sm = b;
                if (sm == c) break;
                { pick t = h[sm]; h[sm] = h[c]; h[c] = t; }
                c = sm;
            }
        }
    }
    for (i = 1; i < nh; i++) {
        pick key = h[i];
        for (j = i - 1; j >= 0 && h[j].p < key.p; j--) h[j + 1] = h[j];
        h[j + 1] = key;
    }
    {
        float mx = h[0].p, sum = 0.0f;
        for (i = 0; i < nh; i++) { h[i].p = q4_expf(h[i].p - mx); sum += h[i].p; }
        if (sum <= 0.0f) sum = 1.0f;
        for (i = 0; i < nh; i++) h[i].p /= sum;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f, sum = 0.0f;
        int cut = nh;
        for (i = 0; i < nh; i++) {
            cum += h[i].p;
            if (cum >= top_p) { cut = i + 1; break; }
        }
        for (i = 0; i < cut; i++) sum += h[i].p;
        if (sum > 0.0f) for (i = 0; i < cut; i++) h[i].p /= sum;
        nh = cut;
    }
    {
        float r = frand(rng), cum = 0.0f;
        int chosen = h[0].id;
        for (i = 0; i < nh; i++) {
            cum += h[i].p;
            chosen = h[i].id;
            if (r <= cum) break;
        }
        if (h != small) free(h);
        return chosen;
    }
}
