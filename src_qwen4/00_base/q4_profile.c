/* SPDX-License-Identifier: Apache-2.0 */
#include "q4_profile.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int g_init, g_on;
static double g_sec[Q4P_N];
static long g_tokens;

static void q4p_dump(void)
{
    static const char *names[Q4P_N] = {
        "hc", "attn", "moe", "head", "moe_bundle", "moe_shared",
        "moe_routed", "gdn_bundle", "gdn_recur", "gdn_out", "sa_proj",
        "sa_attend", "sa_out"
    };
    int i;
    if (!g_tokens) return;
    fprintf(stderr, "profile n=%ld", g_tokens);
    for (i = 0; i < Q4P_N; i++)
        fprintf(stderr, " %s=%.2f", names[i], g_sec[i] / (double)g_tokens * 1000.0);
    fprintf(stderr, " ms/token\n");
    fflush(stderr);
}

int q4p_on(void)
{
    if (!g_init) {
        const char *e = getenv("QW4_PROFILE");
        g_on = e && e[0] && e[0] != '0';
        g_init = 1;
        if (g_on) atexit(q4p_dump);
    }
    return g_on;
}

double q4p_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void q4p_add(int slot, double t0)
{
    if (slot >= 0 && slot < Q4P_N) g_sec[slot] += q4p_now() - t0;
}

void q4p_token(void)
{
    if (g_on) g_tokens++;
}
