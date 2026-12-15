/* SPDX-License-Identifier: Apache-2.0
 * q4_profile.h - opt-in decode phase timers (QW4_PROFILE=1).
 * Disabled, the macros reduce to one predictable branch and no clock call. */
#ifndef Q4_PROFILE_H
#define Q4_PROFILE_H

enum {
    Q4P_HC = 0,
    Q4P_ATTN,
    Q4P_MOE,
    Q4P_HEAD,
    Q4P_MOE_BUNDLE,
    Q4P_MOE_SHARED,
    Q4P_MOE_ROUTED,
    Q4P_GDN_BUNDLE,
    Q4P_GDN_RECUR,
    Q4P_GDN_OUT,
    Q4P_SA_PROJ,
    Q4P_SA_ATTEND,
    Q4P_SA_OUT,
    Q4P_N
};

int q4p_on(void);
double q4p_now(void);
void q4p_add(int slot, double t0);
void q4p_token(void);

#define Q4P_T0() double _q4p_t = q4p_on() ? q4p_now() : 0.0
#define Q4P_ADD(slot) do { if (_q4p_t != 0.0) q4p_add((slot), _q4p_t); } while (0)

#endif
