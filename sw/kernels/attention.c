#include "kernels.h"
#include "scalar.h"
#include "../mmio.h"

#if !USE_XTC

void k_attn_scores(const int8_t *q_h,
                   const int8_t *kc_h,
                   int t, const att_t *a,
                   int8_t *s) {
    prof(PROF_ATTENTION);

    for (int i = 0; i <= t; i++)
        s[i] = requant(
            dot_i8(q_h, kc_h + CTX * i, D_HEAD),
            a->m_att, a->s_att);

    prof(PROF_OTHER);
}

void k_attn_pv(const int8_t *p,
               const int8_t *vt_h,
               int t, const att_t *a,
               int8_t *out_h) {
    prof(PROF_ATTENTION);

    for (int d = 0; d < D_HEAD; d++)
        out_h[d] = requant(
            dot_i8(p, vt_h + CTX * d, t + 1),
            a->m_pv, a->s_pv);

    prof(PROF_OTHER);
}

#else

#include "xtc_util.h"

#if !defined(XTC_NO_ATTN_OPT) && \
    !defined(XTC_NO_STREAM_MV)

#ifndef XTC_NO_ATTN_UNROLL
// Four constant XRQ slots per output row avoid a runtime switch per group.
#define SCORE_GROUP(slot) do {                                          \
    XSDOT4(V1, keys + (slot) * 4 * CTX, CTX, 1, 0);                   \
    XRQ(V2, V1, scale, shift, slot);                                   \
} while (0)

void k_attn_scores(const int8_t *q_h, const int8_t *kc_h, int t,
                   const att_t *a, int8_t *s) {
    prof(PROF_ATTENTION);
    const int32_t scale = a->m_att;
    const uint32_t shift = a->s_att;
    XLD(V4, q_h, 0);

    const int8_t *keys = kc_h;
    int count = t + 1;
    while (count >= 16) {
        SCORE_GROUP(0);
        SCORE_GROUP(1);
        SCORE_GROUP(2);
        SCORE_GROUP(3);
        XST(V2, s, 0);
        count -= 16;
        s += 16;
        // Advance only when another chunk is needed (kc_h can be an interior pointer).
        if (count) keys += 16 * CTX;
    }
    if (count) {
        XBC_W(V2, NEG128x4);
        SCORE_GROUP(0);
        if (count > 4) SCORE_GROUP(1);
        if (count > 8) SCORE_GROUP(2);
        if (count > 12) SCORE_GROUP(3);
        XST(V2, s, 0);
        for (int i = count; i < ((count + 3) & ~3); ++i)
            s[i] = -128;
    }
    prof(PROF_OTHER);
}
#undef SCORE_GROUP

void k_attn_pv(const int8_t *p, const int8_t *vt_h, int t,
               const att_t *a, int8_t *out_h) {
    prof(PROF_ATTENTION);
    const int chunks = (t >> 4) + 1;
    const int32_t scale = a->m_pv;
    const uint32_t shift = a->s_pv;
    XLD(V4, p, 0);
    if (chunks >= 2) XLD(V5, p, 16);
    if (chunks >= 3) XLD(V6, p, 32);
    if (chunks >= 4) XLD(V7, p, 48);
    XSDOT4(V1, vt_h, CTX, chunks, 0);
    XRQ(V2, V1, scale, shift, 0);
    XSDOT4(V1, vt_h + 4 * CTX, CTX, chunks, 0);
    XRQ(V2, V1, scale, shift, 1);
    XSDOT4(V1, vt_h + 8 * CTX, CTX, chunks, 0);
    XRQ(V2, V1, scale, shift, 2);
    XSDOT4(V1, vt_h + 12 * CTX, CTX, chunks, 0);
    XRQ(V2, V1, scale, shift, 3);
    XST(V2, out_h, 0);
    prof(PROF_OTHER);
}
#else
// Phase 2 ATTN_OPT:
// Stream key rows directly from DTCM.
void k_attn_scores(const int8_t *q_h,
                   const int8_t *kc_h,
                   int t, const att_t *a,
                   int8_t *s) {
    prof(PROF_ATTENTION);

    int n_grp = t / 4 + 1;

    // Keep the query resident in V4.
    XLD(V4, q_h, 0);
    XBC_W(V2, NEG128x4);

    for (int g = 0; g < n_grp; g++) {

        // Four key rows, one 16-byte chunk each.
        XSDOT4(V1,
               kc_h + CTX * 4 * g,
               CTX, 1, 0);

        rq_v1_to_v2(g % 4, 0,
                    a->m_att, a->s_att);

        if (g % 4 == 3 || g == n_grp - 1) {
            XST(V2, s, 16 * (g / 4));
            XBC_W(V2, NEG128x4);
        }
    }

    // Preserve causal masking behavior.
    for (int i = t + 1; i < 4 * n_grp; i++)
        s[i] = -128;

    prof(PROF_OTHER);
}

// Keep probability chunks resident in vector
// registers and stream transposed value rows.
void k_attn_pv(const int8_t *p,
               const int8_t *vt_h,
               int t, const att_t *a,
               int8_t *out_h) {
    prof(PROF_ATTENTION);

    int n_chunk = t / 16 + 1;

    XLD(V4, p, 0);

    if (n_chunk >= 2)
        XLD(V5, p, 16);

    if (n_chunk >= 3)
        XLD(V6, p, 32);

    if (n_chunk >= 4)
        XLD(V7, p, 48);

    for (int dg = 0; dg < D_HEAD / 4; dg++) {

        XSDOT4(V1,
               vt_h + CTX * 4 * dg,
               CTX, n_chunk, 0);

        rq_v1_to_v2(dg, 0,
                    a->m_pv, a->s_pv);
    }

    XST(V2, out_h, 0);

    prof(PROF_OTHER);
}

#endif

#else

// Original XMAC4 implementation.
// Used when ATTN_OPT or STREAM_MV is disabled.

void k_attn_scores(const int8_t *q_h,
                   const int8_t *kc_h,
                   int t, const att_t *a,
                   int8_t *s) {
    prof(PROF_ATTENTION);

    int n_grp = t / 4 + 1;

    XLD(V0, q_h, 0);
    XBC_W(V2, NEG128x4);

    for (int g = 0; g < n_grp; g++) {
        ld_group(kc_h + CTX * 4 * g, CTX);
        XBC_W(V1, 0);
        XMAC4(V1, V0, V4);

        rq_v1_to_v2(g % 4, 0,
                    a->m_att, a->s_att);

        if (g % 4 == 3 || g == n_grp - 1) {
            XST(V2, s, 16 * (g / 4));
            XBC_W(V2, NEG128x4);
        }
    }

    for (int i = t + 1; i < 4 * n_grp; i++)
        s[i] = -128;

    prof(PROF_OTHER);
}

void k_attn_pv(const int8_t *p,
               const int8_t *vt_h,
               int t, const att_t *a,
               int8_t *out_h) {
    prof(PROF_ATTENTION);

    int n_chunk = t / 16 + 1;

    for (int dg = 0; dg < D_HEAD / 4; dg++) {
        XBC_W(V1, 0);

        for (int c = 0; c < n_chunk; c++) {
            XLD(V0, p, 16 * c);

            ld_group(
                vt_h + CTX * 4 * dg + 16 * c,
                CTX);

            XMAC4(V1, V0, V4);
        }

        rq_v1_to_v2(dg, 0,
                    a->m_pv, a->s_pv);
    }

    XST(V2, out_h, 0);

    prof(PROF_OTHER);
}

#endif
#endif