#include "kernels.h"
#include "scalar.h"
#include "../mmio.h"

#if !USE_XTC
// m = max s; e = EXP_LUT[clamp(m - s, 0, 255)]; p = min(127, (e * XRCP(sum e) + 2^23) >> 24)
void k_softmax(const int8_t *s, int t, const uint8_t *exp_lut, int8_t *p) {
    prof(PROF_SOFTMAX);
    uint8_t e[CTX];
    int32_t m = -128;
    for (int i = 0; i <= t; i++) if (s[i] > m) m = s[i];
    uint32_t sum = 0;
    for (int i = 0; i <= t; i++) {
        int32_t d = m - s[i];
        e[i] = exp_lut[d < 0 ? 0 : d > 255 ? 255 : d];
        sum += e[i];
    }
    uint32_t r = rcp32(sum);
    for (int i = 0; i < CTX; i++) {
        uint32_t v = i <= t ? (e[i] * r + (1u << 23)) >> 24 : 0;
        p[i] = (int8_t)(v > 127 ? 127 : v);
    }
    prof(PROF_OTHER);
}
#elif !defined(XTC_NO_SOFTMAX_OPT)
#include "xtc_util.h"
void k_softmax(const int8_t *s, int t, const uint8_t *exp_lut, int8_t *p) {
    (void)exp_lut;
    prof(PROF_SOFTMAX);
    int chunk = t >> 4;
    if (chunk == 0) {
        XLD(V0, s, 0);
        int32_t m = XMAX(V0, -128);
        XEXP(V4, V0, m);
        XMASKZ(V4, V4, t);
        uint32_t r = XRCP(XSUM(V4, 0));
        XSMNORM(V4, V4, r);
        XST(V4, p, 0);
        XBC_W(V0, 0);
        XST(V0, p, 16);
        XST(V0, p, 32);
        XST(V0, p, 48);
    } else if (chunk == 1) {
        XLD(V0, s, 0);
        XLD(V1, s, 16);
        int32_t m = XMAX(V1, XMAX(V0, -128));
        XEXP(V4, V0, m);
        XEXP(V5, V1, m);
        XMASKZ(V5, V5, t);
        uint32_t r = XRCP(XSUM(V5, XSUM(V4, 0)));
        XSMNORM(V4, V4, r);
        XSMNORM(V5, V5, r);
        XST(V4, p, 0);
        XST(V5, p, 16);
        XBC_W(V0, 0);
        XST(V0, p, 32);
        XST(V0, p, 48);
    } else if (chunk == 2) {
        XLD(V0, s, 0);
        XLD(V1, s, 16);
        XLD(V2, s, 32);
        int32_t m = XMAX(V2, XMAX(V1, XMAX(V0, -128)));
        XEXP(V4, V0, m);
        XEXP(V5, V1, m);
        XEXP(V6, V2, m);
        XMASKZ(V6, V6, t);
        uint32_t r = XRCP(XSUM(V6, XSUM(V5, XSUM(V4, 0))));
        XSMNORM(V4, V4, r);
        XSMNORM(V5, V5, r);
        XSMNORM(V6, V6, r);
        XST(V4, p, 0);
        XST(V5, p, 16);
        XST(V6, p, 32);
        XBC_W(V0, 0);
        XST(V0, p, 48);
    } else {
        XLD(V0, s, 0);
        XLD(V1, s, 16);
        XLD(V2, s, 32);
        XLD(V3, s, 48);
        int32_t m = XMAX(V3, XMAX(V2, XMAX(V1, XMAX(V0, -128))));
        XEXP(V4, V0, m);
        XEXP(V5, V1, m);
        XEXP(V6, V2, m);
        XEXP(V7, V3, m);
        XMASKZ(V7, V7, t);
        uint32_t r = XRCP(XSUM(V7, XSUM(V6, XSUM(V5, XSUM(V4, 0)))));
        XSMNORM(V4, V4, r);
        XSMNORM(V5, V5, r);
        XSMNORM(V6, V6, r);
        XSMNORM(V7, V7, r);
        XST(V4, p, 0);
        XST(V5, p, 16);
        XST(V6, p, 32);
        XST(V7, p, 48);
    }
    prof(PROF_OTHER);
}
#else
#include "xtc_util.h"
void k_softmax(const int8_t *s, int t, const uint8_t *exp_lut, int8_t *p) {
    (void)exp_lut;
    prof(PROF_SOFTMAX);
    uint8_t e[CTX] __attribute__((aligned(16)));
    int n_chunk = t / 16 + 1;
    int32_t m = -128;
    for (int c = 0; c < n_chunk; c++) {
        XLD(V0, s, 16 * c);
        m = XMAX(V0, m);
    }
    for (int c = 0; c < n_chunk; c++) {
        XLD(V0, s, 16 * c);
        XEXP(V1, V0, m);
        XST(V1, e, 16 * c);
    }
    for (int i = t + 1; i < 16 * n_chunk; i++) e[i] = 0;
    uint32_t sum = 0;
    for (int c = 0; c < n_chunk; c++) {
        XLD(V1, e, 16 * c);
        sum = XSUM(V1, sum);
    }
    uint32_t r = XRCP(sum);
    for (int i = 0; i < CTX; i++) {
        uint32_t v = i < 16 * n_chunk ? (e[i] * r + (1u << 23)) >> 24 : 0;
        p[i] = (int8_t)(v > 127 ? 127 : v);
    }
    prof(PROF_OTHER);
}
#endif
