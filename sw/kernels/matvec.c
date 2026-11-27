#include "kernels.h"
#include "scalar.h"
#include "../mmio.h"

// Shared by k_matvec and k_matmul (pure C): one token, no PROFILE writes.
void matvec_c(const int8_t *x, int n_in, const int8_t *w, int n_out,
              const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    for (int o = 0; o < n_out; o++) {
        int32_t acc = dot_i8(w + o * n_in, x, n_in);
        const rq_t *q = &rq[o / 4];
        int8_t v = requant(acc, r ? fold_m(q->m, r) : q->m, q->s);
        y[o] = (relu && v < 0) ? 0 : v;
    }
}

#if !USE_XTC
void k_matvec(const int8_t *x, int n_in, const int8_t *w, int n_out,
              const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    prof(PROF_MATVEC);
    matvec_c(x, n_in, w, n_out, rq, r, relu, y);
    prof(PROF_OTHER);
}
#elif !defined(XTC_NO_STREAM_MV)
#include "xtc_util.h"

void matvec_xtc(const int8_t *x, int n_in, const int8_t *w, int n_out,
                const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    if (n_in == 64) {
        XLD(V4, x, 0);
        XLD(V5, x, 16);
        XLD(V6, x, 32);
        XLD(V7, x, 48);
        const int8_t *wp = w;
        for (int g = 0; g < n_out / 4; g += 4) {
            int32_t m0 = r ? fold_m(rq[g + 0].m, r) : rq[g + 0].m;
            int32_t m1 = r ? fold_m(rq[g + 1].m, r) : rq[g + 1].m;
            int32_t m2 = r ? fold_m(rq[g + 2].m, r) : rq[g + 2].m;
            int32_t m3 = r ? fold_m(rq[g + 3].m, r) : rq[g + 3].m;
            XSDOT4(V1, wp, 64, 4, 0); wp += 256;
            if (relu) XRQ_R(V2, V1, m0, rq[g + 0].s, 0); else XRQ(V2, V1, m0, rq[g + 0].s, 0);
            XSDOT4(V1, wp, 64, 4, 0); wp += 256;
            if (relu) XRQ_R(V2, V1, m1, rq[g + 1].s, 1); else XRQ(V2, V1, m1, rq[g + 1].s, 1);
            XSDOT4(V1, wp, 64, 4, 0); wp += 256;
            if (relu) XRQ_R(V2, V1, m2, rq[g + 2].s, 2); else XRQ(V2, V1, m2, rq[g + 2].s, 2);
            XSDOT4(V1, wp, 64, 4, 0); wp += 256;
            if (relu) XRQ_R(V2, V1, m3, rq[g + 3].s, 3); else XRQ(V2, V1, m3, rq[g + 3].s, 3);
            XST(V2, y, 4 * g);
        }
    } else if (n_in == 256) {
#ifndef XTC_NO_STREAM_MV_V2
        // 192 bytes in V4..V15, 64 bytes in the four extra activation slots.
        XLD(V4, x, 0);    XLD(V5, x, 16);   XLD(V6, x, 32);   XLD(V7, x, 48);
        XLD(V8, x, 64);   XLD(V9, x, 80);   XLD(V10, x, 96);  XLD(V11, x, 112);
        XLD(V12, x, 128); XLD(V13, x, 144); XLD(V14, x, 160); XLD(V15, x, 176);
        XALD(0, x, 192); XALD(1, x, 208); XALD(2, x, 224); XALD(3, x, 240);
        const int8_t *wp = w;
        for (int g = 0; g < n_out / 4; g += 4) {
            int32_t m0 = r ? fold_m(rq[g + 0].m, r) : rq[g + 0].m;
            int32_t m1 = r ? fold_m(rq[g + 1].m, r) : rq[g + 1].m;
            int32_t m2 = r ? fold_m(rq[g + 2].m, r) : rq[g + 2].m;
            int32_t m3 = r ? fold_m(rq[g + 3].m, r) : rq[g + 3].m;
            XSDOT4_FULL(V1, wp, 256); wp += 1024;
            if (relu) XRQ_R(V2, V1, m0, rq[g + 0].s, 0); else XRQ(V2, V1, m0, rq[g + 0].s, 0);
            XSDOT4_FULL(V1, wp, 256); wp += 1024;
            if (relu) XRQ_R(V2, V1, m1, rq[g + 1].s, 1); else XRQ(V2, V1, m1, rq[g + 1].s, 1);
            XSDOT4_FULL(V1, wp, 256); wp += 1024;
            if (relu) XRQ_R(V2, V1, m2, rq[g + 2].s, 2); else XRQ(V2, V1, m2, rq[g + 2].s, 2);
            XSDOT4_FULL(V1, wp, 256); wp += 1024;
            if (relu) XRQ_R(V2, V1, m3, rq[g + 3].s, 3); else XRQ(V2, V1, m3, rq[g + 3].s, 3);
            XST(V2, y, 4 * g);
        }
#else
        int32_t acc[64] __attribute__((aligned(16)));
        XLD(V4, x, 0);   XLD(V5, x, 16);  XLD(V6, x, 32);  XLD(V7, x, 48);
        XLD(V8, x, 64);  XLD(V9, x, 80);  XLD(V10, x, 96); XLD(V11, x, 112);
        const int8_t *wp = w;
        for (int g = 0; g < n_out / 4; g++) {
            XSDOT4(V1, wp, 256, 8, 0);
            XST(V1, acc, 16 * g);
            wp += 1024;
        }
        XLD(V4, x, 128); XLD(V5, x, 144); XLD(V6, x, 160); XLD(V7, x, 176);
        XLD(V8, x, 192); XLD(V9, x, 208); XLD(V10, x, 224); XLD(V11, x, 240);
        wp = w + 128;
        for (int g = 0; g < n_out / 4; g += 4) {
            int32_t m0 = r ? fold_m(rq[g + 0].m, r) : rq[g + 0].m;
            int32_t m1 = r ? fold_m(rq[g + 1].m, r) : rq[g + 1].m;
            int32_t m2 = r ? fold_m(rq[g + 2].m, r) : rq[g + 2].m;
            int32_t m3 = r ? fold_m(rq[g + 3].m, r) : rq[g + 3].m;
            XLD(V1, acc, 16 * (g + 0)); XSDOT4(V1, wp, 256, 8, 1); wp += 1024;
            if (relu) XRQ_R(V2, V1, m0, rq[g + 0].s, 0); else XRQ(V2, V1, m0, rq[g + 0].s, 0);
            XLD(V1, acc, 16 * (g + 1)); XSDOT4(V1, wp, 256, 8, 1); wp += 1024;
            if (relu) XRQ_R(V2, V1, m1, rq[g + 1].s, 1); else XRQ(V2, V1, m1, rq[g + 1].s, 1);
            XLD(V1, acc, 16 * (g + 2)); XSDOT4(V1, wp, 256, 8, 1); wp += 1024;
            if (relu) XRQ_R(V2, V1, m2, rq[g + 2].s, 2); else XRQ(V2, V1, m2, rq[g + 2].s, 2);
            XLD(V1, acc, 16 * (g + 3)); XSDOT4(V1, wp, 256, 8, 1); wp += 1024;
            if (relu) XRQ_R(V2, V1, m3, rq[g + 3].s, 3); else XRQ(V2, V1, m3, rq[g + 3].s, 3);
            XST(V2, y, 4 * g);
        }
#endif
    } else {
        for (int g = 0; g < n_out / 4; g++) {
            XBC_W(V1, 0);
            for (int k = 0; k < n_in / 16; k++) {
                XLD(V0, x, 16 * k);
                ld_group(w + 4 * g * n_in + 16 * k, n_in);
                XMAC4(V1, V0, V4);
            }
            rq_v1_to_v2(g % 4, relu, r ? fold_m(rq[g].m, r) : rq[g].m, rq[g].s);
            if (g % 4 == 3) XST(V2, y, 4 * g - 12);
        }
    }
}

void k_matvec(const int8_t *x, int n_in, const int8_t *w, int n_out,
              const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    prof(PROF_MATVEC);
    matvec_xtc(x, n_in, w, n_out, rq, r, relu, y);
    prof(PROF_OTHER);
}
#else
#include "xtc_util.h"
void matvec_xtc(const int8_t *x, int n_in, const int8_t *w, int n_out,
                const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    for (int g = 0; g < n_out / 4; g++) {
        XBC_W(V1, 0);
        for (int k = 0; k < n_in / 16; k++) {
            XLD(V0, x, 16 * k);
            ld_group(w + 4 * g * n_in + 16 * k, n_in);
            XMAC4(V1, V0, V4);
        }
        rq_v1_to_v2(g % 4, relu, r ? fold_m(rq[g].m, r) : rq[g].m, rq[g].s);
        if (g % 4 == 3) XST(V2, y, 4 * g - 12);
    }
}

void k_matvec(const int8_t *x, int n_in, const int8_t *w, int n_out,
              const rq_t *rq, uint32_t r, int relu, int8_t *y) {
    prof(PROF_MATVEC);
    matvec_xtc(x, n_in, w, n_out, rq, r, relu, y);
    prof(PROF_OTHER);
}
#endif
