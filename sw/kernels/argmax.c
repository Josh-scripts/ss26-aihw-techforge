#include "kernels.h"
#include "scalar.h"
#include "../mmio.h"

#if !USE_XTC
int k_head_argmax(const int8_t *x, const int8_t *head_w) {
    prof(PROF_MATVEC);
    int best = 0;
    int32_t best_v = dot_i8(head_w, x, D_MODEL);
    for (int c = 1; c < 64; c++) {
        int32_t v = dot_i8(head_w + D_MODEL * c, x, D_MODEL);
        if (v > best_v) { best_v = v; best = c; }
    }
    prof(PROF_OTHER);
    return best;
}
#elif !defined(XTC_NO_STREAM_MV)
#include "xtc_util.h"
int k_head_argmax(const int8_t *x, const int8_t *head_w) {
    prof(PROF_MATVEC);
    XLD(V4, x, 0);
    XLD(V5, x, 16);
    XLD(V6, x, 32);
    XLD(V7, x, 48);
    int best = 0;
    int32_t best_v = -2147483647 - 1;
    const int8_t *wp = head_w;
    for (int g = 0; g < 16; g++) {
        XSDOT4(V1, wp, D_MODEL, 4, 0);
        wp += 256;
        int32_t v0 = XMV_X(V1, 0); if (v0 > best_v) { best_v = v0; best = 4 * g + 0; }
        int32_t v1 = XMV_X(V1, 1); if (v1 > best_v) { best_v = v1; best = 4 * g + 1; }
        int32_t v2 = XMV_X(V1, 2); if (v2 > best_v) { best_v = v2; best = 4 * g + 2; }
        int32_t v3 = XMV_X(V1, 3); if (v3 > best_v) { best_v = v3; best = 4 * g + 3; }
    }
    prof(PROF_OTHER);
    return best;
}
#else
#include "xtc_util.h"
int k_head_argmax(const int8_t *x, const int8_t *head_w) {
    prof(PROF_MATVEC);
    int best = 0;
    int32_t best_v = 0;
    for (int g = 0; g < 16; g++) {
        XBC_W(V1, 0);
        for (int k = 0; k < D_MODEL / 16; k++) {
            XLD(V0, x, 16 * k);
            ld_group(head_w + D_MODEL * 4 * g + 16 * k, D_MODEL);
            XMAC4(V1, V0, V4);
        }
        int32_t l[4] = { XMV_X(V1, 0), XMV_X(V1, 1), XMV_X(V1, 2), XMV_X(V1, 3) };
        for (int j = 0; j < 4; j++)
            if ((g == 0 && j == 0) || l[j] > best_v) { best_v = l[j]; best = 4 * g + j; }
    }
    prof(PROF_OTHER);
    return best;
}
#endif
