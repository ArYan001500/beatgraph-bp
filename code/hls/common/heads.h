// Change head, absolute head and elapsed-time gate (code/arch/model.py: predict_change, predict_abs, TimeGate),
// shared by the kernels. Requires the generated params.h (M_head_*, M_time_gate_*, MU) and layers.h.
#ifndef HEADS_H
#define HEADS_H

#include "layers.h"

// two-layer MLP with GELU: float input -> codes of the second layer
static void mlp2(const code_t *W, Lin a, Lin b, const float *x, code_t *y) {
#pragma HLS INLINE
    code_t h1[128];
    float g[128];
    linear_f(W, a, x, h1);
    for (int j = 0; j < a.nout; j++) g[j] = gelu(dq(h1[j], a.fout));
    linear_f(W, b, g, y);
}

// h: embedding of the scored window; hc: mean embedding of the calibration windows; cuff: SBP, DBP of the reading;
// dt: minutes since the end of the calibration windows. est = calibration-anchored SBP, DBP, calibration-free SBP,
// DBP, gated SBP, DBP.
static void heads(const code_t *W, const float h[64], const float hc[64], const float cuff[2], float dt, float *est) {
#pragma HLS INLINE
    float in[128];
    code_t yc[2], ya[2], tg[6];
    for (int d = 0; d < 64; d++) { in[d] = h[d] - hc[d]; in[64 + d] = hc[d]; }
    mlp2(W, M_head_change_0, M_head_change_2, in, yc);
    mlp2(W, M_head_abs_0, M_head_abs_2, h, ya);
    float ycal[2], yfree[2];
    for (int o = 0; o < 2; o++) {
        ycal[o] = dq(yc[o], M_head_change_2.fout) * 10.0f + cuff[o];
        yfree[o] = dq(ya[o], M_head_abs_2.fout) * 10.0f + MU[o];
    }
    float z[2] = {f_log1p(dt > 0.0f ? dt : 0.0f) / 5.48479693f, 0.0f};   // log1p(240)
    mlp2(W, M_time_gate_net_0, M_time_gate_net_2, z, tg);
    for (int o = 0; o < 2; o++) {
        float w[3];
        unsigned char ok[3] = {1, 1, 1};
        for (int c = 0; c < 3; c++) w[c] = dq(tg[o * 3 + c], M_time_gate_net_2.fout);
        softmax_masked(w, ok, 3);
        est[0 + o] = ycal[o];
        est[2 + o] = yfree[o];
        est[4 + o] = w[0] * cuff[o] + w[1] * ycal[o] + w[2] * yfree[o];
    }
}

#endif
