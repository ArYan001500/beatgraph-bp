// XResNet1d50 with PPG input and the same heads as BeatGraph-BP, in 16-bit fixed point (reference:
// code/arch/external_baselines.py, ExternalBP, and the released xresnet1d50 of the PulseDB benchmark).
// Interface identical to beatgraph():
//   mode 2 = load the layer descriptors (desc) and, in WEIGHTS_ON_CHIP builds, the int16 weights (wgt) on chip,
//   mode 0 = calibration windows (out = embeddings), mode 1 = one scored window (out[0..63] = embedding,
//   out[64..69] = calibration-anchored, calibration-free and gated SBP/DBP).
// A window is the z-scored 10-s PPG strip, 1250 samples.
#ifndef PARAMS_H
#include "params.h"   // the generated header of the model (code/hls/gen/<model>/params.h)
#endif
#define ENG_CBUF (256 * 313)   // largest convolution input or output of this model
#include "../common/layers.h"
#include "../common/heads.h"

#define D 64
#define LIN 1250
#define CMAX 256
#define XBUF (CMAX * 313)   // largest activation: 256 channels x 313 samples (stage 1)

// residual stream (float): XS[p] is the input of a block, XS[1 - p] its output
static float XS[2][XBUF];

// ENG_CY (conv codes at fx) -> batch norm -> ReLU -> ENG_CX as codes at the next layer's input bits
static void bn_relu_to(const code_t *W, Nrm b, int fx, int len, int f_next) {
#pragma HLS INLINE off
    for (int c = 0; c < b.n; c++) {
        float alpha = f_rsqrt(BN_F[b.var + c] + NORM_EPS) * dq(W[b.g + c], b.fg);
        float beta = dq(W[b.b + c], b.fb) - BN_F[b.mean + c] * alpha;
        for (int i = 0; i < len; i++) {
#pragma HLS PIPELINE II=1
            code_t q = qf(dq(ENG_CY[c * len + i], fx) * alpha + beta, b.fout);
            ENG_CX[c * len + i] = recode(q > 0 ? q : (code_t)0, b.fout, f_next);
        }
    }
}

// XS[p] = (add ? XS[p] : 0) + batchnorm(ENG_CY), optionally followed by ReLU (float)
static void bn_accumulate(const code_t *W, Nrm b, int fx, int len, int add, int relu, int p) {
#pragma HLS INLINE off
    for (int c = 0; c < b.n; c++) {
        float alpha = f_rsqrt(BN_F[b.var + c] + NORM_EPS) * dq(W[b.g + c], b.fg);
        float beta = dq(W[b.b + c], b.fb) - BN_F[b.mean + c] * alpha;
        for (int i = 0; i < len; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=XS type=inter false
            float v = dq(qf(dq(ENG_CY[c * len + i], fx) * alpha + beta, b.fout), b.fout);
            if (add) v = XS[p][c * len + i] + v;
            if (relu) v = v > 0.0f ? v : 0.0f;
            XS[p][c * len + i] = v;
        }
    }
}

// XS[p] [n][len] float -> ENG_CX codes at f
static void quant_stream(int p, int n, int f) {
#pragma HLS INLINE off
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
        ENG_CX[i] = qf(XS[p][i], f);
    }
}

// residual block on XS[p] [ni][lin] -> XS[1 - p] [nf][lout]; out = ReLU(convpath(x) + idpath(x))
static int res_block(const code_t *W, const XBlock &B, int p, int lin) {
#pragma HLS INLINE
    int q = 1 - p;
    Cnv c0 = T_Cnv[B.c0], c1 = T_Cnv[B.c1], c2 = T_Cnv[B.c2], ic = T_Cnv[B.ic];
    Nrm b0 = T_Nrm[B.b0], b1 = T_Nrm[B.b1], b2 = T_Nrm[B.b2], ib = T_Nrm[B.ib];
    int lout = (lin + 2 * c1.pad - c1.k) / c1.stride + 1;
    int nf = c2.cout;
    // identity path first, into XS[q]
    if (B.has_ic) {
        quant_stream(p, ic.cin * lin, ic.fin);
        int li = conv_engine(W, ic, lin);
        bn_accumulate(W, ib, ic.fout, li, 0, 0, q);
    } else {
        for (int c = 0; c < nf; c++)
            for (int tt = 0; tt < lout; tt++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=XS type=inter false
                float idv;
                if (B.pool) {                       // AvgPool1d(2, ceil_mode=True): a last single element is divided by 1
                    int pp = 2 * tt;
                    idv = (pp + 1 < lin) ? (XS[p][c * lin + pp] + XS[p][c * lin + pp + 1]) / 2.0f : XS[p][c * lin + pp];
                } else {
                    idv = XS[p][c * lin + tt];
                }
                XS[q][c * lout + tt] = idv;
            }
    }
    quant_stream(p, c0.cin * lin, c0.fin);
    int l0 = conv_engine(W, c0, lin);
    bn_relu_to(W, b0, c0.fout, l0, c1.fin);
    int l1 = conv_engine(W, c1, l0);
    bn_relu_to(W, b1, c1.fout, l1, c2.fin);
    int l2 = conv_engine(W, c2, l1);
    bn_accumulate(W, b2, c2.fout, l2, 1, 1, q);
    return l2;
}

// one window through the network -> embedding h; scored = 1: also the three estimates est (heads and elapsed-time
// gate; hc, cuff, dt of the reading). Every window of every mode goes through this one function.
static void embed_window(const code_t *W, const float *win, int scored, const float hc[D], const float cuff[2], float dt,
                         float h[D], float est[6]) {
#pragma HLS INLINE off
    // one shared instance of every compute block and scalar function (smallest-area design rule)
#pragma HLS ALLOCATION function instances=lin_engine limit=1
#pragma HLS ALLOCATION function instances=conv_engine limit=1
#pragma HLS ALLOCATION function instances=quant_stream limit=1
#pragma HLS ALLOCATION function instances=softmax_masked limit=1
#pragma HLS ALLOCATION function instances=f_exp limit=1
#pragma HLS ALLOCATION function instances=f_erf limit=1
#pragma HLS ALLOCATION function instances=f_sin limit=1
#pragma HLS ALLOCATION function instances=f_cos limit=1
#pragma HLS ALLOCATION function instances=f_tanh limit=1
#pragma HLS ALLOCATION function instances=f_log1p limit=1
#pragma HLS ALLOCATION function instances=f_rsqrt limit=1
#pragma HLS ALLOCATION function instances=bn_relu_to limit=1
#pragma HLS ALLOCATION function instances=bn_accumulate limit=1
#pragma HLS ALLOCATION operation instances=fdiv limit=1
    // stem: three ConvLayers (conv, batch norm, ReLU), then MaxPool1d(3, 2, padding 1)
    for (int i = 0; i < LIN; i++) ENG_CX[i] = qf(win[i], M_enc_0_0.fin);
    int l = conv_engine(W, M_enc_0_0, LIN);
    bn_relu_to(W, M_enc_0_1, M_enc_0_0.fout, l, M_enc_1_0.fin);
    l = conv_engine(W, M_enc_1_0, l);
    bn_relu_to(W, M_enc_1_1, M_enc_1_0.fout, l, M_enc_2_0.fin);
    l = conv_engine(W, M_enc_2_0, l);
    bn_accumulate(W, M_enc_2_1, M_enc_2_0.fout, l, 0, 1, 1);
    int lp = (l + 2 - 3) / 2 + 1;
    for (int c = 0; c < 64; c++)
        for (int tt = 0; tt < lp; tt++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=XS type=inter false
            float m = -3.0e38f;
            for (int k = 0; k < 3; k++) {
                int pp = 2 * tt - 1 + k;
                if (pp >= 0 && pp < l) { float v = XS[1][c * l + pp]; if (v > m) m = v; }
            }
            XS[0][c * lp + tt] = m;
        }
    l = lp;
    for (int i = 0; i < NBLK; i++) l = res_block(W, XB[i], i & 1, l);   // even blocks XS[0] -> XS[1], odd back
    // head: concatenated max and average pooling, BatchNorm1d(512), Linear(512, 64)
    static float pooled[2 * CMAX];
    static code_t pi[2 * CMAX];
    for (int c = 0; c < CMAX; c++) {
        float mx = -3.0e38f, s = 0.0f;
        for (int tt = 0; tt < l; tt++) {
            float v = XS[0][c * l + tt];
            if (v > mx) mx = v;
            s += v;
        }
        pooled[c] = mx;
        pooled[CMAX + c] = s / (float)l;
    }
    for (int c = 0; c < 2 * CMAX; c++) {
        float alpha = f_rsqrt(BN_F[M_enc_8_2.var + c] + NORM_EPS) * dq(W[M_enc_8_2.g + c], M_enc_8_2.fg);
        float beta = dq(W[M_enc_8_2.b + c], M_enc_8_2.fb) - BN_F[M_enc_8_2.mean + c] * alpha;
        pi[c] = recode(qf(pooled[c] * alpha + beta, M_enc_8_2.fout), M_enc_8_2.fout, M_enc_8_4.fin);
    }
    code_t hcode[D];
    linear(W, M_enc_8_4, pi, hcode);
    for (int d = 0; d < D; d++) h[d] = dq(hcode[d], M_enc_8_4.fout);
    if (scored) heads(W, h, hc, cuff, dt, est);
}

void xresnet(int mode, int n_win, const float *win, const float aux[3], float *out, const code_t *wgt,
             const int *desc) {
#pragma HLS INTERFACE m_axi port=win offset=slave bundle=gmem depth=10000
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem depth=512
#pragma HLS INTERFACE m_axi port=wgt offset=slave bundle=gmem1 depth=931322
#pragma HLS INTERFACE m_axi port=desc offset=slave bundle=gmem1 depth=4096
#pragma HLS INTERFACE s_axilite port=aux
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=n_win
#pragma HLS INTERFACE s_axilite port=return
    // one shared instance of every compute block and scalar function (smallest-area design rule)
#pragma HLS ALLOCATION function instances=lin_engine limit=1
#pragma HLS ALLOCATION function instances=conv_engine limit=1
#pragma HLS ALLOCATION function instances=quant_stream limit=1
#pragma HLS ALLOCATION function instances=softmax_masked limit=1
#pragma HLS ALLOCATION function instances=f_exp limit=1
#pragma HLS ALLOCATION function instances=f_erf limit=1
#pragma HLS ALLOCATION function instances=f_sin limit=1
#pragma HLS ALLOCATION function instances=f_cos limit=1
#pragma HLS ALLOCATION function instances=f_tanh limit=1
#pragma HLS ALLOCATION function instances=f_log1p limit=1
#pragma HLS ALLOCATION function instances=f_rsqrt limit=1
#pragma HLS ALLOCATION function instances=bn_relu_to limit=1
#pragma HLS ALLOCATION function instances=bn_accumulate limit=1
#pragma HLS ALLOCATION operation instances=fdiv limit=1
#ifdef ACT_URAM
#pragma HLS BIND_STORAGE variable=XS type=ram_2p impl=uram
#pragma HLS ARRAY_RESHAPE variable=XS type=cyclic factor=2 dim=2
#endif
    static float hc[D], cuff[2];
#ifdef WEIGHTS_ON_CHIP
    static code_t WB[NW];
#pragma HLS BIND_STORAGE variable=WB type=ram_1p impl=uram
#pragma HLS ARRAY_RESHAPE variable=WB type=cyclic factor=4
    if (mode == 2) {
        load_desc(desc);
        for (int i = 0; i < NW; i++) {
#pragma HLS PIPELINE II=1
            WB[i] = wgt[i];
        }
        return;
    }
    const code_t *W = WB;
#else
    if (mode == 2) { load_desc(desc); return; }
    const code_t *W = wgt;
#endif
    static float wbuf[LIN];
    if (mode == 0) for (int d = 0; d < D; d++) hc[d] = 0.0f;
    // every window of every mode goes through the one call of embed_window below
    int npass = (mode == 0) ? n_win : 1;
    for (int w = 0; w < npass; w++) {
        float h[D], est[6];
        for (int i = 0; i < LIN; i++) wbuf[i] = win[w * LIN + i];
        embed_window(W, wbuf, mode == 1, hc, cuff, aux[2], h, est);
        if (mode == 0) {
            for (int d = 0; d < D; d++) { out[w * D + d] = h[d]; hc[d] += h[d]; }
            if (w == n_win - 1) {
                for (int d = 0; d < D; d++) hc[d] = hc[d] / (float)n_win;
                cuff[0] = aux[0];
                cuff[1] = aux[1];
            }
        } else {
            for (int d = 0; d < D; d++) out[d] = h[d];
            for (int e = 0; e < 6; e++) out[D + e] = est[e];
        }
    }
}
