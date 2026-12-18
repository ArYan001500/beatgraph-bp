// Layer functions shared by the HLS kernels. W is the flat int16 weight array (on-chip ROM or external memory).
// Every function reproduces the quantization points of code/arch/fpga_fixedpoint_eval.py: inputs of Linear and
// Conv1d are codes at the layer's input fractional bits, outputs are rounded to the layer's output fractional bits,
// normalization outputs are rounded to their output fractional bits.
#ifndef LAYERS_H
#define LAYERS_H

#include "fxp.h"

// float vector -> codes
static void quant_vec(const float *x, int n, int f, code_t *y) {
    for (int i = 0; i < n; i++) y[i] = qf(x[i], f);
}

// codes (f_from) -> codes (f_to)
static void recode_vec(const code_t *x, int n, int f_from, int f_to, code_t *y) {
    for (int i = 0; i < n; i++) y[i] = recode(x[i], f_from, f_to);
}

// ---------------------------------------------------------------------------------------------- MAC engines
// One linear engine and one convolution engine. Each always reads and writes its own buffers (ENG_*), so HLS builds
// exactly one instance of each, shared by every layer; the wrappers below copy a layer's input in and its output out.
#ifndef ENG_CBUF
#define ENG_CBUF 4096          // largest convolution input or output (channels x samples), set by the kernel
#endif
#define ENG_LBUF 512           // largest linear input
static code_t ENG_CX[ENG_CBUF], ENG_CY[ENG_CBUF];
static float ENG_LXF[ENG_LBUF];
static code_t ENG_LX[ENG_LBUF], ENG_LY[ENG_LBUF];

// ENG_LY = W q(ENG_LXF) + b, the input quantized at L.fin
static void lin_engine(const code_t *W, Lin L) {
#pragma HLS INLINE off
    for (int i = 0; i < L.nin; i++) ENG_LX[i] = qf(ENG_LXF[i], L.fin);
    for (int o = 0; o < L.nout; o++) {
        acc_t acc = 0;
        for (int i = 0; i < L.nin; i++) {
#pragma HLS PIPELINE II=1
            acc += (acc_t)W[L.w + o * L.nin + i] * (acc_t)ENG_LX[i];
        }
        int sc = L.fw + L.fin;
        if (L.b >= 0) acc = add_bias(acc, sc, W[L.b + o], L.fb);
        ENG_LY[o] = requant(acc, sc, L.fout);
    }
}

// y = W x + b; x: nin codes at L.fin (passed as their exact values, so the engine's quantization returns them
// unchanged); y: nout codes at L.fout
static inline void linear(const code_t *W, Lin L, const code_t *x, code_t *y) {
#pragma HLS INLINE
    for (int i = 0; i < L.nin; i++) ENG_LXF[i] = dq(x[i], L.fin);
    lin_engine(W, L);
    for (int o = 0; o < L.nout; o++) y[o] = ENG_LY[o];
}

// float input vector -> quantize at L.fin -> linear
static inline void linear_f(const code_t *W, Lin L, const float *x, code_t *y) {
#pragma HLS INLINE
    for (int i = 0; i < L.nin; i++) ENG_LXF[i] = x[i];
    lin_engine(W, L);
    for (int o = 0; o < L.nout; o++) y[o] = ENG_LY[o];
}

// Conv1d, PyTorch layout: ENG_CX [cin][lin] codes at C.fin, weight [cout][cin/groups][k] -> ENG_CY [cout][lout] at
// C.fout. The reduction over input channels and taps is one pipelined loop (one multiply-accumulate per cycle).
static int conv_engine(const code_t *W, Cnv C, int lin) {
#pragma HLS INLINE off
    int lout = (lin + 2 * C.pad - C.k) / C.stride + 1;
    int cin_g = C.cin / C.groups, cout_g = C.cout / C.groups, nred = cin_g * C.k;
    for (int co = 0; co < C.cout; co++) {
        int g = co / cout_g;
        for (int t = 0; t < lout; t++) {
            acc_t acc = 0;
            int cl = 0, kk = 0;
            for (int j = 0; j < nred; j++) {
#pragma HLS PIPELINE II=1
                int pos = t * C.stride - C.pad + kk;
                if (pos >= 0 && pos < lin)
                    acc += (acc_t)W[C.w + (co * cin_g + cl) * C.k + kk] * (acc_t)ENG_CX[(g * cin_g + cl) * lin + pos];
                if (++kk == C.k) { kk = 0; cl++; }
            }
            int sc = C.fw + C.fin;
            if (C.b >= 0) acc = add_bias(acc, sc, W[C.b + co], C.fb);
            ENG_CY[co * lout + t] = requant(acc, sc, C.fout);
        }
    }
    return lout;
}

// LayerNorm engine over ENG_NX (n float features) -> ENG_NY codes at Nm.fout
#define ENG_NBUF 64
static float ENG_NX[ENG_NBUF];
static code_t ENG_NY[ENG_NBUF];
static void ln_engine(const code_t *W, Nrm Nm) {
#pragma HLS INLINE off
    float mean = 0.0f;
    for (int i = 0; i < Nm.n; i++) mean += ENG_NX[i];
    mean /= (float)Nm.n;
    float var = 0.0f;
    for (int i = 0; i < Nm.n; i++) { float d = ENG_NX[i] - mean; var += d * d; }
    var /= (float)Nm.n;
    float rstd = f_rsqrt(var + NORM_EPS);
    float bias = -rstd * mean;                           // same arrangement as the PyTorch CPU kernel
    for (int i = 0; i < Nm.n; i++)
        ENG_NY[i] = qf((ENG_NX[i] * rstd + bias) * dq(W[Nm.g + i], Nm.fg) + dq(W[Nm.b + i], Nm.fb), Nm.fout);
}

static inline void layernorm_f(const code_t *W, Nrm Nm, const float *x, code_t *y) {
#pragma HLS INLINE
    for (int i = 0; i < Nm.n; i++) ENG_NX[i] = x[i];
    ln_engine(W, Nm);
    for (int i = 0; i < Nm.n; i++) y[i] = ENG_NY[i];
}

// GroupNorm(1, C) over ENG_CY [C][len] codes (fx) -> ENG_CX codes at Nm.fout (between two convolutions)
static void groupnorm1(const code_t *W, Nrm Nm, int fx, int len) {
#pragma HLS INLINE off
    int n = Nm.n * len;
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += dq(ENG_CY[i], fx);
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = dq(ENG_CY[i], fx) - mean; var += d * d; }
    var /= (float)n;
    float rstd = f_rsqrt(var + NORM_EPS);
    for (int c = 0; c < Nm.n; c++) {
        float scale = rstd * dq(W[Nm.g + c], Nm.fg);
        float bias = -scale * mean + dq(W[Nm.b + c], Nm.fb);
        for (int tt = 0; tt < len; tt++)
            ENG_CX[c * len + tt] = qf(dq(ENG_CY[c * len + tt], fx) * scale + bias, Nm.fout);
    }
}

// in-place softmax over n values; entries with ok[i] == 0 get weight 0 (logit -inf)
static void softmax_masked(float *v, const unsigned char *ok, int n) {
#pragma HLS INLINE off
    float mx = -3.0e38f;
    for (int i = 0; i < n; i++) if (ok[i] && v[i] > mx) mx = v[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { v[i] = ok[i] ? f_exp(v[i] - mx) : 0.0f; s += v[i]; }
    for (int i = 0; i < n; i++) v[i] = v[i] / s;
}

// copies the layer descriptors (loaded with the weights) into the descriptor tables
static void load_desc(const int *d) {
    int p = 0;
    for (int i = 0; i < N_Lin; i++) { T_Lin[i] = {d[p], d[p + 1], d[p + 2], d[p + 3], d[p + 4], d[p + 5], d[p + 6], d[p + 7]}; p += 8; }
    for (int i = 0; i < N_Cnv; i++) {
        T_Cnv[i] = {d[p], d[p + 1], d[p + 2], d[p + 3], d[p + 4], d[p + 5], d[p + 6], d[p + 7], d[p + 8], d[p + 9],
                    d[p + 10], d[p + 11]};
        p += 12;
    }
    for (int i = 0; i < N_Nrm; i++) { T_Nrm[i] = {d[p], d[p + 1], d[p + 2], d[p + 3], d[p + 4], d[p + 5], d[p + 6], d[p + 7], d[p + 8]}; p += 9; }
    for (int i = 0; i < N_Emb; i++) { T_Emb[i] = {d[p], d[p + 1], d[p + 2], d[p + 3], d[p + 4]}; p += 5; }
    for (int i = 0; i < N_Par; i++) { T_Par[i] = {d[p], d[p + 1], d[p + 2]}; p += 3; }
}

#endif
