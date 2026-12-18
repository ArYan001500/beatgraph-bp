// BeatGraph-BP: the learned estimator of one reading in 16-bit fixed point (see code/arch/model.py, BeatGraphBP,
// and code/arch/train.py, predict_groups, for the reference computation).
//
// mode 2 (load): copies the layer descriptors (desc) and, in WEIGHTS_ON_CHIP builds, the int16 weights (wgt) on chip.
// mode 0 (calibration): n_win calibration windows; computes the calibration context (mean stage-1 inputs of the
//        valid beats), the embedding of every calibration window and their mean; out[w*64 + d] = embedding of
//        window w. aux[0], aux[1] = cuff SBP, DBP of the reading (kept for the scored windows).
// mode 1 (scored window): one window; aux[2] = minutes since the end of the calibration windows;
//        out[0..63] = embedding, out[64..65] = calibration-anchored SBP/DBP, out[66..67] = calibration-free SBP/DBP,
//        out[68..69] = elapsed-time-gated SBP/DBP.
// Window layout (float): see IN_* in params.h (packets, sizes, descriptors, latencies, quality, beat times, beat
// mask, log RR ratio).
#ifndef PARAMS_H
#include "params.h"   // the generated header of the model (code/hls/gen/<model>/params.h)
#endif
#include "../common/layers.h"
#include "../common/heads.h"

#define K 16
#define S 2
#define N 32
#define D 64
#define H 4
#define DK 16
#define PL 64
#define NDESC 8
#define RAW 73
#define NRBF 32
#define MAXCAL 8

static const int ENC_STEM[S] = {I_enc_ecg_stem, I_enc_ppgf_stem};
static const int B0_DW[S] = {I_enc_ecg_blocks_0_dw, I_enc_ppgf_blocks_0_dw};
static const int B0_NORM[S] = {I_enc_ecg_blocks_0_norm, I_enc_ppgf_blocks_0_norm};
static const int B0_PW1[S] = {I_enc_ecg_blocks_0_pw1, I_enc_ppgf_blocks_0_pw1};
static const int B0_PW2[S] = {I_enc_ecg_blocks_0_pw2, I_enc_ppgf_blocks_0_pw2};
static const int B1_DS[S] = {I_enc_ecg_blocks_1, I_enc_ppgf_blocks_1};
static const int B2_DW[S] = {I_enc_ecg_blocks_2_dw, I_enc_ppgf_blocks_2_dw};
static const int B2_NORM[S] = {I_enc_ecg_blocks_2_norm, I_enc_ppgf_blocks_2_norm};
static const int B2_PW1[S] = {I_enc_ecg_blocks_2_pw1, I_enc_ppgf_blocks_2_pw1};
static const int B2_PW2[S] = {I_enc_ecg_blocks_2_pw2, I_enc_ppgf_blocks_2_pw2};
static const int ENC_OUT[S] = {I_enc_ecg_out, I_enc_ppgf_out};
static const int DESC_NORM[S] = {I_desc_norm_ecg, I_desc_norm_ppgf};

// indices into T_Lin (q, k, v, db*, df*, o, ff*), T_Emb (eb) and T_Nrm (n1, n2)
struct GLayer { int q[S], k[S], v[S], db0, db2, df0, df2, o, ff0, ff2, eb, n1, n2; };
static const GLayer GL[3] = {
    {{I_layers_0_q_0, I_layers_0_q_1}, {I_layers_0_k_0, I_layers_0_k_1}, {I_layers_0_v_0, I_layers_0_v_1},
     I_layers_0_delay_bias_0, I_layers_0_delay_bias_2, I_layers_0_delay_filter_0, I_layers_0_delay_filter_2,
     I_layers_0_o, I_layers_0_ff_0, I_layers_0_ff_2, I_layers_0_edge_bias, I_layers_0_n1, I_layers_0_n2},
    {{I_layers_1_q_0, I_layers_1_q_1}, {I_layers_1_k_0, I_layers_1_k_1}, {I_layers_1_v_0, I_layers_1_v_1},
     I_layers_1_delay_bias_0, I_layers_1_delay_bias_2, I_layers_1_delay_filter_0, I_layers_1_delay_filter_2,
     I_layers_1_o, I_layers_1_ff_0, I_layers_1_ff_2, I_layers_1_edge_bias, I_layers_1_n1, I_layers_1_n2},
    {{I_layers_2_q_0, I_layers_2_q_1}, {I_layers_2_k_0, I_layers_2_k_1}, {I_layers_2_v_0, I_layers_2_v_1},
     I_layers_2_delay_bias_0, I_layers_2_delay_bias_2, I_layers_2_delay_filter_0, I_layers_2_delay_filter_2,
     I_layers_2_o, I_layers_2_ff_0, I_layers_2_ff_2, I_layers_2_edge_bias, I_layers_2_n1, I_layers_2_n2}};
struct Pool { int s0, s2; };   // indices into T_Lin
static const Pool POOLS[S + 1] = {{I_pool_0_score_0, I_pool_0_score_2}, {I_pool_1_score_0, I_pool_1_score_2},
                                  {I_cross_pool_score_0, I_cross_pool_score_2}};

// ---------------------------------------------------------------------------------------------- stage 1
// ConvNeXt block: x [c][len] codes (fx) -> r = x + pw2(gelu(pw1(norm(dw(x))))) as float [c][len]
static void convnext(const code_t *W, const Cnv &dw, const Nrm &nm, const Cnv &pw1, const Cnv &pw2,
                     const code_t *x, int fx, int c, int len, float *r) {
#pragma HLS INLINE
    for (int i = 0; i < c * len; i++) ENG_CX[i] = recode(x[i], fx, dw.fin);
    conv_engine(W, dw, len);                                    // ENG_CY at dw.fout
    groupnorm1(W, nm, dw.fout, len);                            // ENG_CX at nm.fout
    for (int i = 0; i < c * len; i++) ENG_CX[i] = recode(ENG_CX[i], nm.fout, pw1.fin);
    conv_engine(W, pw1, len);                                   // ENG_CY [2c][len] at pw1.fout
    for (int i = 0; i < 2 * c * len; i++) ENG_CX[i] = qf(gelu(dq(ENG_CY[i], pw1.fout)), pw2.fin);
    conv_engine(W, pw2, len);                                   // ENG_CY [c][len] at pw2.fout
    for (int i = 0; i < c * len; i++) r[i] = dq(x[i], fx) + dq(ENG_CY[i], pw2.fout);
}

// packet (64 samples) -> 64 codes at ENC_OUT[s].fout
static void packet_encoder(const code_t *W, int s, const float *pk, code_t *z) {
#pragma HLS INLINE
    static code_t c0[32 * PL], c1[64 * 32];
    static float r[64 * 64];
    for (int i = 0; i < PL; i++) ENG_CX[i] = qf(pk[i], T_Cnv[ENC_STEM[s]].fin);
    conv_engine(W, T_Cnv[ENC_STEM[s]], PL);                    // [32][64]
    for (int i = 0; i < 32 * PL; i++) c0[i] = ENG_CY[i];
    convnext(W, T_Cnv[B0_DW[s]], T_Nrm[B0_NORM[s]], T_Cnv[B0_PW1[s]], T_Cnv[B0_PW2[s]], c0, T_Cnv[ENC_STEM[s]].fout, 32, PL, r);
    for (int i = 0; i < 32 * PL; i++) ENG_CX[i] = qf(r[i], T_Cnv[B1_DS[s]].fin);
    int l1 = conv_engine(W, T_Cnv[B1_DS[s]], PL);              // [64][32]
    for (int i = 0; i < 64 * l1; i++) c1[i] = ENG_CY[i];
    convnext(W, T_Cnv[B2_DW[s]], T_Nrm[B2_NORM[s]], T_Cnv[B2_PW1[s]], T_Cnv[B2_PW2[s]], c1, T_Cnv[B1_DS[s]].fout, 64, l1, r);
    float mv[64];
    for (int c = 0; c < 64; c++) {
        float acc = 0.0f;
        for (int tt = 0; tt < l1; tt++) acc += r[c * l1 + tt];
        mv[c] = acc / (float)l1;
    }
    linear_f(W, T_Lin[ENC_OUT[s]], mv, z);
}

// stage-1 node features of one window: node state x0, stage-1 input raw (packet code + descriptors), validity, time
static void node_features(const code_t *W, const float *win, float x0[N][D], float raw[N][RAW],
                          unsigned char valid[N], float tm[N]) {
#pragma HLS INLINE
    for (int s = 0; s < S; s++) {
        for (int k = 0; k < K; k++) {
            int n = s * K + k;
            code_t z[D], dcode[NDESC + 1], te[16], hcode[D], ocode[D];
            packet_encoder(W, s, win + IN_PK + (s * K + k) * PL, z);
            float dv[NDESC + 1];
            for (int j = 0; j < NDESC; j++) dv[j] = win[IN_DESC + (s * K + k) * NDESC + j];
            dv[NDESC] = win[IN_SIZE + s * K + k];
            layernorm_f(W, T_Nrm[DESC_NORM[s]], dv, dcode);
            float lat_ms = win[IN_LAT + s * K + k];
            float lat = lat_ms / 1000.0f;
            float tin[16];
            for (int j = 0; j < 8; j++) {
                float a = lat * dq(W[M_t_lat_w.off + j], M_t_lat_w.f);
                tin[j] = f_sin(a);
                tin[8 + j] = f_cos(a);
            }
            linear_f(W, M_t_lat_proj, tin, te);
            float in[122];
            for (int j = 0; j < D; j++) in[j] = dq(z[j], T_Lin[ENC_OUT[s]].fout);
            for (int j = 0; j <= NDESC; j++) in[D + j] = dq(dcode[j], T_Nrm[DESC_NORM[s]].fout);
            for (int j = 0; j < 16; j++) in[73 + j] = dq(te[j], M_t_lat_proj.fout);
            for (int j = 0; j < 16; j++)
                in[89 + j] = dq(recode(W[M_beat_pos.w + k * 16 + j], M_beat_pos.fw, M_beat_pos.fout), M_beat_pos.fout);
            for (int j = 0; j < 16; j++)
                in[105 + j] = dq(recode(W[M_type_emb.w + s * 16 + j], M_type_emb.fw, M_type_emb.fout), M_type_emb.fout);
            in[121] = win[IN_RR + k];
            linear_f(W, M_node_mlp_0, in, hcode);
            float g[D];
            for (int j = 0; j < D; j++) g[j] = gelu(dq(hcode[j], M_node_mlp_0.fout));
            linear_f(W, M_node_mlp_2, g, ocode);
            for (int j = 0; j < D; j++) x0[n][j] = dq(ocode[j], M_node_mlp_2.fout);
            for (int j = 0; j < RAW; j++) raw[n][j] = in[j];
            valid[n] = (win[IN_BM + k] != 0.0f) && (win[IN_QUAL + s * K + k] != 0.0f);
            tm[n] = (win[IN_BT + k] + lat_ms) / 1000.0f;
        }
    }
}

// ---------------------------------------------------------------------------------------------- stage 3
static void rbf32(float d, float *r) {
#pragma HLS INLINE
    for (int i = 0; i < 16; i++) { float u = d - RBF_MU_F[i]; r[i] = f_exp(-RBF_G_F * (u * u)); }
    for (int i = 0; i < 16; i++) { float u = d - RBF_MU_C[i]; r[16 + i] = f_exp(-RBF_G_C * (u * u)); }
}

static void graph_layer(const code_t *W, const GLayer &G, float xs[N][D], const float gate[N],
                        const unsigned char valid[N], const float tm[N]) {
#pragma HLS INLINE
    static code_t y[N][D], qc[N][D], kc[N][D], vc[N][D];
    int fq[N], fk[N], fv[N];
    for (int n = 0; n < N; n++) {
        int tp = n / K;
        code_t yi[D];
        layernorm_f(W, T_Nrm[G.n1], xs[n], y[n]);
        recode_vec(y[n], D, T_Nrm[G.n1].fout, T_Lin[G.q[tp]].fin, yi);
        linear(W, T_Lin[G.q[tp]], yi, qc[n]);
        recode_vec(y[n], D, T_Nrm[G.n1].fout, T_Lin[G.k[tp]].fin, yi);
        linear(W, T_Lin[G.k[tp]], yi, kc[n]);
        recode_vec(y[n], D, T_Nrm[G.n1].fout, T_Lin[G.v[tp]].fin, yi);
        linear(W, T_Lin[G.v[tp]], yi, vc[n]);
        fq[n] = T_Lin[G.q[tp]].fout; fk[n] = T_Lin[G.k[tp]].fout; fv[n] = T_Lin[G.v[tp]].fout;
    }
    for (int i = 0; i < N; i++) {
        unsigned char ok[N];
        float att[H][N];
        for (int j = 0; j < N; j++) {
            ok[j] = (i == j) || (EDGE_TYPE[i][j] > 0 && valid[i] && valid[j]);
            if (!ok[j]) { for (int h = 0; h < H; h++) att[h][j] = 0.0f; continue; }
            float rb[NRBF];
            code_t db[H];
            rbf32(tm[j] - tm[i], rb);
            mlp2(W, T_Lin[G.db0], T_Lin[G.db2], rb, db);
            for (int h = 0; h < H; h++) {
                acc_t dot = 0;
                for (int d = 0; d < DK; d++) dot += (acc_t)qc[i][h * DK + d] * (acc_t)kc[j][h * DK + d];
                float lg = (float)dot * pow2f(-(fq[i] + fk[j])) / 4.0f;
                float eb = dq(recode(W[T_Emb[G.eb].w + EDGE_TYPE[i][j] * H + h], T_Emb[G.eb].fw, T_Emb[G.eb].fout), T_Emb[G.eb].fout);
                att[h][j] = lg + eb + dq(db[h], T_Lin[G.db2].fout);
            }
        }
        for (int h = 0; h < H; h++) {
            softmax_masked(att[h], ok, N);
            for (int j = 0; j < N; j++) att[h][j] *= gate[j];
        }
        float msg[D];
        for (int d = 0; d < D; d++) msg[d] = 0.0f;
        for (int j = 0; j < N; j++) {
            if (!ok[j]) continue;
            float rb[NRBF];
            code_t fc[D];
            rbf32(tm[j] - tm[i], rb);
            mlp2(W, T_Lin[G.df0], T_Lin[G.df2], rb, fc);
            for (int h = 0; h < H; h++)
                for (int d = 0; d < DK; d++) {
                    int c = h * DK + d;
                    float filt = sigmoidf_(dq(fc[c], T_Lin[G.df2].fout));
                    msg[c] += att[h][j] * dq(vc[j][c], fv[j]) * filt;
                }
        }
        code_t oc[D], nc[D], f1[2 * D], f2[D];
        linear_f(W, T_Lin[G.o], msg, oc);
        for (int d = 0; d < D; d++) xs[i][d] = xs[i][d] + dq(oc[d], T_Lin[G.o].fout);
        layernorm_f(W, T_Nrm[G.n2], xs[i], nc);
        code_t ni[D];
        recode_vec(nc, D, T_Nrm[G.n2].fout, T_Lin[G.ff0].fin, ni);
        linear(W, T_Lin[G.ff0], ni, f1);
        float g[2 * D];
        for (int d = 0; d < 2 * D; d++) g[d] = gelu(dq(f1[d], T_Lin[G.ff0].fout));
        linear_f(W, T_Lin[G.ff2], g, f2);
        for (int d = 0; d < D; d++) xs[i][d] = (xs[i][d] + dq(f2[d], T_Lin[G.ff2].fout)) * (valid[i] ? 1.0f : 0.0f);
    }
}

// attention pooling over n vectors (float) with mask; returns 1 if any vector is valid
static int attn_pool(const code_t *W, const Pool &P, float x[][D], const unsigned char *mask, int n, float *r) {
#pragma HLS INLINE
    float sc[K];
    int any = 0;
    for (int i = 0; i < n; i++) {
        code_t h1[D], s1[1];
        float t[D];
        linear_f(W, T_Lin[P.s0], x[i], h1);
        for (int d = 0; d < D; d++) t[d] = tanh_via_exp(dq(h1[d], T_Lin[P.s0].fout));
        linear_f(W, T_Lin[P.s2], t, s1);
        sc[i] = dq(s1[0], T_Lin[P.s2].fout);
        any |= mask[i];
    }
    float w[K];
    if (any) {
        for (int i = 0; i < n; i++) w[i] = sc[i];
        softmax_masked(w, mask, n);
    } else {
        for (int i = 0; i < n; i++) w[i] = 0.0f;   // softmax of zeros times an all-zero mask
    }
    float sw = 0.0f;
    for (int i = 0; i < n; i++) sw += w[i];
    if (sw < 1e-9f) sw = 1e-9f;
    for (int i = 0; i < n; i++) w[i] = w[i] / sw;
    for (int d = 0; d < D; d++) {
        float acc = 0.0f;
        for (int i = 0; i < n; i++) acc += w[i] * x[i][d];
        r[d] = acc;
    }
    return any;
}

// window -> embedding h (needs the calibration context)
// one window through the network. ctx_only = 1: only the calibration context of the window (c: mean stage-1 input
// of the valid beats per sensor); ctx_only = 0: the embedding h (uses the calibration context ctx of the reading);
// scored = 1: also the three estimates est (heads and elapsed-time gate; hc, cuff, dt of the reading).
// Every window of every mode goes through this one function, so the network exists once in hardware.
static void process_window(const code_t *W, const float *win, const float ctx[S][RAW], int ctx_only, int scored,
                           const float hc[D], const float cuff[2], float dt, float h[D], float c[S][RAW],
                           float est[6]) {
#pragma HLS INLINE off
    // one shared instance of every compute block and scalar function (smallest-area design rule)
#pragma HLS ALLOCATION function instances=lin_engine limit=1
#pragma HLS ALLOCATION function instances=conv_engine limit=1
#pragma HLS ALLOCATION function instances=ln_engine limit=1
#pragma HLS ALLOCATION function instances=groupnorm1 limit=1
#pragma HLS ALLOCATION function instances=softmax_masked limit=1
#pragma HLS ALLOCATION function instances=f_exp limit=1
#pragma HLS ALLOCATION function instances=f_erf limit=1
#pragma HLS ALLOCATION function instances=f_sin limit=1
#pragma HLS ALLOCATION function instances=f_cos limit=1
#pragma HLS ALLOCATION function instances=f_tanh limit=1
#pragma HLS ALLOCATION function instances=f_log1p limit=1
#pragma HLS ALLOCATION function instances=f_rsqrt limit=1
#pragma HLS ALLOCATION operation instances=fdiv limit=1
    static float xs[N][D], raw[N][RAW];
    unsigned char valid[N];
    float tm[N], gate[N];
    node_features(W, win, xs, raw, valid, tm);
    if (ctx_only) {
        for (int s = 0; s < S; s++) {
            float cnt = 0.0f;
            for (int j = 0; j < RAW; j++) c[s][j] = 0.0f;
            for (int k = 0; k < K; k++) {
                int n = s * K + k;
                float v = valid[n] ? 1.0f : 0.0f;
                for (int j = 0; j < RAW; j++) c[s][j] += raw[n][j] * v;
                cnt += v;
            }
            if (cnt < 1.0f) cnt = 1.0f;
            for (int j = 0; j < RAW; j++) c[s][j] = c[s][j] / cnt;
        }
        return;
    }
    for (int n = 0; n < N; n++) {
        int s = n / K;
        float gin[2 * RAW];
        for (int j = 0; j < RAW; j++) { gin[j] = raw[n][j]; gin[RAW + j] = raw[n][j] - ctx[s][j]; }
        code_t h1[32], la[1];
        float g[32];
        linear_f(W, M_gate_net_0, gin, h1);
        for (int j = 0; j < 32; j++) g[j] = gelu(dq(h1[j], M_gate_net_0.fout));
        linear_f(W, M_gate_net_2, g, la);
        float sg = sigmoidf_(dq(la[0], M_gate_net_2.fout));
        float gt = sg * 1.2f + (-0.1f);
        gt = gt < 0.0f ? 0.0f : (gt > 1.0f ? 1.0f : gt);
        gate[n] = valid[n] ? gt : 0.0f;
    }
    for (int l = 0; l < 3; l++) graph_layer(W, GL[l], xs, gate, valid, tm);
    float R[S + 1][D];
    unsigned char M[S + 1];
    for (int s = 0; s < S; s++) M[s] = (unsigned char)attn_pool(W, POOLS[s], &xs[s * K], &valid[s * K], K, R[s]);
    static float e[K][D];
    unsigned char em[K];
    for (int k = 0; k < K; k++) {
        float in[2 * D + NRBF];
        for (int d = 0; d < D; d++) { in[d] = xs[k][d]; in[D + d] = xs[K + k][d]; }
        rbf32(tm[K + k] - tm[k], in + 2 * D);
        code_t ec[D];
        mlp2(W, M_cross_edge_0, M_cross_edge_2, in, ec);
        for (int d = 0; d < D; d++) e[k][d] = dq(ec[d], M_cross_edge_2.fout);
        em[k] = valid[k] && valid[K + k];
    }
    M[S] = (unsigned char)attn_pool(W, POOLS[S], e, em, K, R[S]);
    float flatR[(S + 1) * D];
    for (int l = 0; l <= S; l++) for (int d = 0; d < D; d++) flatR[l * D + d] = R[l][d];
    code_t lc[S + 1];
    mlp2(W, M_level_gate_0, M_level_gate_2, flatR, lc);
    float w[S + 1];
    int any = M[0] | M[1] | M[2];
    for (int l = 0; l <= S; l++) w[l] = dq(lc[l], M_level_gate_2.fout);
    if (any) softmax_masked(w, M, S + 1);
    else for (int l = 0; l <= S; l++) w[l] = 0.0f;
    for (int d = 0; d < D; d++) {
        float acc = 0.0f;
        for (int l = 0; l <= S; l++) acc += w[l] * R[l][d];
        h[d] = acc;
    }
    if (scored) heads(W, h, hc, cuff, dt, est);
}

void beatgraph(int mode, int n_win, const float *win, const float aux[3], float *out, const code_t *wgt,
               const int *desc) {
#pragma HLS INTERFACE m_axi port=win offset=slave bundle=gmem depth=19584
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem depth=512
#pragma HLS INTERFACE m_axi port=wgt offset=slave bundle=gmem1 depth=289669
#pragma HLS INTERFACE m_axi port=desc offset=slave bundle=gmem1 depth=4096
#pragma HLS INTERFACE s_axilite port=aux
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=n_win
#pragma HLS INTERFACE s_axilite port=return
    // one shared instance of every compute block and scalar function (smallest-area design rule)
#pragma HLS ALLOCATION function instances=lin_engine limit=1
#pragma HLS ALLOCATION function instances=conv_engine limit=1
#pragma HLS ALLOCATION function instances=ln_engine limit=1
#pragma HLS ALLOCATION function instances=groupnorm1 limit=1
#pragma HLS ALLOCATION function instances=softmax_masked limit=1
#pragma HLS ALLOCATION function instances=f_exp limit=1
#pragma HLS ALLOCATION function instances=f_erf limit=1
#pragma HLS ALLOCATION function instances=f_sin limit=1
#pragma HLS ALLOCATION function instances=f_cos limit=1
#pragma HLS ALLOCATION function instances=f_tanh limit=1
#pragma HLS ALLOCATION function instances=f_log1p limit=1
#pragma HLS ALLOCATION function instances=f_rsqrt limit=1
#pragma HLS ALLOCATION operation instances=fdiv limit=1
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
    static float ctx[S][RAW], csum[S][RAW], hc[D], cuff[2];
    static float wbuf[WIN_SZ];
    if (mode == 0) {
        for (int s = 0; s < S; s++) for (int j = 0; j < RAW; j++) csum[s][j] = 0.0f;
        for (int d = 0; d < D; d++) hc[d] = 0.0f;
    }
    // calibration: n_win context passes, then n_win embedding passes; scored window: one embedding pass
    int npass = (mode == 0) ? 2 * n_win : 1;
    for (int it = 0; it < npass; it++) {
        int ctx_pass = (mode == 0) && (it < n_win);
        int w = (mode == 0) ? (ctx_pass ? it : it - n_win) : 0;
        for (int i = 0; i < WIN_SZ; i++) wbuf[i] = win[w * WIN_SZ + i];
        float h[D], c[S][RAW], est[6];
        process_window(W, wbuf, ctx, ctx_pass, mode == 1, hc, cuff, aux[2], h, c, est);
        if (ctx_pass) {
            for (int s = 0; s < S; s++) for (int j = 0; j < RAW; j++) csum[s][j] += c[s][j];
            if (it == n_win - 1)
                for (int s = 0; s < S; s++) for (int j = 0; j < RAW; j++) ctx[s][j] = csum[s][j] / (float)n_win;
        } else if (mode == 0) {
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
