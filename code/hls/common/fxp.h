// Shared definitions for the 16-bit fixed-point HLS kernels.
//
// Quantization follows code/arch/fpga_fixedpoint_eval.py: a value v is stored as a signed 16-bit code c with a
// per-tensor number of fractional bits f, v = c * 2^-f, rounding half to even, saturating at [-32768, 32767].
// Linear and convolution layers multiply int16 codes and accumulate exactly in 64-bit integers; their outputs are
// rounded back to 16 bits. Normalization and non-linear functions use single-precision floating point.
#ifndef FXP_H
#define FXP_H

#include <stdint.h>
#include <hls_math.h>

typedef int16_t code_t;
typedef int64_t acc_t;

// ---------------------------------------------------------------------------------------------- layer descriptors
// offsets index the flat int16 weight array; b = -1 when there is no bias; f* are fractional bits
struct Lin { int w, fw, b, fb, fin, fout, nin, nout; };
struct Cnv { int w, fw, b, fb, fin, fout, cin, cout, k, stride, pad, groups; };
// LayerNorm / GroupNorm (bn = 0) or BatchNorm in evaluation mode (bn = 1, running statistics at mean/var in BN_F);
// every normalization of both models uses eps = 1e-5 (checked by the generator)
struct Nrm { int g, fg, b, fb, fout, n, bn, mean, var; };
#define NORM_EPS 1e-5f
struct Emb { int w, fw, fout, rows, dim; };
struct Par { int off, f, n; };

// ---------------------------------------------------------------------------------------------- scalar helpers
// 2^e as a float, built from its exponent bits (exact for -126 <= e <= 127)
static inline float pow2f(int e) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)(e + 127) << 23;
    return v.f;
}

static inline float dq(code_t c, int f) { return (float)c * pow2f(-f); }

static inline code_t sat16(acc_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (code_t)v;
}

// float -> code, rounding half to even (x * 2^f is exact for a power of two)
static inline code_t qf(float x, int f) {
    float z = hls::nearbyintf(x * pow2f(f));
    if (z > 32767.0f) return 32767;
    if (z < -32768.0f) return -32768;
    return (code_t)z;
}

// v * 2^-sh rounded half to even (sh > 0), or v * 2^-sh exactly (sh <= 0)
static inline acc_t shift_rne(acc_t v, int sh) {
    if (sh <= 0) return v * ((acc_t)1 << (-sh));   // exact left shift (no shift of negative values)
    acc_t q = v >> sh;                       // floor (arithmetic shift)
    acc_t r = v - q * ((acc_t)1 << sh);      // remainder in [0, 2^sh)
    acc_t half = (acc_t)1 << (sh - 1);
    if (r > half || (r == half && (q & 1))) q += 1;
    return q;
}

// code with f_from fractional bits -> code with f_to fractional bits
static inline code_t recode(code_t c, int f_from, int f_to) { return sat16(shift_rne((acc_t)c, f_from - f_to)); }

// accumulator with `scale` fractional bits -> code with f_out fractional bits
static inline code_t requant(acc_t acc, int scale, int f_out) { return sat16(shift_rne(acc, scale - f_out)); }

// add a bias code (fb fractional bits) to an accumulator with `scale` fractional bits; returns the new scale
static inline acc_t add_bias(acc_t acc, int &scale, code_t b, int fb) {
    if (fb <= scale) return acc + (acc_t)b * ((acc_t)1 << (scale - fb));
    acc_t a = acc * ((acc_t)1 << (fb - scale));
    scale = fb;
    return a + (acc_t)b;
}

// Scalar functions, each kept as one shared hardware instance (see the ALLOCATION pragmas in the kernels).
static float f_exp(float x) {
#pragma HLS INLINE off
    return hls::expf(x);
}
static float f_erf(float x) {
#pragma HLS INLINE off
    return hls::erff(x);
}
static float f_sin(float x) {
#pragma HLS INLINE off
    return hls::sinf(x);
}
static float f_cos(float x) {
#pragma HLS INLINE off
    return hls::cosf(x);
}
static float f_tanh(float x) {
#pragma HLS INLINE off
    return hls::tanhf(x);
}
static float f_log1p(float x) {
#pragma HLS INLINE off
    return hls::log1pf(x);
}
static float f_rsqrt(float x) {             // 1 / sqrt(x), computed as a division (same values as before)
#pragma HLS INLINE off
    return 1.0f / hls::sqrtf(x);
}

static inline float gelu(float x) { return 0.5f * x * (1.0f + f_erf(x * 0.70710678118654752f)); }
static inline float sigmoidf_(float x) { return 1.0f / (1.0f + f_exp(-x)); }
// tanh(x) = 1 - 2 / (exp(2x) + 1), on the shared exponential unit (saturates correctly for large |x|)
static inline float tanh_via_exp(float x) { return 1.0f - 2.0f / (f_exp(2.0f * x) + 1.0f); }

#endif
