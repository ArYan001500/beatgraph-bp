// C-simulation test bench shared by the kernels: runs every reading of code/hls/gen/<model>/vec_<k>.bin through
// the kernel (calibration mode, then one call per scored window) and compares with the 16-bit emulation (fix16) and
// the float32 model. Writes a JSON summary to OUT_JSON. Compile with -DKERNEL=<function> -DVEC_DIR="..."
// -DOUT_JSON="..." -DN_VEC=<number of vector files>, after including the model's params.h (W_ROM).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

void KERNEL(int mode, int n_win, const float *win, const float aux[3], float *out, const code_t *wgt,
            const int *desc);

#define D 64

static std::vector<float> read_f(FILE *f, size_t n) {
    std::vector<float> v(n);
    if (fread(v.data(), sizeof(float), n, f) != n) { printf("read error\n"); exit(2); }
    return v;
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);   // progress lines appear in the log at once
    double mx_fix[3] = {0, 0, 0}, mx_fp[3] = {0, 0, 0}, mx_h = 0, mx_hcal = 0;
    int n_scored_all = 0, n_identical = 0, n_nonfinite = 0;
    FILE *js = fopen(OUT_JSON, "w");
    if (!js) { printf("cannot write %s\n", OUT_JSON); return 2; }
    fprintf(js, "{\n \"readings\": [\n");
    KERNEL(2, 0, 0, 0, 0, W_ROM, DESC_INIT);   // load the layer descriptors and the weights
    for (int k = 0; k < N_VEC; k++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/vec_%d.bin", VEC_DIR, k);
        FILE *f = fopen(path, "rb");
        if (!f) { printf("cannot open %s\n", path); return 2; }
        int hdr[3];
        if (fread(hdr, sizeof(int), 3, f) != 3) return 2;
        int nc = hdr[0], ns = hdr[1], wsz = hdr[2], nw = nc + ns;
        std::vector<float> win = read_f(f, (size_t)nw * wsz), cuff = read_f(f, 2), dt = read_f(f, ns);
        std::vector<float> rh = read_f(f, (size_t)nw * D), rcal = read_f(f, ns * 2), rfree = read_f(f, ns * 2),
                           rfused = read_f(f, ns * 2);
        std::vector<float> fh = read_f(f, (size_t)nw * D), fcal = read_f(f, ns * 2), ffree = read_f(f, ns * 2),
                           ffused = read_f(f, ns * 2);
        fclose(f);
        std::vector<float> out((size_t)(nc > 2 ? nc : 2) * D + 6);
        float aux[3] = {cuff[0], cuff[1], 0.0f};
        KERNEL(0, nc, win.data(), aux, out.data(), W_ROM, DESC_INIT);
        double r_hcal = 0;
        for (int i = 0; i < nc * D; i++) r_hcal = fmax(r_hcal, fabs((double)out[i] - rh[i]));
        mx_hcal = fmax(mx_hcal, r_hcal);
        double r_fix[3] = {0, 0, 0}, r_h = 0;
        for (int w = 0; w < ns; w++) {
            aux[2] = dt[w];
            KERNEL(1, 1, win.data() + (size_t)(nc + w) * wsz, aux, out.data(), W_ROM, DESC_INIT);
            for (int d = 0; d < D; d++) r_h = fmax(r_h, fabs((double)out[d] - rh[(nc + w) * D + d]));
            const float *ref[3] = {rcal.data(), rfree.data(), rfused.data()};
            const float *fp[3] = {fcal.data(), ffree.data(), ffused.data()};
            int same = 1;
            for (int e = 0; e < 3; e++)
                for (int o = 0; o < 2; o++) {
                    double v = out[D + 2 * e + o];
                    if (!std::isfinite(v)) n_nonfinite++;
                    double dfx = fabs(v - ref[e][w * 2 + o]), dfp = fabs(v - fp[e][w * 2 + o]);
                    r_fix[e] = fmax(r_fix[e], dfx);
                    mx_fp[e] = fmax(mx_fp[e], dfp);
                    if (e == 2 && (float)v != ref[e][w * 2 + o]) same = 0;
                }
            n_identical += same;
            n_scored_all++;
        }
        for (int e = 0; e < 3; e++) mx_fix[e] = fmax(mx_fix[e], r_fix[e]);
        mx_h = fmax(mx_h, r_h);
        printf("reading %d: n_cal %d n_scored %d | max|diff| vs fix16: cal %.6f free %.6f fused %.6f | h %.3g (cal windows %.3g)\n",
               k, nc, ns, r_fix[0], r_fix[1], r_fix[2], r_h, r_hcal);
        fprintf(js, "  {\"reading\": %d, \"n_cal\": %d, \"n_scored\": %d, \"max_abs_diff_fix16\": {\"cal\": %.9g, \"free\": %.9g, \"fused\": %.9g}, \"max_abs_diff_h\": %.9g, \"max_abs_diff_h_cal_windows\": %.9g}%s\n",
                k, nc, ns, r_fix[0], r_fix[1], r_fix[2], r_h, r_hcal, k + 1 < N_VEC ? "," : "");
    }
    double worst = fmax(mx_fix[0], fmax(mx_fix[1], mx_fix[2]));
    int pass = worst <= 0.02 && n_nonfinite == 0;
    fprintf(js, " ],\n \"max_abs_diff_fix16\": {\"cal\": %.9g, \"free\": %.9g, \"fused\": %.9g},\n", mx_fix[0], mx_fix[1], mx_fix[2]);
    fprintf(js, " \"max_abs_diff_float32\": {\"cal\": %.9g, \"free\": %.9g, \"fused\": %.9g},\n", mx_fp[0], mx_fp[1], mx_fp[2]);
    fprintf(js, " \"max_abs_diff_h\": %.9g, \"max_abs_diff_h_cal_windows\": %.9g,\n", mx_h, mx_hcal);
    fprintf(js, " \"scored_windows\": %d, \"fused_identical_windows\": %d, \"non_finite_outputs\": %d,\n",
            n_scored_all, n_identical, n_nonfinite);
    fprintf(js, " \"threshold_mmHg\": 0.02, \"primary_check_passed\": %s\n}\n", pass ? "true" : "false");
    fclose(js);
    printf("SUMMARY max|diff| vs fix16: cal %.6f free %.6f fused %.6f | vs float32 fused %.6f | identical %d/%d | %s\n",
           mx_fix[0], mx_fix[1], mx_fix[2], mx_fp[2], n_identical, n_scored_all, pass ? "PASS" : "FAIL");
    return 0;
}
