// C-simulation test bench that records the raw kernel outputs for the hardware check
// (reports/fpga/ANALYSIS_PLAN_csim_amendment1.md). It makes exactly the calls of the ZedBoard host program
// (code/hls/zedboard/host_main.c), in the same order and with the same buffer contents: one load call, then for
// every reading one calibration call and one call per scored window; before each call the 512-word output buffer is
// filled with 0xffffffff. Every call's output words are written to OUT_TXT in the host program's format
// "OUT <pass> <reading> <index> <n> <hex words>". Compile with -DKERNEL=<function> -DVEC_DIR="..." -DOUT_TXT="..."
// -DN_VEC=<number of vector files>, after including the model's params.h (W_ROM, DESC_INIT, NDESC).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void KERNEL(int mode, int n_win, const float *win, const float aux[3], float *out, const code_t *wgt,
            const int *desc);

#define D 64
#define OUT_WORDS 512
#define DESC_DEPTH 4096

static void dump(FILE *f, int reading, int idx, const float *out, int n) {
    fprintf(f, "OUT 0 %d %d %d", reading, idx, n);
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &out[i], 4);
        fprintf(f, " %08x", (unsigned)u);
    }
    fprintf(f, "\n");
}

static void fill(float *out) {
    uint32_t u = 0xffffffffu;
    for (int i = 0; i < OUT_WORDS; i++) memcpy(&out[i], &u, 4);
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    FILE *txt = fopen(OUT_TXT, "w");
    if (!txt) { printf("cannot write %s\n", OUT_TXT); return 2; }
    std::vector<int> desc(DESC_DEPTH, 0);
    for (int i = 0; i < NDESC; i++) desc[i] = DESC_INIT[i];
    std::vector<float> out(OUT_WORDS);
    float aux0[3] = {0, 0, 0};
    KERNEL(2, 0, 0, aux0, out.data(), W_ROM, desc.data());
    int calls = 1;
    for (int k = 0; k < N_VEC; k++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/vec_%d.bin", VEC_DIR, k);
        FILE *f = fopen(path, "rb");
        if (!f) { printf("cannot open %s\n", path); return 2; }
        int hdr[3];
        if (fread(hdr, sizeof(int), 3, f) != 3) return 2;
        int nc = hdr[0], ns = hdr[1], wsz = hdr[2], nw = nc + ns;
        std::vector<float> win((size_t)nw * wsz), cuff(2), dt(ns);
        if (fread(win.data(), 4, win.size(), f) != win.size() || fread(cuff.data(), 4, 2, f) != 2 ||
            fread(dt.data(), 4, ns, f) != (size_t)ns) { printf("read error\n"); return 2; }
        fclose(f);
        float aux[3] = {cuff[0], cuff[1], 0.0f};
        fill(out.data());
        KERNEL(0, nc, win.data(), aux, out.data(), W_ROM, desc.data());
        dump(txt, k, -1, out.data(), nc * D);
        calls++;
        for (int w = 0; w < ns; w++) {
            aux[2] = dt[w];
            fill(out.data());
            KERNEL(1, 1, win.data() + (size_t)(nc + w) * wsz, aux, out.data(), W_ROM, desc.data());
            dump(txt, k, w, out.data(), D + 6);
            calls++;
        }
        printf("reading %d dumped (%d calibration, %d scored windows)\n", k, nc, ns);
    }
    fclose(txt);
    printf("DUMP_DONE calls %d\n", calls);
    return 0;
}
