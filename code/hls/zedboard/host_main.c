/* Bare-metal host program for the ZedBoard run of the HLS kernel (weights in DDR).
 *
 * It repeats the call sequence of the C-simulation test bench (code/hls/common/tb_reading.cpp): one load call
 * (mode 2), then for every reading one calibration call (mode 0) over all calibration windows and one call per
 * scored window (mode 1). Every output word is printed on the UART as its 32-bit pattern, so the comparison with
 * the C simulation is exact. The kernel latency of every call is measured with the global timer of the processor
 * system (from the write of ap_start to the read of ap_done). The whole sequence is run N_PASS times.
 *
 * Everything printed is also stored in res_buf in DDR as records (type, pass, reading, index, n, n payload
 * words; type 1/2/3 = latency of the load/calibration/scored call with payload {ticks low, ticks high}, type 4 =
 * output words). res_done is set to RES_MAGIC at the end, so the results can be read back over JTAG without a
 * serial terminal.
 *
 * The data cache is disabled, so the kernel (on the non-coherent S_AXI_HP0/HP2 ports) and the processor see the
 * same DDR contents without explicit cache maintenance.
 */
#include <stdint.h>
#include <stdio.h>
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xiltimer.h"   /* XTime_GetTime: global timer, COUNTS_PER_SECOND ticks per second */
#include "board_data.h"

#define KERNEL_BASE 0x40000000u   /* s_axi_control, from the address assignment of the block design */
#define R_CTRL   0x00
#define R_MODE   0x10
#define R_NWIN   0x18
#define R_WIN    0x20
#define R_AUX    0x30
#define R_OUT    0x40
#define R_WGT    0x4c
#define R_DESC   0x58
#define D        64
#define OUT_WORDS 512             /* m_axi depth of the out port */
#ifndef N_PASS
#define N_PASS   2
#endif

#define RES_WORDS 32768
#define RES_MAGIC 0x600dd00eu

static uint32_t out_buf[OUT_WORDS] __attribute__((aligned(64)));
volatile uint32_t res_buf[RES_WORDS] __attribute__((aligned(64)));
volatile uint32_t res_len = 0;
volatile uint32_t res_done = 0;
volatile uint32_t res_overflow = 0;

static void rec(int type, int pass, int reading, int idx, int n, const uint32_t *payload) {
    if (res_len + 5 + (uint32_t)n > RES_WORDS) { res_overflow = 1; return; }
    res_buf[res_len++] = (uint32_t)type;
    res_buf[res_len++] = (uint32_t)pass;
    res_buf[res_len++] = (uint32_t)reading;
    res_buf[res_len++] = (uint32_t)idx;
    res_buf[res_len++] = (uint32_t)n;
    for (int i = 0; i < n; i++) res_buf[res_len++] = payload[i];
}
static int32_t desc_buf[BD_DESC_DEPTH] __attribute__((aligned(64)));

static void wr(uint32_t off, uint32_t v) { Xil_Out32(KERNEL_BASE + off, v); }

static void wr_addr(uint32_t off, const void *p) {
    wr(off, (uint32_t)(uintptr_t)p);
    wr(off + 4, 0);
}

/* Starts one kernel call and returns its latency in global-timer ticks. */
static uint64_t call(int mode, int n_win, const void *win, const uint32_t aux[3]) {
    XTime t0, t1;
    wr(R_MODE, (uint32_t)mode);
    wr(R_NWIN, (uint32_t)n_win);
    wr_addr(R_WIN, win);
    for (int i = 0; i < 3; i++) wr(R_AUX + 4 * i, aux[i]);
    wr_addr(R_OUT, out_buf);
    wr_addr(R_WGT, BD_W);
    wr_addr(R_DESC, desc_buf);
    while (!(Xil_In32(KERNEL_BASE + R_CTRL) & 0x4)) { }   /* wait for ap_idle */
    XTime_GetTime(&t0);
    wr(R_CTRL, 0x1);                                         /* ap_start */
    while (!(Xil_In32(KERNEL_BASE + R_CTRL) & 0x2)) { }   /* ap_done */
    XTime_GetTime(&t1);
    return (uint64_t)(t1 - t0);
}

static void print_words(int pass, int reading, int idx, int n) {
    xil_printf("OUT %d %d %d %d", pass, reading, idx, n);
    for (int i = 0; i < n; i++) xil_printf(" %08x", (unsigned)out_buf[i]);
    xil_printf("\r\n");
    rec(4, pass, reading, idx, n, out_buf);
}

static void print_ticks(const char *tag, int pass, int reading, int idx, uint64_t t) {
    uint32_t p[2] = {(uint32_t)(t & 0xffffffffu), (uint32_t)(t >> 32)};
    rec(tag[0] == 'l' ? 1 : tag[0] == 'c' ? 2 : 3, pass, reading, idx, 2, p);
    xil_printf("LAT %s %d %d %d %08x%08x\r\n", tag, pass, reading, idx, (unsigned)(t >> 32), (unsigned)(t & 0xffffffffu));
}

int main(void) {
    Xil_DCacheDisable();
    for (int i = 0; i < BD_DESC_DEPTH; i++) desc_buf[i] = BD_DESC[i];
    xil_printf("\r\nBEGIN timer_hz %d n_pass %d n_read %d\r\n", (int)COUNTS_PER_SECOND, N_PASS, BD_N_READ);
    for (int pass = 0; pass < N_PASS; pass++) {
        uint32_t aux0[3] = {0, 0, 0};
        print_ticks("load", pass, -1, -1, call(2, 0, 0, aux0));
        for (int k = 0; k < BD_N_READ; k++) {
            int nc = BD_NC[k], ns = BD_NS[k];
            uint32_t aux[3] = {BD_CUFF[k][0], BD_CUFF[k][1], 0};
            for (int i = 0; i < OUT_WORDS; i++) out_buf[i] = 0xffffffffu;
            print_ticks("cal", pass, k, nc, call(0, nc, BD_WIN[k], aux));
            print_words(pass, k, -1, nc * D);
            for (int w = 0; w < ns; w++) {
                aux[2] = BD_DT[k][w];
                for (int i = 0; i < OUT_WORDS; i++) out_buf[i] = 0xffffffffu;
                print_ticks("scored", pass, k, w, call(1, 1, BD_WIN[k] + (size_t)(nc + w) * BD_WIN_SZ, aux));
                print_words(pass, k, w, D + 6);
            }
        }
    }
    res_done = RES_MAGIC;
    xil_printf("END words %d overflow %d\r\n", (int)res_len, (int)res_overflow);
    return 0;
}
