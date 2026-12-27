// A page another CPU is writing to becomes code: no write may be missed, however long the writer's thread is off its core
// between checking the page and writing (it is suspended at random moments here). One CPU numbers a function in the page
// (its MOVZ), over and over, and publishes each number after IC IVAU; another keeps calling the function, which must never
// return an older number than the last one published before the call.
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define RW 0x40000000ull /* user VA of RAM: page 0 the writer, 1 the caller, 2 the shared words, 3 the function */
#define PAGES 4

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram;
static _Atomic int stop;
static _Atomic uint64_t suspended;

static void *run_cpu(void *c) {
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL cpu %u: run returned %d at %llx, esr %llx far %llx\n", ((HvCpu *)c)->index, r, (unsigned long long)((HvCpu *)c)->pc, (unsigned long long)((HvCpu *)c)->esr_el1, (unsigned long long)((HvCpu *)c)->far_el1), exit(1);
    return NULL;
}

static void *suspender(void *thread) { /* as a loaded host does: off for longer than any time-out one might wait */
    mach_port_t t = pthread_mach_thread_np(*(pthread_t *)thread);
    uint32_t r = 1;
    while (!atomic_load(&stop)) {
        r = r * 1664525u + 1013904223u;
        for (volatile uint32_t k = r >> 18 & 8191; k; k--) {}
        if (thread_suspend(t) != KERN_SUCCESS) break;
        thread_act_t self = mach_thread_self();
        mach_port_deallocate(mach_task_self(), self);
        uint64_t t0 = mach_absolute_time();
        while (mach_absolute_time() - t0 < 24 * (30 + (r >> 25))) {} /* 30 to 157 us */
        thread_resume(t);
        atomic_fetch_add(&suspended, 1);
    }
    return NULL;
}

static uint32_t emit_writer(uint32_t *c, int stores, uint32_t base) {
    uint32_t n = 0, loop;
    /* x0 function page, x1 shared words, w2 the number (12 bits of it in the MOVZ), w4 "movz w0, #0" */
    loop = n;
    c[n++] = 0x11000442;                    /* add w2, w2, #1 */
    c[n++] = 0x12003c43;                    /* and w3, w2, #0xffff */
    c[n++] = 0x2a031483;                    /* orr w3, w4, w3, lsl #5 */
    for (int i = 0; i < stores; i++) c[n++] = 0xb9000000u | (uint32_t)(64 + i) << 10 | base << 5 | 3; /* str w3, [x0 or sp, #...]: more of the same run */
    c[n++] = 0xb9000003 | base << 5;        /* str w3, [x0 or sp]: the function's MOVZ, last of the run */
    c[n++] = 0xd50b7520;                    /* ic ivau, x0 */
    c[n++] = 0xd5033b9f;                    /* dsb ish */
    c[n++] = 0x889ffc22;                    /* stlr w2, [x1] */
    for (int i = 0; i < 2; i++) c[n++] = 0xd503201f;
    c[n] = 0x14000000u | ((loop - n) & 0x3ffffff), n++;
    return n;
}

static uint32_t emit_caller(uint32_t *c) {
    uint32_t n = 0;
    c[n++] = 0x88dffc35;                    /* ldar w21, [x1] */
    c[n++] = 0xd5033fdf;                    /* isb */
    c[n++] = 0xd63f0260;                    /* blr x19 */
    c[n++] = 0x4b150000;                    /* sub w0, w0, w21 */
    c[n++] = 0x13003c00;                    /* sxth w0, w0: numbers wrap at 16 bits */
    c[n++] = 0xf9400836;                    /* ldr x22, [x1, #16] */
    c[n++] = 0x910006d6;                    /* add x22, x22, #1 */
    c[n++] = 0xf9000836;                    /* str x22, [x1, #16]: calls */
    c[n] = 0x36f80000u | ((0u - n) & 0x3fff) << 5, n++; /* tbz w0, #31, the start */
    c[n++] = 0x88dffc36;                    /* ldar w22, [x1]: published by now */
    c[n++] = 0xb9002836;                    /* str w22, [x1, #40] */
    c[n++] = 0x4b1502d7;                    /* sub w23, w22, w21 */
    c[n++] = 0x530f7ef7;                    /* lsr w23, w23, #15 */
    c[n] = 0x35000017u | ((0u - n) & 0x7ffff) << 5, n++; /* cbnz w23, the start: off its core so long that they wrapped */
    c[n++] = 0xf9400c36;                    /* ldr x22, [x1, #24] */
    c[n++] = 0x910006d6;                    /* add x22, x22, #1 */
    c[n++] = 0xf9000c36;                    /* str x22, [x1, #24]: stale ones */
    c[n++] = 0xb9002035;                    /* str w21, [x1, #32]: published before the call */
    c[n++] = 0xb9002420;                    /* str w0, [x1, #36]: how far behind the answer was */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    return n;
}

static int round_of(const char *name, int regions, int stack, int stores, double secs) {
    memset(pt, 0, 4 * PAGE), memset(ram, 0, PAGES * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_knob[HV_K_REGIONS] = regions, hv_knob[HV_K_STACK] = stack;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)pt;
    t[RW >> 47] = (PT + PAGE) | 3;
    t[2048 + (RW >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (RW >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    for (uint32_t p = 0; p < PAGES; p++) t[6144 + (RW >> 14 & 0x7ff) + p] = (RAM + p * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 6;
    emit_writer((uint32_t *)ram, stores, stack ? 31 : 0);
    emit_caller((uint32_t *)(ram + PAGE));
    uint32_t *f = (uint32_t *)(ram + 3 * PAGE);
    f[0] = 0x52800000, f[1] = 0xd65f03c0; /* movz w0, #0; ret */
    for (int i = 0; i < 2; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32;
        c->ttbr0_el1 = PT;
        c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12 | 1u << 26;
        c->el = 0, c->daif = 0;
        hv_tlb_flush(c);
        c->pc = RW + (uint64_t)i * PAGE;
        c->x[0] = RW + 3 * PAGE, c->x[1] = RW + 2 * PAGE, c->x[4] = 0x52800000, c->x[19] = RW + 3 * PAGE, c->sp = RW + 3 * PAGE;
    }
    m.stop_pc = ~0ull;
    atomic_store(&stop, 0), atomic_store(&suspended, 0);
    pthread_t th[2], sus;
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    pthread_create(&sus, NULL, suspender, &th[0]);
    _Atomic uint64_t *shared = (_Atomic uint64_t *)(void *)(ram + 2 * PAGE);
    uint64_t t0 = mach_absolute_time(), last = 0;
    int still = 0;
    while (mach_absolute_time() - t0 < (uint64_t)(secs * 24e6) && still < 150) {
        usleep(20000);
        uint64_t now = atomic_load(&shared[2]);
        still = now == last ? still + 1 : 0, last = now;
    }
    atomic_store(&stop, 1);
    pthread_join(sus, NULL);
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    uint64_t numbers = (uint32_t)atomic_load(&shared[0]), calls = atomic_load(&shared[2]), stale = atomic_load(&shared[3]);
    int bad = stale || still >= 150 || numbers < 100 || calls < 100;
    printf("  %-34s %llu numbers, %llu calls, page made code %llu times, writer suspended %llu times, %llu stale%s\n", name, (unsigned long long)numbers,
           (unsigned long long)calls, (unsigned long long)m.stats.code_protects, (unsigned long long)atomic_load(&suspended), (unsigned long long)stale, bad ? "  FAIL" : "");
    if (stale) printf("    the last: %d from %u, %u published after\n", (int)((uint32_t *)(void *)shared)[9], ((uint32_t *)(void *)shared)[8], ((uint32_t *)(void *)shared)[10]);
    hv_machine_free(&m);
    return bad;
}

int main(void) {
    int failures = 0;
    double secs = getenv("SECS") ? atof(getenv("SECS")) : 2;
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    failures += round_of("plain accesses", 0, 0, 0, secs);
    failures += round_of("HV_REGIONS, a run of 2", 64, 0, 1, secs);
    failures += round_of("HV_REGIONS, a run of 40", 64, 0, 39, secs);
    failures += round_of("HV_STACK, a run of 2 off SP", 64, 1, 1, secs);
    printf("code writes: %d failures\n", failures);
    return failures != 0;
}
