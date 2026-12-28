/* HV_MEMSTAT counts every user load and store once and to the right kind of page, and a page's count ends with its TLBI;
   HV_PHASES finds a CPU running user code there, and knows each function it goes by. */
#include <mach/mach.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "exception.h"
#include "machine.h"
#include "memstat.h"
#include "mmu.h"
#include "phases.h"
#include "sysreg.h"

#define PT 0x80000000ull /* the root's page, then the last levels of the three 32 MB pieces used */
#define RAM 0x90000000ull
#define PAGE 16384ull
#define PROG 0x100000000ull   /* code */
#define SHARED 0x180000000ull /* page 0 global, page 1 one process's */
#define HEAP 0x600000000ull   /* the TLB slot of PROG and SHARED too: they take it from each other all the time */
#define STACK (HEAP + 0x41000000) /* another GB, another slot */
#define VEC 0xf00000000ull
#define NG (1ull << 11)

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static int failures, checks;

static void check(int ok, const char *what) {
    checks++;
    if (!ok) printf("  FAIL %s\n", what), failures++;
}
static void map(uint64_t va, int table, uint32_t page, int writable, uint64_t ng) { /* 36-bit VA: the root indexes 32 MB pieces */
    ((uint64_t *)(void *)pt)[va >> 25] = (PT + (uint64_t)table * PAGE) | 3;
    ((uint64_t *)(void *)(pt + (uint64_t)table * PAGE))[va >> 14 & 0x7ff] = (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | (writable ? 1u : 3u) << 6 | ng | (writable ? 3ull << 53 : 0);
}
static void want(int region, uint64_t loads, uint64_t stores, uint64_t ended, const char *what) {
    uint64_t l, s, e;
    hv_memstat_get(&m, region, &l, &s, &e);
    if (l != loads || s != stores || e != ended) printf("  %s: %llu loads, %llu stores, %llu ended\n", what, (unsigned long long)l, (unsigned long long)s, (unsigned long long)e);
    check(l == loads && s == stores && e == ended, what);
}
static int run_at(uint64_t pc, uint64_t loops) {
    cpu.el = 0, cpu.daif = 0, cpu.spsel = 0, cpu.pc = pc;
    cpu.x[0] = loops, cpu.x[1] = SHARED, cpu.x[2] = SHARED + PAGE, cpu.x[3] = HEAP, cpu.sp = STACK + 512;
    return hv_run(&cpu);
}
static void go(uint64_t loops) { check(run_at(PROG, loops) == HV_EXIT_HALT && cpu.esr_el1 >> 26 == 0x15, "the program ran to its SVC"); }
/* Another thread holding the CPU's stopped most of the time, as thread_get_state does for a moment. */
static volatile int stopping; /* 1: as anything might; 2: saying it is HV_HOT's kicker (hot_held) */
static void *stopper(void *unused) {
    (void)unused;
    while (stopping) {
        thread_act_t th = m.percpu[0].thread;
        if (stopping == 2) __atomic_store_n(&m.percpu[0].hot_held, 1, __ATOMIC_SEQ_CST);
        if (th && thread_suspend(th) == KERN_SUCCESS) usleep(3000), thread_resume(th);
        __atomic_store_n(&m.percpu[0].hot_held, 0, __ATOMIC_SEQ_CST);
        usleep(500);
    }
    return NULL;
}
static void *runner(void *loops) {
    run_at(PROG + 256, *(uint64_t *)loops); /* until it is halted */
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setenv("HV_MEMSTAT", "1", 1), setenv("HV_REGIONS", "64", 1), setenv("HV_SITES", "2", 1), setenv("HV_STACK", "1", 1); /* the last three give way */
    pt = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    memset(pt, 0, 5 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    m.chain = 1;
    static const uint32_t code[] = {
        0xf9400024, /* 0: ldr x4, [x1] */
        0xf9400425, /*    ldr x5, [x1, #8] */
        0xf9400046, /*    ldr x6, [x2] */
        0xf9000064, /*    str x4, [x3] */
        0xf8606867, /*    ldr x7, [x3, x0] */
        0xa9bf17e4, /*    stp x4, x5, [sp, #-16]! */
        0xa8c117e4, /*    ldp x4, x5, [sp], #16 */
        0xf8200069, /*    ldadd x0, x9, [x3] */
        0xd1002000, /*    sub x0, x0, #8 */
        0xb5fffee0, /*    cbnz x0, 0 */
        0xd4000001};
    static const uint32_t longer[] = {0xf9400024 /* ldr x4, [x1] */, 0xf9400065 /* ldr x5, [x3]: in the same TLB slot, so each misses */, 0xd1000400 /* sub x0, x0, #1 */, 0xb5ffffa0 /* cbnz x0, the first */, 0xd4000001};
    memcpy(ram, code, sizeof code), memcpy(ram + 256, longer, sizeof longer);
    map(PROG, 1, 0, 0, NG), map(SHARED, 2, 1, 0, 0), map(SHARED + PAGE, 2, 2, 0, NG), map(HEAP, 3, 3, 1, NG), map(STACK, 4, 4, 1, NG);
    hv_cpu_reset(&cpu, &m);
    cpu.tcr_el1 = 28 | 2ull << 14 | 28ull << 16 | 1ull << 30 | 5ull << 32;
    cpu.mair_el1 = 0xff, cpu.sctlr_el1 = 1 | 1u << 28, cpu.vbar_el1 = VEC, cpu.cpacr_el1 = 3u << 20;
    cpu.ttbr0_el1 = PT | 1ull << 48;
    m.stop_pc = VEC + 0x400;
    check(m.memstat && !m.sites && !m.stack && !m.regions, "on, and what hides accesses off");
    go(800); /* x0 counts down by 8: 100 rounds */
    want(HV_MR_SHARED_RO, 200, 0, 0, "shared, read-only");
    want(HV_MR_SHARED_OWN, 100, 0, 0, "shared, one process's");
    want(HV_MR_HEAP, 100, 200, 0, "heap");
    want(HV_MR_STACK, 100, 99, 0, "stack (the first store, with writeback, missed: the helper did it)");
    cpu.el = 1, cpu.x[0] = 1ull << 48 | HEAP >> 12;
    hv_sysreg_sys(&cpu, 0xd5088320, 0); /* tlbi vae1is, x0 */
    want(HV_MR_HEAP, 100, 200, 1, "heap, its page's TLBI");
    cpu.x[0] = 7ull << 48 | (SHARED + PAGE) >> 12;
    hv_sysreg_sys(&cpu, 0xd5088320, 0);
    want(HV_MR_SHARED_OWN, 100, 0, 0, "another process's TLBI leaves it");
    cpu.x[0] = 7ull << 48 | SHARED >> 12;
    hv_sysreg_sys(&cpu, 0xd5088320, 0);
    want(HV_MR_SHARED_RO, 200, 0, 1, "but not a page all share");
    cpu.x[0] = 1ull << 48;
    hv_sysreg_sys(&cpu, 0xd5088340, 0); /* tlbi aside1is, x0 */
    want(HV_MR_STACK, 100, 99, 1, "stack, a TLBI of its process");
    go(80);
    want(HV_MR_HEAP, 110, 220, 1, "heap, mapped again");
    want(HV_MR_SHARED_RO, 220, 0, 1, "shared, mapped again");
    /* A process switch and back: the kept entries count on, to the same pages. */
    uint64_t was = cpu.ttbr0_el1, other = PT | 2ull << 48;
    cpu.ttbr0_el1 = other, hv_tlb_switch_user(&cpu, was, other), hv_ijc_switch(&cpu);
    cpu.ttbr0_el1 = was, hv_tlb_switch_user(&cpu, other, was), hv_ijc_switch(&cpu);
    go(80);
    want(HV_MR_HEAP, 120, 240, 1, "heap, after a switch");
    /* 360 accesses to the heap, 239 to the stack: in one place each. The other process ran nothing. */
    check(hv_memstat_cover(&m, 0, 1, 0) == 60 && hv_memstat_cover(&m, 0, 2, 0) == 100, "the best one and two pieces of 512 MB");
    check(hv_memstat_cover(&m, 0, 1, 1) == 60 && hv_memstat_cover(&m, 0, 2, 1) == 100 && hv_memstat_cover(&m, 1, 2, 0) == -1, "of 1 GB, and no second process");
    m.stats_interval = 1;
    hv_memstat_report(&m, 1000);
    go(80);
    check(hv_memstat_cover(&m, 0, 1, 0) == 60, "the same over two reports");
    hv_memstat_report(&m, 1000);
    /* Off again: the same program, uncounted. */
    hv_knob[HV_K_MEMSTAT] = 0;
    hv_flush_blocks(&m);
    check(!m.memstat && m.sites && m.stack && m.regions, "off again");
    go(80);
    want(HV_MR_HEAP, 130, 260, 1, "nothing counted when off");
    /* On again with the TLB full: nothing is taken for a page from before. */
    hv_knob[HV_K_MEMSTAT] = 1;
    hv_flush_blocks(&m);
    go(80);
    want(HV_MR_HEAP, 140, 280, 1, "on again");
    want(HV_MR_NONE, 0, 0, 0, "every page is known");
    hv_knob[HV_K_MEMSTAT] = 0;

    /* HV_JIT_CAP lowered (memory pressure A/B): the code cache beyond it is zeroed at the flush, and only then. */
    {
        uint32_t *far = m.jit.base + (12u << 20) / 4, *near = m.jit.base + (6u << 20) / 4, w = 0xd503201f;
        hv_jit_write(&m.jit, far, &w, 4), hv_jit_write(&m.jit, near, &w, 4), hv_jit_finish(&m.jit, far, 1);
        hv_knob[HV_K_JITCAP] = 8; /* MB of 16 */
        hv_flush_blocks(&m);
        check(*far == 0 && *near == w && m.jit_clean == (8u << 20) / 4, "beyond the cap, zeros; below it, untouched");
        go(80);
        hv_jit_write(&m.jit, far, &w, 4), hv_jit_finish(&m.jit, far, 1);
        hv_flush_blocks(&m);
        check(*far == w, "zeroed once, not at every flush");
        hv_knob[HV_K_JITCAP] = 0;
        hv_flush_blocks(&m);
        check(*far == w && m.jit_clean == m.jit.capacity, "the cap raised: nothing zeroed");
        hv_knob[HV_K_JITCAP] = 4;
        hv_flush_blocks(&m);
        check(*far == 0 && *near == 0, "and lowered again: all beyond it");
        hv_knob[HV_K_JITCAP] = 0;
        hv_flush_blocks(&m);
        go(80);
    }

    /* Where the time goes: a program that misses the TLB all the time. */
    check(hv_phases_kind_at((const void *)hv_tlb_refill) != NULL && hv_phases_kind_at((const void *)main) == NULL, "functions are told apart");
    static HvStats last;
    hv_knob[HV_K_REGIONS] = hv_knob[HV_K_SITES] = hv_knob[HV_K_STACK] = 0; /* sites would remember both pages */
    hv_flush_blocks(&m);
    hv_knob[HV_K_PHASES] = 2000;
    uint64_t loops = 4000000000ull;
    pthread_t t;
    pthread_create(&t, NULL, runner, &loops);
    hv_phases_report(&m, &m.stats, &last, 0.3);
    usleep(300000);
    check(hv_phases_samples() > 20, "samples were taken");
    hv_stats_collect(&m);
    hv_phases_report(&m, &m.stats, &last, 0.3);
    double st[HV_PHASES_HOSTS], no_core, foot, dec_ours, dec_all;
    int pressure;
    hv_phases_last_memory(&foot, &dec_ours, &dec_all, &pressure);
    check(foot > 1 && dec_ours >= 0 && dec_all >= 0 && (pressure == 1 || pressure == 2 || pressure == 4), "the host's memory, told");
    hv_phases_last_states(st, &no_core);
    printf("  ready %.1f, held %.1f, suspended %.1f, waiting %.1f, uninterruptibly %.1f %% of a CPU; on no core %.1f%%\n", st[0], st[1], st[2], st[3], st[4], no_core);
    check(st[0] > 50 && st[1] + st[2] < 5 && no_core >= 0 && no_core <= 100, "running, by the host's thread state");
    for (int how = 1; how <= 2; how++) {
        pthread_t s;
        stopping = how;
        pthread_create(&s, NULL, stopper, NULL);
        usleep(300000);
        hv_stats_collect(&m);
        hv_phases_report(&m, &m.stats, &last, 0.3);
        stopping = 0;
        pthread_join(s, NULL);
        hv_phases_last_states(st, &no_core);
        printf("  stopped from outside (%d): ready %.1f, held %.1f, suspended %.1f, waiting %.1f, uninterruptibly %.1f %% of a CPU; on no core %.1f%%\n", how, st[0], st[1], st[2], st[3], st[4], no_core);
        check(st[how == 1 ? 2 : 1] > 40 && st[0] < 50 && st[3] < 10, how == 1 ? "suspended from outside, and seen so" : "held for a look, and seen so");
    }
    hv_knob[HV_K_PHASES] = 0;
    hv_phases_report(&m, &m.stats, &last, 0.3);
    hv_machine_halt(&m, HV_HALT_HOST);
    pthread_join(t, NULL);
    printf("memstat: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
