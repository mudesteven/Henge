// HV_IJC_WAY1: the indirect-branch cache's second way in the hot part. Three BLRs a pass, to targets in one set of the cache
// (so one of them is always in way 1, or, three for two ways, missing), must add up as they do with the way out of line; a pass
// with two targets in the set must not go to the dispatcher; and the code must be where the knob says. Pages of targets are
// mapped elsewhere and written meanwhile, so that what the ways hold goes out of date.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull
#define VEC 0x600000000ull
#define PAGES 8u /* 0 the loop; 1, 2 targets; 3, 4 the same with other numbers; 5 a page of targets in no set of theirs */
/* Targets: A in page 0's VA, B and C 512 KB and 1 MB on, D beside A. A ^ B = 0x80008 and A ^ C = 0x100010 vanish from the index
   (hv_ijc_index: bits 2-18 of t ^ t >> 16 ^ t >> 46), whatever the salt, which goes into every tag alike. */
#define A (hi | (VA + 0x2000))
#define B (A ^ 0x80008)
#define C (A ^ 0x100010)
#define D (hi | (VA + 0x2400))
#define HI 0xffff000000000000ull /* kernel code is at the top: the same tables through TTBR1 */

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static int failures, checks, at_el1;
static uint64_t hi;

static const char *now = "";
static void check(int ok, const char *what, long long n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL %s: %s (%lld)\n", now, what, n);
}
static void hung(int s) {
    (void)s;
    static const char msg[] = "  FAIL a run never ends\n";
    write(1, msg, sizeof msg - 1);
    _exit(1);
}
static uint64_t *leaf(uint64_t va) { return (uint64_t *)(void *)pt + 6144 + (va >> 14 & 0x7ff); }
static uint64_t desc(uint32_t page, uint32_t ap) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | ap << 6; }
static uint32_t *at(uint32_t page, uint64_t va) { return (uint32_t *)(void *)(ram + page * PAGE + (va & (PAGE - 1))); }

/* x0 += k (below 4096); ret */
static void target(uint32_t page, uint64_t va, uint32_t k) {
    uint32_t *c = at(page, va);
    c[0] = 0x91000000u | k << 10, c[1] = 0xd65f03c0;
}

static void fresh(int way1, int anyva, int el1) {
    hv_knob[HV_K_IJCWAY1] = way1, hv_knob[HV_K_ANYVA] = anyva;
    at_el1 = el1, hi = el1 ? HI : 0;
    memset(pt, 0, 4 * PAGE), memset(ram, 0, PAGES * PAGE);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[VA >> 47] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    uint32_t ap = el1 ? 0 : 1;
    *leaf(VA) = desc(0, ap), *leaf(B) = desc(1, ap), *leaf(C) = desc(2, ap);
    /* The loop: blr x9; blr x11; blr x12; adr x30, 1f; ret (no call made it: a lookup in the cold part); 1: sub x20, x20, #1;
       cbnz x20, the loop; svc #0 */
    uint32_t *c = at(0, VA);
    c[0] = 0xd63f0120, c[1] = 0xd63f0160, c[2] = 0xd63f0180, c[3] = 0x1000005e, c[4] = 0xd65f03c0, c[5] = 0xd1000694, c[6] = 0xb5ffff54, c[7] = 0xd4000001;
    target(0, A, 1), target(1, B, 20), target(2, C, 300), target(0, D, 4000);
    target(3, B, 2000), target(4, C, 3000); /* the other copies of B's and C's pages */
    m.stop_pc = VEC + (el1 ? 0x200 : 0x400);
    hv_flush_blocks(&m);
    hv_cpu_reset_index(&cpu, &m, 0);
    cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32, cpu.vbar_el1 = VEC, cpu.ttbr0_el1 = PT, cpu.ttbr1_el1 = PT;
    cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    hv_tlb_flush(&cpu);
}

static uint64_t go(uint64_t third, uint64_t times) { /* what one pass added, or 0 */
    cpu.el = (uint32_t)at_el1, cpu.spsel = (uint32_t)at_el1, cpu.daif = 0xf << 6, cpu.pc = hi | VA, cpu.x[0] = 0, cpu.x[9] = A, cpu.x[11] = B, cpu.x[12] = third, cpu.x[20] = times;
    int r = hv_run(&cpu);
    int ok = r == HV_EXIT_HALT && cpu.esr_el1 >> 26 == 0x15 && !cpu.x[20] && cpu.x[0] % times == 0;
    if (!ok && failures < 40) printf("  run %d, pc %llx, esr %llx, x20 %llu, x0 %llu\n", r, (unsigned long long)cpu.pc, (unsigned long long)cpu.esr_el1, (unsigned long long)cpu.x[20], (unsigned long long)cpu.x[0]);
    return ok ? cpu.x[0] / times : 0;
}

/* The words after way 0's BR in the first BLR's block: way 1's load, when the knob is on. */
static int way1_follows(void) {
    uint32_t sets = 0, inline1 = 0;
    for (uint64_t i = 0; i < m.max_blocks; i++) {
        HvBlock *b = &m.blocks[i];
        if (!b->code || b->jit_gen != m.jit_gen || (b->va & HV_PAGE_OFF) != (VA & HV_PAGE_OFF)) continue;
        for (uint32_t k = 0; k < 200; k++)
            if (b->code[k] == 0xf94004c6 && b->code[k + 1] == 0xd61f00c0) { /* ldr x6, [x6, #8]; br x6 */
                sets++, inline1 += b->code[k + 2] == 0xf94008c7; /* ldr x7, [x6, #16] */
                break;
            }
    }
    return !sets ? -1 : inline1 == sets ? 1 : inline1 ? 2 : 0;
}

static void one(int way1, int anyva, int el1) {
    char name[80];
    snprintf(name, sizeof name, "way 1 %s, HV_ANYVA %d, EL%d", way1 ? "inline" : "out of line", anyva, el1);
    now = name;
    alarm(30);
    fresh(way1, anyva, el1);
    check(hv_ijc_index(A) == hv_ijc_index(B) && hv_ijc_index(A) == hv_ijc_index(C) && hv_ijc_index(A) != hv_ijc_index(D), "A, B and C in one set, D in another", 0);
    const uint64_t ab = 1 + 20, two = ab + 4000, three = ab + 300;
    for (int i = 0; i < 3; i++) check(go(D, 2) == two, name, i);
    check(way1_follows() == way1, "way 1 after way 0's BR in the hot part, or not", way1_follows());
    /* Two in the set: one of them hits in way 1 every pass; nothing goes to the dispatcher, nor looks the target up in C. */
    uint64_t v = cpu.icount, light = cpu.pc_state->hot.ijc_light;
    check(go(D, 1000) == two, name, 1000);
    check(cpu.icount - v < 20, "visits to the dispatcher with two targets in a set", (long long)(cpu.icount - v));
    check(cpu.pc_state->hot.ijc_light - light < 20, "lookups in C with two targets in a set", (long long)(cpu.pc_state->hot.ijc_light - light));
    /* Three: they miss, and are filled again. */
    for (int i = 0; i < 3; i++) check(go(C, 50) == three, name, 50 + i);
    check(go(D, 200) == two && go(C, 7) == three && go(D, 3) == two, "two, three, two", 0);
    /* B and C mapped elsewhere and back, with their old ways still in the cache. */
    for (int i = 0; i < 6; i++) {
        int other = i % 2 == 0;
        *leaf(B) = desc(other ? 3 : 1, el1 ? 0 : 1), *leaf(C) = desc(other ? 4 : 2, el1 ? 0 : 1);
        hv_tlb_flush_va(&cpu, B), hv_tlb_flush_va(&cpu, C);
        uint64_t b = other ? 2000 : 20, c = other ? 3000 : 300;
        check(go(D, 20) == 1 + b + 4000, "B mapped elsewhere", i);
        check(go(C, 20) == 1 + b + c, "B and C mapped elsewhere", i);
        check(go(D, 20) == 1 + b + 4000, "and D again", i);
    }
    /* A target written: its block goes, and its way with it. */
    *leaf(B) = desc(1, el1 ? 0 : 1), *leaf(C) = desc(2, el1 ? 0 : 1);
    hv_tlb_flush_va(&cpu, B), hv_tlb_flush_va(&cpu, C);
    check(go(D, 10) == two, "back", 0);
    target(0, A, 7);
    hv_invalidate_code(&m, RAM);
    check(go(D, 10) == two + 6, "A written", 0);
    target(1, B, 21);
    hv_invalidate_code(&m, RAM + PAGE);
    check(go(D, 10) == two + 7, "B written", 0);
    /* And after an eviction of everything and a flush. */
    for (uint32_t i = 0; i < m.jit.nseg + 1; i++) hv_evict_blocks(&m);
    check(go(D, 10) == two + 7 && go(C, 10) == ab + 7 + 300, "after evictions", 0);
    hv_flush_blocks(&m);
    check(go(D, 10) == two + 7, "after a flush", 0);
    alarm(0);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    signal(SIGALRM, hung);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    if (hv_machine_init(&m, 64ull << 20)) return 1;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);
    m.stats_interval = 3600; /* counts misses resolved in C (no line is due in a run this short) */
    for (int way1 = 0; way1 < 2; way1++)
        for (int anyva = 0; anyva < 3; anyva += 2)
            for (int el1 = 0; el1 < 2; el1++) one(way1, anyva, el1);
    printf("ijc: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
