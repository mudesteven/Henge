// HV_REGIONS: random programs of loads, stores and conditional branches off a few bases give the same registers, memory
// and faults (ELR, ESR, FAR) with one check for many accesses (and the stack's page kept: HV_STACK) as with a check for each. The bases lie near the ends of
// pages that are writable, read-only and unmapped, and at odd addresses; the programs also patch their own code.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 20)
#define CODE_PA 0x90000000ull
#define DATA_PA 0xa0000000ull
#define CODE_VA 0x100000000ull
#define CODE_RW_VA 0x200000000ull /* the code again, writable */
#define DATA_VA 0x500000000ull
#define VEC_VA 0x600000000ull     /* never mapped: runs stop there */
#define PAGE 16384u
#define DATA_PAGES 8
#define DATA_SIZE (DATA_PAGES * PAGE)
#define LOOPS 3

static HvMachine m;
static uint8_t *pt, *data, *code;
static uint64_t pt_next, rnd_state = 1;

static uint32_t rnd(uint32_t n) {
    rnd_state ^= rnd_state << 13, rnd_state ^= rnd_state >> 7, rnd_state ^= rnd_state << 17;
    return (uint32_t)(rnd_state >> 20) % n;
}

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += PAGE;
    return pa;
}

static void map(uint64_t root, uint64_t va, uint64_t pa, uint64_t ap) {
    uint64_t table = root;
    for (int level = 0; level < 3; level++) {
        uint64_t *e = (uint64_t *)(pt + (table - PT_PA)) + ((va >> (14 + 11 * (3 - level))) & 0x7ff);
        if (!(*e & 1)) *e = alloc_table() | 3;
        table = *e & 0x0000ffffffffc000ull;
    }
    ((uint64_t *)(pt + (table - PT_PA)))[(va >> 14) & 0x7ff] = pa | 3 | 3u << 8 | 1u << 10 | ap << 6;
}

/* Page 0-2 writable, 3 read-only, 4 writable, 5 unmapped, 6 and 7 writable (7 the same memory as 0). */
static uint64_t make_tables(int el) {
    memset(pt, 0, PT_SIZE);
    pt_next = 0;
    uint64_t root = alloc_table();
    map(root, CODE_VA, CODE_PA, el ? 2 : 3);
    map(root, CODE_RW_VA, CODE_PA, el ? 0 : 1);
    for (uint32_t p = 0; p < DATA_PAGES; p++)
        if (p != 5) map(root, DATA_VA + p * PAGE, DATA_PA + (p == 7 ? 0 : p) * PAGE, (el ? 0 : 1) | (p == 3 ? 2 : 0));
    return root;
}

static const uint8_t bases[] = {0, 1, 2, 3, 6, 15, 31}; /* 31: SP, kept 16-byte aligned */
static const uint8_t values[] = {8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 21, 7, 18, 28, 31};

static uint32_t memory_insn(void) {
    uint32_t rn = bases[rnd(sizeof bases)], rt = values[rnd(sizeof values)], rt2 = values[rnd(sizeof values)];
    uint32_t load = rnd(2), regs = rn << 5 | rt, size = rnd(4);
    if (rnd(12) == 0) rt = rn == 31 || rn == 0 ? rt : rn, regs = rn << 5 | rt, load = 1; /* the base itself is loaded */
    switch (rnd(9)) {
    case 0: case 1: { /* LDP, STP of X or W; now and then with writeback, never SP */
        if (rt == rt2) rt2 = rt == 12 ? 13 : 12; /* not x19, the count */
        uint32_t mode = rnd(4) || rn == 31 || rt == rn || rt2 == rn ? 2 : 1 + 2 * rnd(2);
        return 0x28000000u | rnd(2) << 31 | mode << 23 | load << 22 | (rnd(24) - 12 & 0x7f) << 15 | rt2 << 10 | regs;
    }
    case 2: /* LDP, STP of Q or D */
        return 0x2d000000u | (1 + rnd(2)) << 30 | load << 22 | (rnd(16) - 8 & 0x7f) << 15 | (rnd(8) + 8) << 10 | rn << 5 | rnd(8);
    case 3: /* LDUR, STUR */
        return size << 30 | 0x38000000u | load << 22 | (rnd(512) & 0x1ff) << 12 | regs;
    case 4: /* LDR, STR with writeback */
        if (rn == 31 || rt == rn) break;
        return size << 30 | 0x38000400u | rnd(2) << 11 | load << 22 | (rnd(64) - 32 & 0x1ff) << 12 | regs;
    case 5: /* LDRSB, LDRSH, LDRSW */
        size = rnd(3);
        return size << 30 | 0x39800000u | rnd(20) << 10 | regs;
    case 6: /* LDR, STR Q */
        return 0x3d800000u | load << 22 | rnd(16) << 10 | rn << 5 | rnd(16);
    }
    return size << 30 | 0x39000000u | load << 22 | rnd(40) << 10 | regs;
}

static uint32_t make_program(void) {
    uint32_t *c = (uint32_t *)code, n = 0;
    uint32_t len = 20 + rnd(70);
    memset(code, 0, PAGE);
    c[n++] = 0xf1000673; /* subs x19, x19, #1: the loop's count and the first flags */
    uint32_t body = n;
    while (n < body + len) {
        uint32_t left = body + len - n;
        switch (rnd(12)) {
        case 0: c[n++] = 0x54000000u | (1 + rnd(left < 12 ? left : 12)) << 5 | rnd(14); break;       /* B.cond */
        case 1: c[n++] = 0x34000000u | rnd(2) << 31 | rnd(2) << 24 | (1 + rnd(left < 12 ? left : 12)) << 5 | values[rnd(15)]; break;
        case 2: c[n++] = 0x36000000u | rnd(2) << 24 | rnd(32) << 19 | (1 + rnd(left < 12 ? left : 12)) << 5 | values[rnd(15)]; break;
        case 3:
            if (rnd(2)) { /* SP by a multiple of 16, now and then by a page less or more */
                c[n++] = (rnd(2) ? 0x91000000u : 0xd1000000u) | (rnd(5) ? rnd(12) * 16 << 10 : 1u << 22 | 4u << 10) | 31u << 5 | 31u;
                break;
            }
            { uint32_t b = bases[rnd(6)]; c[n++] = (rnd(2) ? 0x91000000u : 0xd1000000u) | rnd(24) << 10 | b << 5 | b; break; }
        case 4: c[n++] = 0xeb00001fu | (uint32_t)values[rnd(14)] << 16 | (uint32_t)values[rnd(14)] << 5; break; /* CMP */
        case 5: c[n++] = 0x8b000000u | (uint32_t)values[rnd(14)] << 16 | (uint32_t)values[rnd(14)] << 5 | values[rnd(14)]; break;
        case 6: if (rnd(6) == 0) { c[n++] = 0xd5033bbf; break; } /* DMB ISH */ /* fall through */
        default: c[n++] = memory_insn();
        }
    }
    /* Patch two instructions further on (with one check when grouped), then run them. x26 has the pair to write. */
    uint32_t patch = n + 4 + rnd(3), at = patch * 4;
    c[n++] = 0xb9000000u | patch << 10 | 27u << 5 | 26u;       /* str w26, [x27, #at] */
    c[n++] = 0xb9000000u | (patch + 1) << 10 | 27u << 5 | 25u; /* str w25, [x27, #at + 4] */
    c[n++] = 0xd5033fdf;                                       /* isb */
    c[n] = 0x14000000u | (patch - n), n++;                     /* b patch */
    while (n < patch) c[n++] = 0xd503201f;
    c[n++] = 0xd2800018; /* movz x24, #0 */
    c[n++] = 0xd2800017; /* movz x23, #0 */
    c[n++] = 0x8b1802d6; /* add x22, x22, x24 */
    c[n++] = 0x8b1706d6; /* add x22, x22, x23, lsl #1 */
    c[n++] = 0x1108035a; /* add w26, w26, #0x200: another immediate the next time */
    c[n++] = 0x11080339; /* add w25, w25, #0x200 */
    c[n] = 0xb5000013u | ((0u - n) & 0x7ffff) << 5, n++;       /* cbnz x19, the start */
    c[n++] = 0xd4000001; /* svc #0 */
    (void)at;
    return n;
}

static void run(HvCpu *cpu, int el, uint64_t seed, int regions) {
    m.regions = 0;
    hv_knob[HV_K_REGIONS] = regions, hv_knob[HV_K_STACK] = regions != 0;
    hv_flush_blocks(&m);
    uint64_t root = make_tables(el), s = seed * 0x9e3779b97f4a7c15ull + 1;
    for (uint32_t i = 0; i < DATA_SIZE; i += 8) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        memcpy(data + i, &s, 8);
    }
    hv_cpu_reset(cpu, &m);
    cpu->cpacr_el1 = 3u << 20;
    cpu->mair_el1 = 0xff;
    cpu->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32;
    cpu->ttbr0_el1 = root;
    cpu->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    cpu->vbar_el1 = VEC_VA;
    cpu->el = (uint32_t)el;
    cpu->daif = 0;
    m.stop_pc = VEC_VA + (el ? 0x200 : 0x400);
    hv_tlb_flush(cpu);
    for (int i = 0; i < 31; i++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, cpu->x[i] = s;
    for (int i = 0; i < 32; i++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, cpu->v[i] = (__uint128_t)s << 64 | s * 31;
    for (uint32_t i = 0; i < sizeof bases; i++) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        uint64_t page = DATA_VA + (1 + s % 6) * PAGE; /* most often well inside a writable page; else around a page's end */
        uint64_t va = s >> 8 & 3 ? DATA_VA + (s >> 10 & 1 ? 1 : 6) * PAGE + 1024 + (s >> 16) % 8192 : page - 200 + (s >> 16) % 400;
        if (s >> 11 & 3) va &= ~15ull;
        if (bases[i] == 31) cpu->sp = va & ~15ull;
        else cpu->x[bases[i]] = va;
    }
    cpu->x[19] = LOOPS;
    cpu->x[22] = 0;
    cpu->x[25] = 0xd2800037; /* movz x23, #1 */
    cpu->x[26] = 0xd2800058; /* movz x24, #2 */
    cpu->x[27] = CODE_RW_VA;
    cpu->nzcv = 0;
    cpu->pc = CODE_VA;
}

int main(void) {
    static HvCpu a, b;
    static uint8_t want[DATA_SIZE], want_code[PAGE], start_code[PAGE];
    int failures = 0, faults = 0, grouped = 0, stacks = 0, programs = getenv("FUZZ") ? atoi(getenv("FUZZ")) : 3000;
    setvbuf(stdout, NULL, _IONBF, 0);
    if (hv_machine_init(&m, 8 << 20) != 0) return 1;
    if (hv_knob[HV_K_HOT] > 0) hv_knob[HV_K_HOT] = -1; /* this is about what only hot code has: all of it at once */
    pt = aligned_alloc(PAGE, PT_SIZE), data = aligned_alloc(PAGE, DATA_SIZE), code = aligned_alloc(PAGE, PAGE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_machine_add_ram(&m, CODE_PA, PAGE, code, 0);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data, 0);
    static const int sizes[] = {8, 48, 128, 1000};
    for (int k = 0; k < programs && failures < 10; k++) {
        rnd_state = (uint64_t)(k + 1) * 0x2545f4914f6cdd1dull;
        uint32_t n = make_program();
        memcpy(start_code, code, PAGE);
        int el = k & 1, regions = sizes[k >> 1 & 3];
        hv_knob[HV_K_GROUPS] = 0;
        run(&a, el, (uint64_t)k + 1, 0);
        int ra = hv_run(&a);
        memcpy(want, data, DATA_SIZE), memcpy(want_code, code, PAGE);
        memcpy(code, start_code, PAGE);
        run(&b, el, (uint64_t)k + 1, regions);
        int rb = hv_run(&b);
        for (int s = 0; s < 4; s++) grouped += b.gaddend[s] != 0;
        stacks += b.stack_page != HV_TLB_INVALID;
        if (ra != HV_EXIT_HALT || rb != ra) { printf("  FAIL program %d: runs returned %d, %d\n", k, ra, rb), failures++; continue; }
        faults += a.esr_el1 >> 26 != 0x15;
        const char *what = a.elr_el1 != b.elr_el1 ? "ELR" : a.esr_el1 != b.esr_el1 ? "ESR" : a.far_el1 != b.far_el1 ? "FAR" :
                           a.spsr_el1 != b.spsr_el1 ? "SPSR" : memcmp(a.x, b.x, sizeof a.x) ? "a register" :
                           a.sp != b.sp || a.sp_el0 != b.sp_el0 ? "SP" : memcmp(a.v, b.v, sizeof a.v) ? "a vector register" :
                           memcmp(want, data, DATA_SIZE) ? "memory" : memcmp(want_code, code, PAGE) ? "code" : NULL;
        if (!what) continue;
        failures++;
        printf("  FAIL program %d (%u instructions, EL%d, regions %d): %s differs; ELR %llx, %llx ESR %llx, %llx FAR %llx, %llx\n", k, n, el, regions, what,
               (unsigned long long)a.elr_el1, (unsigned long long)b.elr_el1, (unsigned long long)a.esr_el1, (unsigned long long)b.esr_el1,
               (unsigned long long)a.far_el1, (unsigned long long)b.far_el1);
        for (int i = 0; i < 31; i++) if (a.x[i] != b.x[i]) printf("    x%d %llx, %llx\n", i, (unsigned long long)a.x[i], (unsigned long long)b.x[i]);
    }
    if (!grouped || !stacks || !faults || faults == programs) printf("  FAIL nothing tested: %d groups, %d stacks, %d faults\n", grouped, stacks, faults), failures++;
    printf("regions: %d programs (%d ended in a fault), %d failures\n", programs, faults, failures);
    return failures != 0;
}
