// HV_KLINEAR: EL1 loads find a 32 MB chunk of the kernel's half that the page tables map linearly onto RAM in HvCpu.klinear, with no TLB
// lookup. Shows that they do (a TLB entry made to lie is not looked at), that loads get the same values and faults as through the TLB at
// a chunk's ends, in an empty slot and in another chunk's, and that whatever would take a TLB entry of any page of the chunk away takes
// the chunk too: every TLBI form, here and from another CPU, translation registers, PAN, permissions; and, by two CPUs and by a CPU
// stopped anywhere, that no load reads through a chunk once the TLBI that took its mapping away is over.
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define BIG 0xa0000000ull           /* 3 chunks of RAM, 32 MB aligned */
#define CHUNK (32ull << 20)
#define PAGE 16384u
#define HIGH 0xfffffe0040000000ull  /* level 2 entry 0x20: a table of small pages (code, a log page, the page tables) */
#define CA (HIGH + 2 * CHUNK)       /* 0x22: a block, to BIG at first */
#define CB (HIGH + 3 * CHUNK)       /* 0x23: a block, to BIG + CHUNK */
#define CP (HIGH + 4 * CHUNK)       /* 0x24: small pages, linear onto BIG + 2 * CHUNK */
#define CQ (HIGH + 5 * CHUNK)       /* 0x25: a block, to BIG always */
#define VEC 0x600000000ull
#define KERNEL (1ull << 54)
#define KERNEL_RO (2ull << 6 | 1ull << 54)
#define USER_RW (1ull << 6 | 1ull << 53 | 1ull << 54)
#define OFF 0x120450ull             /* where in a chunk the loads are (and a group's, 4 KB on, in the same page) */
#define OTHER 0x1000000ull          /* another page of it */

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram, *big, *fake;
static int failures, checks, groups, nocopies;

static uint64_t *table(int page) { return (uint64_t *)(void *)(pt + (size_t)page * PAGE); }
static _Atomic uint64_t *l2(uint64_t va) { return (_Atomic uint64_t *)(void *)table(2) + (va >> 25 & 0x7ff); }
static uint64_t block(uint64_t pa, uint64_t attr) { return pa | 1 | 3u << 8 | 1u << 10 | attr; }
static uint64_t page_desc(uint64_t pa, uint64_t attr) { return pa | 3 | 3u << 8 | 1u << 10 | attr; }
static uint64_t mark(int which, uint64_t off) { return 0xa000000000000000ull + ((uint64_t)which << 56) + off; }
static void set_big(uint64_t pa, uint64_t v) { memcpy(big + (pa - BIG), &v, 8); }
static uint64_t get_big(uint64_t pa) { uint64_t v; memcpy(&v, big + (pa - BIG), 8); return v; }
static void marks(uint64_t off) { for (int c = 0; c < 3; c++) set_big(BIG + c * CHUNK + off, mark(c, off)); }

static void check(int ok, const char *what, const char *how, int n) {
    checks++;
    if (!ok) printf("  FAIL %s: %s (%d)\n", how, what, n), failures++;
}

static int live(HvCpu *c, uint64_t va) { return c->klinear[hv_klinear_slot(va)].tag == (va & ~(CHUNK - 1)) - HV_TLB_ADJ; }

static const uint32_t code[] = {
    0xf9400024, 0xd4000001,                         /* 0: ldr x4, [x1] */
    0xa9401424, 0xd4000001,                         /* 8: ldp x4, x5, [x1] */
    0xf9000020, 0xd4000001,                         /* 16: str x0, [x1] */
    0xf9400024, 0xf9400425, 0xf947d023, 0xd4000001, /* 24: ldr x4, [x1]; ldr x5, [x1, #8]; ldr x3, [x1, #4000]: a group of loads */
    0xf8626824, 0xd4000001,                         /* 40: ldr x4, [x1, x2] */
    0xf85f8024, 0xd4000001,                         /* 48: ldur x4, [x1, #-8] */
    0xf94003e4, 0xd4000001,                         /* 56: ldr x4, [sp] */
    0xf8400824, 0xd4000001,                         /* 64: ldtr x4, [x1] */
    0x3dc00020, 0xd4000001,                         /* 72: ldr q0, [x1] */
    0xad400420, 0xd4000001,                         /* 80: ldp q0, q1, [x1] */
    0xf8408424, 0xd4000001,                         /* 88: ldr x4, [x1], #8 */
};

static void setup(int knob) {
    memset(pt, 0, 8 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) exit(1);
    hv_knob[HV_K_KLINEAR] = knob, hv_knob[HV_K_GROUPS] = groups, hv_knob[HV_K_NOCOPIES] = nocopies, hv_knob[HV_K_REGIONS] = 0;
    hv_knob[HV_K_REVAL] = hv_knob[HV_K_TLBIEXACT] = 0;
    hv_machine_add_ram(&m, PT, 8 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_machine_add_ram(&m, BIG, 3 * CHUNK, big, 0);
    hv_flush_blocks(&m);
    memcpy(ram, code, sizeof code);
    uint64_t *t0 = table(0), *t1 = table(1), *t2 = table(2), *t3 = table(3), *t4 = table(4);
    t0[0] = t0[1] = (PT + PAGE) | 3;
    t1[HIGH >> 36 & 0x7ff] = t1[0x40000000ull >> 36 & 0x7ff] = (PT + 2 * PAGE) | 3;
    t2[HIGH >> 25 & 0x7ff] = (PT + 3 * PAGE) | 3;
    t2[CA >> 25 & 0x7ff] = block(BIG, KERNEL);
    t2[CB >> 25 & 0x7ff] = block(BIG + CHUNK, KERNEL);
    t2[CP >> 25 & 0x7ff] = (PT + 4 * PAGE) | 3;
    t2[CQ >> 25 & 0x7ff] = block(BIG, KERNEL);
    for (int i = 0; i < 8; i++) t3[i] = page_desc(RAM + (uint64_t)i * PAGE, KERNEL); /* page 0: code; 1: a log */
    t3[12] = page_desc(PT + 2 * PAGE, KERNEL);                                        /* the level 2 table, to change from guest code */
    for (int i = 0; i < 2048; i++) t4[i] = page_desc(BIG + 2 * CHUNK + (uint64_t)i * PAGE, KERNEL);
    /* page 5 on: another set of tables for TTBR1, a copy */
    table(5)[1] = (PT + 6 * PAGE) | 3;
    table(6)[HIGH >> 36 & 0x7ff] = (PT + 7 * PAGE) | 3;
    for (int i = 0; i < 2; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32;
        c->ttbr0_el1 = c->ttbr1_el1 = PT;
        c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        c->vbar_el1 = VEC;
        c->daif = 0xf << 6;
        hv_tlb_flush(c);
    }
    m.stop_pc = VEC + 0x200;
}


/* From HIGH + at at EL1 to its SVC or a fault; returns the exception's class. */
static uint32_t go(int pan, uint32_t at, uint64_t x1) {
    HvCpu *c = &cpus[0];
    c->el = 1, c->daif = 0xf << 6, c->spsel = 1, c->sp = HIGH + PAGE + 64, c->pc = HIGH + at, c->x[1] = x1;
    c->pstate_extra = pan ? HV_PSTATE_PAN : 0;
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(c->esr_el1 >> 26);
}

/* The TLB's read entries for va's page (both EL1 tables) say it is in `fake`: a load that looks there reads 0xdead...; one that finds
   the chunk does not. */
static void lie(HvCpu *c, uint64_t va) {
    uint64_t pg = va & ~(uint64_t)(PAGE - 1);
    for (int t = 1; t < 3; t++)
        hv_tlb_set(c, hv_tlb_code((uint32_t)(va >> 14) & (HV_TLB_SIZE - 1), t),
                   (HvTlbEntry){pg - HV_TLB_ADJ, HV_TLB_INVALID, HV_TLB_INVALID, (int64_t)((uint64_t)(uintptr_t)fake - pg)});
    c->nkernel_fills = HV_KERNEL_FILLS + 1; /* not logged: the next flush clears every entry */
}

/* The fast way is taken: for single loads, pairs, register offsets, vectors, groups; not off SP, nor for LDTR. */
static void fast(int knob) {
    setup(knob);
    HvCpu *c = &cpus[0];
    for (int pan = 0; pan < 2; pan++) {
        hv_tlb_flush(c);
        marks(OFF), marks(OFF + 8), marks(OFF + 4000), marks(OFF + 16), marks(OFF + 24);
        check(go(pan, 0, CA + OFF) == 0x15 && c->x[4] == mark(0, OFF), "a load", "fast", pan);
        check(live(c, CA) == (knob != 0), "the chunk is filled with the knob", "fast", pan);
        check(!live(c, HIGH), "a chunk of pages not linear is not", "fast", pan);
        uint64_t fills = c->fill_seq, slow = m.stat_slow_mem;
        lie(c, CA + OFF);
        uint64_t want = knob ? mark(0, OFF) : 0xdeaddeaddeaddeadull;
        check(go(pan, 0, CA + OFF) == 0x15 && c->x[4] == want, "ldr: through the chunk, not the TLB", "fast", pan);
        check(go(pan, 8, CA + OFF) == 0x15 && c->x[4] == want && c->x[5] == (knob ? mark(0, OFF + 8) : want), "ldp", "fast", pan);
        c->x[2] = 8;
        check(go(pan, 40, CA + OFF) == 0x15 && c->x[4] == (knob ? mark(0, OFF + 8) : want), "ldr at a register offset", "fast", pan);
        check(go(pan, 48, CA + OFF + 8) == 0x15 && c->x[4] == want, "ldur", "fast", pan);
        check(go(pan, 72, CA + OFF) == 0x15 && (uint64_t)c->v[0] == want, "ldr q", "fast", pan);
        check(go(pan, 80, CA + OFF) == 0x15 && (uint64_t)c->v[0] == want && (uint64_t)c->v[1] == (knob ? mark(0, OFF + 16) : want), "ldp q", "fast", pan);
        check(go(pan, 88, CA + OFF) == 0x15 && c->x[4] == want && c->x[1] == CA + OFF + 8, "ldr, post-index", "fast", pan);
        check(go(pan, 24, CA + OFF) == 0x15 && c->x[4] == want && c->x[5] == (knob ? mark(0, OFF + 8) : want) && c->x[3] == (knob ? mark(0, OFF + 4000) : want),
              groups ? "a group" : "three loads", "fast", pan);
        check(c->fill_seq == fills && m.stat_slow_mem == slow, "no refill, no helper", "fast", pan);
        /* what a fast load must not do */
        c->sp = HIGH + PAGE + 64;
        check(go(pan, 64, CA + OFF) == 0x25, "LDTR: an EL0 access", "fast", pan);
        /* a store goes through the TLB (which lies about this page only for reads) */
        c->x[0] = 0x5555;
        check(go(pan, 16, CA + OFF) == 0x15 && get_big(BIG + OFF) == 0x5555, "a store", "fast", pan);
    }
    hv_machine_free(&m);
}

/* Where a chunk ends, in an empty slot, in another chunk's slot: the same as the TLB would do. */
static void edges(void) {
    setup(1);
    HvCpu *c = &cpus[0];
    for (int pan = 0; pan < 2; pan++) {
        hv_tlb_flush(c);
        marks(OFF);
        set_big(BIG + CHUNK - 8, 0x1111), set_big(BIG + CHUNK, 0x2222), set_big(BIG + 2 * CHUNK, 0x3333);
        check(go(pan, 0, CA + OFF) == 0x15 && live(c, CA), "filled", "edges", pan);
        check(go(pan, 0, CA + CHUNK - 8) == 0x15 && c->x[4] == 0x1111, "the last 8 bytes", "edges", pan);
        check(go(pan, 8, CA + CHUNK - 8) == 0x15 && c->x[4] == 0x1111 && c->x[5] == 0x2222, "a pair across into the next chunk, mapped on", "edges", pan);
        atomic_store(l2(CB), block(BIG + 2 * CHUNK, KERNEL)); /* the next chunk somewhere else */
        hv_tlb_flush(c);
        go(pan, 0, CA + OFF);
        check(go(pan, 8, CA + CHUNK - 8) == 0x15 && c->x[4] == 0x1111 && c->x[5] == 0x3333, "a pair across into the next chunk, mapped elsewhere", "edges", pan);
        check(go(pan, 0, CA - 8) == 0x25, "below the chunk: nothing", "edges", pan);
        check(go(pan, 0, CA + (4ull << 30) + OFF) == 0x25 && live(c, CA), "another chunk in its slot: nothing", "edges", pan);
        atomic_store(l2(CB), 0);
        hv_tlb_flush(c);
        go(pan, 0, CA + OFF);
        uint32_t ec = go(pan, 24, CA + CHUNK - 16);
        check(ec == 0x25 && c->far_el1 == CA + CHUNK - 16 + 4000, "a group across the end into nothing", "edges", pan);
        atomic_store(l2(CB), block(BIG + CHUNK, KERNEL));
        for (uint32_t s = 0; s < HV_KLINEAR_SLOTS; s += 9)
            check(go(pan, 0, hv_klinear_empty(s) + 8) == 0x25 && go(pan, 24, hv_klinear_empty(s) - 4000) == 0x25, "an address at an empty slot's tag", "edges", (int)s);
    }
    /* A chunk of small pages, linear: filled once it has had a few refills; one page moved: not linear any more. */
    hv_tlb_flush(c);
    int n = 0;
    for (; n < 64 && !live(c, CP); n++) {
        set_big(BIG + 2 * CHUNK + (uint64_t)n * PAGE + 8, mark(7, (uint64_t)n));
        check(go(0, 0, CP + (uint64_t)n * PAGE + 8) == 0x15 && c->x[4] == mark(7, (uint64_t)n), "a page of a chunk of small pages", "pages", n);
    }
    check(live(c, CP) && n > 1 && n <= 16, "filled after a few refills", "pages", n);
    lie(c, CP + 8);
    check(go(0, 0, CP + 8) == 0x15 && c->x[4] == mark(7, 0), "through the chunk", "pages", 0);
    table(4)[3] = page_desc(BIG + 2 * CHUNK + 100 * PAGE, KERNEL);
    set_big(BIG + 2 * CHUNK + 100 * PAGE + 8, 0x4444);
    hv_tlbi_apply(c, 0, 8, 7, 1, (CP + 3 * PAGE) >> 12 & 0xfffffffffffull);
    check(!live(c, CP), "dropped by a TLBI of one page", "pages", 0);
    check(go(0, 0, CP + 3 * PAGE + 8) == 0x15 && c->x[4] == 0x4444, "the page moved", "pages", 0);
    for (int i = 0; i < 40; i++) go(0, 0, CP + (uint64_t)(i + 10) * PAGE + 8);
    check(!live(c, CP), "not linear now: never filled", "pages", 0);
    /* User pages in the kernel's half: with PAN, EL1 may not read them; never a chunk. */
    atomic_store(l2(CA), block(BIG, USER_RW));
    hv_tlb_flush(c);
    marks(OFF);
    for (int i = 0; i < 4; i++) {
        check(go(0, 0, CA + OFF) == 0x15 && c->x[4] == mark(0, OFF) && !live(c, CA), "EL0's chunk: read without PAN, not filled", "user", i);
        check(go(1, 0, CA + OFF) == 0x25 && !live(c, CA), "with PAN: a fault", "user", i);
    }
    /* Read-only: a chunk for loads; stores fault. */
    atomic_store(l2(CA), block(BIG, KERNEL_RO));
    hv_tlb_flush(c);
    check(go(0, 0, CA + OFF) == 0x15 && c->x[4] == mark(0, OFF) && live(c, CA), "read-only: filled", "read-only", 0);
    check(go(0, 16, CA + OFF) == 0x25, "a store faults", "read-only", 0);
    /* Not global, or without the access flag: never. */
    atomic_store(l2(CA), block(BIG, KERNEL | 1u << 11));
    hv_tlb_flush(c);
    check(go(0, 0, CA + OFF) == 0x15 && !live(c, CA), "nG: not filled", "nG", 0);
    atomic_store(l2(CA), block(BIG, KERNEL) & ~(1ull << 10));
    hv_tlb_flush(c);
    check(go(0, 0, CA + OFF) == 0x25 && !live(c, CA), "no access flag: a fault", "AF", 0);
    hv_machine_free(&m);
}

static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_all, HV_REVAL", "hv_tlb_flush_va, another page", "hv_tlb_flush_va_page",
    "TLBI VAE1", "TLBI VAE1, another page of it", "TLBI VAE1, HV_TLBI_EXACT", "TLBI RVAE1", "TLBI RVAE1 of 32 MB", "TLBI RVAE1 of 1 GB", "TLBI VMALLE1",
    "a TLBI posted", "a remote drop of the page", "a remote drop of another page", "a remote drop of a range", "TTBR1", "TCR", "SCTLR.E0E", "MAIR",
    "a TLBI of a page of another chunk"};
enum { FORMS = sizeof how / sizeof *how, KEEPS = FORMS - 1 };

static void remote(HvCpu *c, int k, int r, int wait) {
    check(r == 1 && (wait & HV_DROP_WAIT), "the CPU is waited for", how[k], r);
    hv_tlbi_drop_over(c, wait);
}

static void msr(HvCpu *c, uint32_t insn, uint64_t v) {
    c->el = 1, c->x[9] = v;
    hv_sysreg_msr(c, insn | 9, HIGH);
}

static void forget(HvCpu *c, int k) {
    uint64_t va = CA + OFF, other = CA + OTHER, by_va = va >> 12 & 0xfffffffffffull, by_other = other >> 12 & 0xfffffffffffull;
    uint64_t by_range = (va >> 14 & 0x1fffffffffull) | 2ull << 46 | 1ull << 39; /* 4 pages */
    int wait = 0;
    hv_knob[HV_K_REVAL] = k == 2, hv_knob[HV_K_TLBIEXACT] = k == 7;
    c->el = 1;
    switch (k) {
    case 0: hv_tlb_flush(c); break;
    case 1: case 2: hv_tlb_flush_all(c); break;
    case 3: hv_tlb_flush_va(c, other); break;
    case 4: hv_tlb_flush_va_page(c, va, 0); break;
    case 5: case 7: hv_tlbi_apply(c, 0, 8, 7, 1, by_va); break;
    case 6: hv_tlbi_apply(c, 0, 8, 7, 1, by_other); break;
    case 8: hv_tlbi_apply(c, 0, 8, 6, 1, by_range); break;
    case 9: hv_tlbi_apply(c, 0, 8, 6, 1, (CA >> 14 & 0x1fffffffffull) | 2ull << 46 | 1ull << 44 | 31ull << 39); break;
    case 10: hv_tlbi_apply(c, 0, 8, 6, 1, (CA >> 14 & 0x1fffffffffull) | 2ull << 46 | 2ull << 44 | 3ull << 39); break; /* 128 MB: a scan */
    case 11: hv_tlbi_apply(c, 0, 8, 7, 0, 0); break;
    case 12: hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_other); go(0, 56, 0); break; /* taken at the next entry */
    case 13: remote(c, k, hv_tlbi_drop_remote_va(c, va, 0, &wait), wait); break;
    case 14: remote(c, k, hv_tlbi_drop_remote_va(c, other, 0, &wait), wait); break;
    case 15: remote(c, k, hv_tlbi_drop_remote_range(c, va - PAGE, 3, 0, &wait), wait); break;
    case 16: memcpy(table(7), table(2), PAGE), msr(c, 0xd5182020, PT + 5 * PAGE); break;
    case 17: msr(c, 0xd5182040, c->tcr_el1 ^ 1ull << 37); break;
    case 18: msr(c, 0xd5181000, c->sctlr_el1 ^ 1u << 24); break; /* E0E (WXN would take the code away) */
    case 19: msr(c, 0xd518a200, c->mair_el1 ^ 0xff00); break;
    case 20: hv_tlbi_apply(c, 0, 8, 7, 1, (CB + OFF) >> 12 & 0xfffffffffffull); break;
    }
}

/* The chunk is in use; its mapping changes; each way of saying so; then loads see what the page tables say. */
static void invalidate(void) {
    setup(1);
    HvCpu *c = &cpus[0];
    for (int pan = 0; pan < 2; pan++)
        for (int k = 0; k < FORMS; k++)
            for (int to = 0; to < 4; to++) { /* then: elsewhere, EL0's, nothing, read-only */
                int id = pan << 8 | k << 2 | to;
                c->ttbr1_el1 = PT, c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32, c->mair_el1 = 0xff, c->sctlr_el1 &= ~(1ull << 24);
                atomic_store(l2(CA), block(BIG, KERNEL));
                hv_tlb_flush(c);
                marks(OFF), marks(OFF + 8), marks(OFF + 4000);
                check(go(pan, 0, CA + OFF) == 0x15 && c->x[4] == mark(0, OFF) && live(c, CA), "filled", how[k], id);
                check(go(pan, 0, CA + OTHER) == 0x15 && live(c, CA), "another page", how[k], id);
                atomic_store(l2(CA), to == 0 ? block(BIG + CHUNK, KERNEL) : to == 1 ? block(BIG, USER_RW) : to == 2 ? 0 : block(BIG, KERNEL_RO));
                check(go(pan, 0, CA + OFF) == 0x15 && c->x[4] == mark(0, OFF), "until a TLBI: what it was", how[k], id);
                forget(c, k);
                if (k == KEEPS) {
                    check(live(c, CA), "a TLBI of another chunk leaves it", how[k], id);
                    continue;
                }
                check(!live(c, CA), "dropped", how[k], id);
                if (k == 3 || k == 6 || k == 12 || k == 14) hv_tlb_flush_va_page(c, CA + OFF, 0); /* the page's own TLB entry, which a TLBI of another page leaves */
                int faults = to == 2 || (to == 1 && pan);
                uint64_t want = to == 0 ? mark(1, OFF) : mark(0, OFF);
                for (int at = 0; at <= 24; at += 24) {
                    uint32_t ec = go(pan, (uint32_t)at, CA + OFF);
                    check(ec == (faults ? 0x25u : 0x15u) && (faults || c->x[4] == want), at ? "a group of loads" : "a load", how[k], id);
                    check(live(c, CA) == (to == 0 || to == 3) || (k == 2 && !live(c, CA)), "filled again only if a chunk again", how[k], id); /* HV_REVAL may keep the TLB entry: no refill */
                }
            }
    hv_machine_free(&m);
}

static void *run_cpu(void *c) { hv_run(c); return NULL; }

/* CPU 0 loads from a chunk and counts what it should never see; CPU 1 moves the chunk between two places in memory, TLBI VAE1IS, and
   after it marks the place it left with that. */
#define POISON 0x0bad0bad0bad0badull
static void two_cpus(double secs, int pan) {
    setup(1);
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0xf9400022; /* ldr x2, [x1] */
    c[n++] = 0xf9400429; /* ldr x9, [x1, #8] */
    c[n++] = 0xeb03005f; /* cmp x2, x3 */
    c[n++] = 0x9a841484; /* cinc x4, x4, eq */
    c[n++] = 0xeb03013f; /* cmp x9, x3 */
    c[n++] = 0x9a841484;
    c[n++] = 0xf90000a4; /* str x4, [x5] */
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    c[n++] = 0xf90004a0; /* str x0, [x5, #8] */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    static const uint32_t mover[] = {
        0xa9001525, 0xf9000041, 0xd5033b9f, 0xd508832a, 0xd5033b9f, 0xa9000d03, /* B good; CA to B; TLBI; A poisoned */
        0xd280190b, 0xd100056b, 0xb5ffffeb,                                     /* a while */
        0xa9001104, 0xf9000040, 0xd5033b9f, 0xd508832a, 0xd5033b9f, 0xa9000d23, /* A good; CA to A; TLBI; B poisoned */
        0xd280190b, 0xd100056b, 0xb5ffffeb,
        0x910005ad, 0xf90001cd, 0x14000000u | ((0u - 20) & 0x3ffffff)};         /* count; again */
    memcpy(ram + 2 * PAGE, mover, sizeof mover);
    uint64_t a = BIG + OFF, b = BIG + CHUNK + OFF;
    set_big(a, 1), set_big(a + 8, 2), set_big(b, 3), set_big(b + 8, 4);
    for (int i = 0; i < 2; i++) cpus[i].el = 1, cpus[i].spsel = 1;
    cpus[0].pstate_extra = pan ? HV_PSTATE_PAN : 0;
    cpus[0].pc = HIGH, cpus[0].x[1] = CA + OFF, cpus[0].x[3] = POISON, cpus[0].x[5] = HIGH + PAGE;
    HvCpu *m1 = &cpus[1];
    m1->pc = HIGH + 2 * PAGE;
    m1->x[0] = block(BIG, KERNEL), m1->x[1] = block(BIG + CHUNK, KERNEL), m1->x[2] = HIGH + 12 * PAGE + (CA >> 25 & 0x7ff) * 8, m1->x[3] = POISON;
    m1->x[4] = 1, m1->x[5] = 3, m1->x[8] = CQ + OFF, m1->x[9] = CB + OFF, m1->x[10] = (CA + OFF) >> 12 & 0xfffffffffffull, m1->x[14] = HIGH + PAGE + 16;
    /* x4, x5 are the good values of each place; the pairs store them twice: fix the second words */
    m1->x[4] = 1, m1->x[5] = 3;
    set_big(a + 8, 1), set_big(b + 8, 3);
    m.stop_pc = ~0ull;
    pthread_t th[2];
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    usleep((useconds_t)(secs * 1e6));
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    uint64_t late, loads, moves;
    memcpy(&late, ram + PAGE, 8), memcpy(&loads, ram + PAGE + 8, 8), memcpy(&moves, ram + PAGE + 16, 8);
    printf("  chunk moved %llu times under %llu loads (PAN %d), %llu read from where it was\n", (unsigned long long)moves, (unsigned long long)loads, pan, (unsigned long long)late);
    check(moves > 100 && loads > 100 && !late, "loads through a chunk after the TLBI that took it away", "two CPUs", pan);
    hv_machine_free(&m);
}

/* The same with CPU 0's thread stopped anywhere (in a fill of the chunk too), the drops done from here. */
static void stopped(double secs) {
    setup(1);
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0xf9400022; /* ldr x2, [x1] */
    c[n++] = 0xeb03005f; /* cmp x2, x3 */
    c[n++] = 0x9a841484; /* cinc x4, x4, eq */
    c[n++] = 0xf90000a4; /* str x4, [x5] */
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    c[n++] = 0xf90004a0; /* str x0, [x5, #8] */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    cpus[0].el = 1, cpus[0].spsel = 1, cpus[0].pc = HIGH, cpus[0].x[1] = CA + OFF, cpus[0].x[3] = POISON, cpus[0].x[5] = HIGH + PAGE;
    set_big(BIG + OFF, 1), set_big(BIG + CHUNK + OFF, 2);
    m.stop_pc = ~0ull;
    pthread_t th;
    pthread_create(&th, NULL, run_cpu, &cpus[0]);
    mach_port_t port = pthread_mach_thread_np(th);
    usleep(20000);
    uint64_t moves = 0, posted = 0, end = mach_absolute_time() + (uint64_t)(secs * 24e6);
    uint32_t seed = 1, at = 0;
    while (mach_absolute_time() < end) {
        seed = seed * 1103515245 + 12345;
        for (volatile uint32_t i = 0; i < (seed >> 16 & 1023); i++) ;
        uint64_t old = BIG + at * CHUNK + OFF;
        at ^= 1;
        set_big(BIG + at * CHUNK + OFF, at + 1);
        thread_suspend(port);
        thread_state_data_t st;
        mach_msg_type_number_t cnt = ARM_THREAD_STATE64_COUNT;
        thread_get_state(port, ARM_THREAD_STATE64, (thread_state_t)st, &cnt); /* only then has it really stopped */
        atomic_store(l2(CA), block(BIG + at * CHUNK, KERNEL));
        int wait = 0, r = (seed >> 8 & 1) ? hv_tlbi_drop_remote_va(&cpus[0], CA + OFF, 0, &wait) : hv_tlbi_drop_remote_range(&cpus[0], CA + OFF - PAGE, 2, 0, &wait);
        uint64_t seq = r == 1 ? wait & HV_DROP_WAIT ? hv_cpu_post(&cpus[0], wait & HV_DROP_SITES ? HV_REQ_SITES : 0) : 0
                              : (posted++, hv_cpu_post_tlbi(&cpus[0], 0, 8, 3, 1, (CA + OFF) >> 12 & 0xfffffffffffull));
        thread_resume(port);
        if (seq) hv_cpu_sync(NULL, &cpus[0], seq);
        hv_tlbi_drop_over(&cpus[0], wait);
        set_big(old, POISON); /* over: nothing reads it there now */
        moves++;
    }
    hv_machine_halt(&m, HV_HALT_HOST);
    pthread_join(th, NULL);
    uint64_t late, loads;
    memcpy(&late, ram + PAGE, 8), memcpy(&loads, ram + PAGE + 8, 8);
    printf("  chunk moved %llu times with the CPU stopped (%llu left to it), %llu loads, %llu read from where it was\n", (unsigned long long)moves, (unsigned long long)posted,
           (unsigned long long)loads, (unsigned long long)late);
    check(moves > 100 && loads > 100 && !late, "loads through a chunk after the TLBI that took it away", "a stopped CPU", 0);
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 8 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE), fake = aligned_alloc(PAGE, PAGE);
    big = mmap(NULL, 3 * CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (big == MAP_FAILED) return 1;
    memset(fake, 0xad, PAGE);
    for (uint32_t i = 0; i < PAGE; i += 2) fake[i] = 0xad, fake[i + 1] = 0xde;
    double secs = getenv("SECS") ? atof(getenv("SECS")) : 1;
    for (groups = 0; groups < 2; groups++)
        for (nocopies = 0; nocopies < 1 + groups; nocopies++) {
            printf(" groups %d, no copies %d\n", groups, nocopies);
            fast(0);
            fast(1);
            edges();
            invalidate();
            for (int pan = 0; pan < 2; pan++) two_cpus(secs / 2, pan);
            stopped(secs);
        }
    printf("kernel linear chunks: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
