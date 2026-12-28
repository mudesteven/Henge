// HV_KSITES: the kernel's loads, stores, pairs and groups remember the page they last found their address in (HvCpu.ksites), as the
// user's do with HV_SITES and HV_GSITES (test_sites.c, test_gsites.c). Whatever takes a kernel page away, changes it, makes it read-only
// or turns it into code must make them forget: with the page's TLB entry still there and with another page's in its slot, with PAN and
// without, by this CPU and by another. What only drops user pages (a process switch) leaves them.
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
#include "sysreg.h"

#define PT 0x80000000ull
#define PT0 (PT + 5 * PAGE) /* TTBR0's: nothing in the user half */
#define RAM 0x90000000ull
#define PAGE 16384u
#define RAM_PAGES 12u
#define HIGH 0xfffffe0040000000ull  /* page 0: code; 1: below the page; 2: the page; 3: above it; 5: the page again, to run */
#define P (HIGH + 2 * PAGE)
#define ALIAS (P + (1ull << 28))    /* another page of its TLB slot */
#define CODEVA (HIGH + 5 * PAGE)
#define LOW 0x40000000ull
#define VEC 0x600000000ull
#define KERNEL (1ull << 54)                  /* EL1 may read, write and run it */
#define KERNEL_RO (2ull << 6 | 1ull << 54)   /* read and run */

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram;
static int failures, checks;

static void check(int ok, const char *what, const char *how, int n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL %s: %s (%d)\n", how, what, n);
}
static uint64_t desc(uint32_t ram_page, uint64_t attr) { return (RAM + ram_page * PAGE) | 3 | 3u << 8 | 1u << 10 | attr; }
static uint32_t l3_index(uint64_t va) { return ((va >> 25 & 0x7ff) == (HIGH >> 25 & 0x7ff) ? 6144u : 8192u) + (uint32_t)(va >> 14 & 0x7ff); }
static _Atomic uint64_t *leaf(uint64_t va) { return (_Atomic uint64_t *)(void *)pt + l3_index(va); }
static uint64_t word(uint32_t page) { uint64_t v; memcpy(&v, ram + page * PAGE + 64, 8); return v; }

static void tables(void) {
    uint64_t *t = (uint64_t *)(void *)pt;
    memset(t, 0, 6 * PAGE);
    t[HIGH >> 47 & 1] = (PT + PAGE) | 3;
    t[2048 + (HIGH >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (HIGH >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    t[4096 + (ALIAS >> 25 & 0x7ff)] = (PT + 4 * PAGE) | 3;
    atomic_store(leaf(HIGH), desc(0, KERNEL)), atomic_store(leaf(P), desc(1, KERNEL)), atomic_store(leaf(ALIAS), desc(2, KERNEL));
    atomic_store(leaf(CODEVA), desc(1, KERNEL_RO));
}

static void cpu_open(HvCpu *c, uint32_t index) {
    hv_cpu_reset_index(c, &m, index);
    c->mpidr = 0x80000000u | index;
    c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
    c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32;
    c->ttbr0_el1 = PT0, c->ttbr1_el1 = PT;
    c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    c->vbar_el1 = VEC;
    c->daif = 0xf << 6;
}

static void setup(int groups, int nocopies) {
    if (hv_machine_init(&m, 16 << 20)) exit(1);
    if (hv_knob[HV_K_HOT] > 0) hv_knob[HV_K_HOT] = 0; /* the kernel's code is never translated again */
    hv_knob[HV_K_KSITES] = 15, hv_knob[HV_K_KSTACK] = 0, hv_knob[HV_K_GROUPS] = groups, hv_knob[HV_K_NOCOPIES] = nocopies, hv_knob[HV_K_REGIONS] = 0;
    hv_machine_add_ram(&m, PT, 6 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, RAM_PAGES * PAGE, ram, 0);
    hv_flush_blocks(&m);
    tables();
    for (int i = 0; i < 2; i++) cpu_open(&cpus[i], (uint32_t)i), hv_tlb_flush(&cpus[i]);
    m.stop_pc = VEC + 0x200;
}

/* Each has code of its own at 64 * its number, and another copy (its own sites) at 1024 on, for the other page. x1: the base, x2: 0,
   x5 (and x6): what is stored. off: where the load into x4 reads from x1. */
static const struct { const char *name; uint32_t code[3]; int loads, stores, off; } kinds[] = {
    {"a load", {0xf9400024}, 1, 0, 0},                             /* ldr x4, [x1] */
    {"a load by register", {0xf8626824}, 1, 0, 0},                 /* ldr x4, [x1, x2] */
    {"a store", {0xf8226825}, 0, 1, 0},                            /* str x5, [x1, x2] */
    {"a pair's load", {0xa9400c24}, 1, 0, 0},                      /* ldp x4, x3, [x1] */
    {"a pair's store", {0xa9001825}, 0, 1, 0},                     /* stp x5, x6, [x1] */
    {"a group of loads", {0xf9400024, 0xf9400423}, 1, 0, 0},       /* ldr x4, [x1]; ldr x3, [x1, #8] */
    {"a group with a store", {0xf9400424, 0xf9000025}, 1, 1, 8},   /* ldr x4, [x1, #8]; str x5, [x1] */
};
#define KINDS (int)(sizeof kinds / sizeof *kinds)

static void put_code(void) {
    uint32_t *c = (uint32_t *)(void *)ram;
    memset(c, 0, PAGE);
    for (int k = 0; k < KINDS; k++) for (int o = 0; o < 2; o++) {
        uint32_t *at = c + 16 * k + 256 * o, i = 0;
        for (; i < 3 && kinds[k].code[i]; i++) at[i] = kinds[k].code[i];
        at[i] = 0xd4000001; /* svc #0 */
    }
}

static uint32_t run(HvCpu *c, uint64_t pc, int pan, uint64_t base, uint64_t value) {
    c->el = 1, c->daif = 0xf << 6, c->spsel = 1, c->sp = HIGH + PAGE, c->pc = pc, c->pstate_extra = pan ? HV_PSTATE_PAN : 0;
    c->x[1] = base, c->x[2] = 0, c->x[3] = c->x[4] = 0, c->x[5] = value, c->x[6] = 1;
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(c->esr_el1 >> 26);
}
static int pan;
static uint32_t go(int kind, int other, uint64_t va, uint64_t value) { return run(&cpus[0], HIGH + 64u * (uint32_t)kind + (other ? 1024 : 0), pan, va + 64, value); }

static void fresh(void) {
    tables();
    for (uint32_t p = 1; p < 8; p++) for (uint32_t o = 0; o < PAGE; o += 8) { uint64_t v = 0x1000000ull * p + 7; memcpy(ram + p * PAGE + o, &v, 8); }
    cpus[0].ttbr0_el1 = PT0;
    hv_tlb_flush(&cpus[0]), hv_ijc_switch(&cpus[0]);
}

static uint64_t by_va(uint64_t va) { return va >> 12 & 0xfffffffffffull; }
static uint64_t by_range(uint64_t va) { return (va >> 14 & 0x1fffffffffull) | 2ull << 46; } /* two pages from va */
static uint32_t reqs(int wait) { return (wait & HV_DROP_SITES ? HV_REQ_SITES : 0) | (wait & HV_DROP_KSITES ? HV_REQ_KSITES : 0); }

static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_va", "hv_tlb_flush_va_page", "hv_tlb_flush_kernel_range",
                                  "hv_tlb_flush_kernel_range, a big one", "a remote drop of the page", "a remote drop of a range", "TLBI VAE1", "TLBI RVAE1",
                                  "TLBI VMALLE1", "TLBI VAAE1", "a TLBI by VA posted", "TLBI RVAE1, a big range"};
enum { WAYS = sizeof how / sizeof *how };

static void forget(HvCpu *c, int k, const char *name, int n) {
    int wait = 0, r = 1;
    c->el = 1;
    switch (k) {
    case 0: hv_tlb_flush(c); break;
    case 1: hv_tlb_flush_all(c); break;
    case 2: hv_tlb_flush_va(c, P); break;
    case 3: hv_tlb_flush_va_page(c, P, 0); break;
    case 4: hv_tlb_flush_kernel_range(c, P - PAGE, 2 * PAGE); break;
    case 5: hv_tlb_flush_kernel_range(c, P - (64ull << 20), 128ull << 20); break;
    case 6: case 7: /* as another CPU's TLBI does it (hv_sysreg_sys) */
        r = k == 6 ? hv_tlbi_drop_remote_va(c, P, 0, &wait) : hv_tlbi_drop_remote_range(c, P - PAGE, 2, 0, &wait);
        check((r == 1 || r == -1) && (wait & HV_DROP_WAIT) && (wait & HV_DROP_KSITES), "a remote drop finds that it must wait, for the kernel's sites", how[k], n);
        check(!(wait & HV_DROP_SITES) || (wait & HV_DROP_OPEN), "and not for the user's", name, n);
        hv_cpu_post(c, reqs(wait));
        if (r < 0) hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_va(P));
        hv_tlbi_drop_over(c, wait);
        break;
    case 8: hv_tlbi_apply(c, 0, 8, 7, 1, by_va(P)); break;
    case 9: hv_tlbi_apply(c, 0, 8, 6, 1, by_range(P - PAGE)); break;
    case 10: hv_tlbi_apply(c, 0, 8, 7, 0, 0); break;
    case 11: hv_tlbi_apply(c, 0, 8, 7, 3, by_va(P)); break;
    case 12: hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_va(P)); break;
    case 13: hv_tlbi_apply(c, 0, 8, 6, 1, by_range(P - PAGE) | 1ull << 44 | 31ull << 39); break;
    }
}

static void one_cpu(int groups, int nocopies) {
    setup(groups, nocopies);
    put_code();
    HvCpu *c = &cpus[0];
    enum { MOVED, GONE, READONLY };
    for (pan = 0; pan < 2; pan++)
    for (int kind = 0; kind < KINDS; kind++) {
        if (!groups && kind >= 5) continue; /* the same accesses one by one: nothing new */
        for (int exact = 0; exact < 2; exact++) for (int reval = 0; reval < 2; reval++) for (int k = 0; k < WAYS; k++) for (int loose = 0; loose < 2; loose++)
        for (int now = MOVED; now <= READONLY; now++) {
            int n = groups << 13 | nocopies << 12 | pan << 11 | kind << 8 | exact << 7 | reval << 6 | loose << 5 | now << 3;
            hv_knob[HV_K_TLBIEXACT] = exact, hv_knob[HV_K_REVAL] = reval;
            fresh();
            for (int i = 0; i < 3; i++) {
                check(go(kind, 0, P, 100) == 0x15, "the access", kinds[kind].name, n);
                if (kinds[kind].stores) check(word(1) == 100, "what it stores", kinds[kind].name, n);
                if (kinds[kind].loads) check(c->x[4] == (kinds[kind].off ? 0x1000007 : kinds[kind].stores ? 100 : 0x1000007), "what it loads", kinds[kind].name, n);
            }
            check(c->ksites_used && !c->sites_used, "it remembers its page, with the kernel's", kinds[kind].name, n);
            if (loose) {
                check(go(kind, 1, ALIAS, 50) == 0x15 && c->ksites_used && c->ksites_loose && !c->sites_loose, "another page in the slot", kinds[kind].name, n);
                uint64_t was = atomic_load(leaf(P)); /* no TLBI: it goes on with the page it remembers */
                atomic_store(leaf(P), desc(5, KERNEL));
                check(go(kind, 0, P, 101) == 0x15 && (kinds[kind].stores ? word(1) == 101 && word(5) == 0x5000007 : c->x[4] == 0x1000007), "a page remembered beyond its entry", kinds[kind].name, n);
                atomic_store(leaf(P), was);
            }
            atomic_store(leaf(P), now == GONE ? 0 : now == READONLY ? desc(1, KERNEL_RO) : desc(3, KERNEL));
            forget(c, k, kinds[kind].name, n);
            uint64_t before = word(1);
            uint32_t ec = go(kind, 0, P, 102);
            int faults = now == GONE || (now == READONLY && kinds[kind].stores);
            check(ec == (faults ? 0x25u : 0x15u), kinds[kind].name, how[k], n);
            if (kinds[kind].stores) check(word(1) == before && word(3) == (now == MOVED ? 102 : 0x3000007), "where the store went", how[k], n);
            else if (!faults) check(c->x[4] == (now == MOVED ? 0x3000007 : 0x1000007), "what the load returns", how[k], n);
        }
    }
    hv_knob[HV_K_TLBIEXACT] = hv_knob[HV_K_REVAL] = 0;
    pan = 1;
    /* What only drops user pages leaves the kernel's sites, which have none: a process switch, the user half going, TLBIs of user pages. */
    for (int kind = 0; kind < KINDS; kind++) for (int k = 0; k < 5; k++) {
        fresh();
        for (int i = 0; i < 3; i++) go(kind, 0, P, 100);
        int wait = 0;
        switch (k) {
        case 0: c->ttbr0_el1 = PT0 | 1ull << 48, hv_tlb_switch_user(c, PT0, PT0 | 1ull << 48), hv_ijc_switch(c); break;
        case 1: hv_tlb_flush_user(c); break;
        case 2: hv_tlb_flush_user_range(c, LOW, 64 * PAGE); break;
        case 3: hv_tlbi_apply(c, 0, 8, 7, 2, 1ull << 48); break; /* ASIDE1 */
        case 4: check(hv_tlbi_drop_remote_va(c, LOW + 2 * PAGE, 0, &wait) != 0 && !(wait & HV_DROP_KSITES), "a user page's remote drop", kinds[kind].name, k);
                hv_tlbi_drop_over(c, wait); break;
        }
        check(c->ksites_used != 0, "the kernel's sites are kept", kinds[kind].name, k);
        check(go(kind, 0, P, 103) == 0x15 && (kinds[kind].stores ? word(1) == 103 : c->x[4] == 0x1000007), "and right", kinds[kind].name, k);
    }
    /* A page becomes code (no page table changes, no TLBI): a store that remembers it must be noticed, whichever CPU translates the
       code, and with its entry gone from the TLB too. The code at the page's word 16 is movz x3, #n; svc. */
    for (int kind = 0; kind < KINDS; kind++) if (kinds[kind].stores && (groups || kind < 5))
        for (int loose = 0; loose < 2; loose++) for (int who = 0; who < 2; who++) for (int again = 0; again < 3; again++) {
            int n = kind << 8 | loose << 2 | who << 1 | again;
            HvCpu *by = &cpus[who];
            if (!again) {
                fresh(), hv_flush_blocks(&m);
                hv_tlb_flush(&cpus[1]);
            }
            uint64_t v = 0xd4000001d2800003ull | (uint64_t)(7 + again) << 5, w = 0xd4000001d2800003ull | (uint64_t)(70 + again) << 5;
            for (int i = 0; i < 3; i++) check(go(kind, 0, P, v) == 0x15 && word(1) == v, "the store", "code", n);
            if (loose) check(go(kind, 1, ALIAS, 50) == 0x15, "another page in the slot", "code", n);
            check(run(by, CODEVA + 64, 1, 0, 0) == 0x15 && by->x[3] == 7u + (unsigned)again, "the code there", kinds[kind].name, n);
            check(go(kind, 0, P, w) == 0x15 && word(1) == w, "the store to code", kinds[kind].name, n);
            check(run(by, CODEVA + 64, 1, 0, 0) == 0x15 && by->x[3] == 70u + (unsigned)again, "the code after the store", kinds[kind].name, n);
        }
    /* The page's ends: neighbours in address that are not neighbours in memory. */
    fresh();
    atomic_store(leaf(P - PAGE), desc(6, KERNEL)), atomic_store(leaf(P + PAGE), desc(4, KERNEL));
    hv_tlb_flush(c);
    for (int kind = 0; kind < KINDS; kind++) for (int d = -24; d <= 8; d++) for (int end = 0; end < 2; end++) {
        if (!groups && kind >= 5) continue;
        uint64_t at = P + (end ? PAGE : 0) + (uint64_t)(int64_t)d;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) go(kind, 0, P, 1); /* remembers P */
            for (uint32_t b = 0; b < 16; b++) ram[(at + b < P ? 6 : at + b < P + PAGE ? 1 : 4) * PAGE + ((at + b) & (PAGE - 1))] = (uint8_t)(b + 1);
            check(go(kind, 0, at - 64, 0xf1f2f3f4f5f6f7f8ull) == 0x15, "at a page's end", kinds[kind].name, d);
            uint64_t x4 = 0, got = 0, o = (uint64_t)kinds[kind].off;
            for (uint32_t b = 0; b < 8; b++) x4 |= (uint64_t)ram[(at + b < P ? 6 : at + b < P + PAGE ? 1 : 4) * PAGE + ((at + b) & (PAGE - 1))] << 8 * b;
            for (uint32_t b = 0; b < 8; b++) got |= (uint64_t)(o + b + 1) << 8 * b;
            if (kinds[kind].stores) check(x4 == 0xf1f2f3f4f5f6f7f8ull, "what a store at a page's end writes", kinds[kind].name, d);
            if (kinds[kind].loads && (o || !kinds[kind].stores)) check(c->x[4] == got, "what a load at a page's end returns", kinds[kind].name, d);
        }
    }
    /* An address that differs from the page remembered, or from what stands for none, in every bit but the last few; and user
       addresses: a fault, whatever is remembered. */
    for (int kind = 0; kind < KINDS; kind++) for (int none = 0; none < 3; none++) for (uint64_t d = 1; d <= 24; d += 7) {
        if (!groups && kind >= 5) continue;
        fresh();
        if (none != 1) go(kind, 0, P, 1), go(kind, 0, P, 1); /* remembers P */
        uint64_t at = none == 2 ? (P & 0x0000ffffffffffffull) - d + 1 : ~(none ? HV_TLB_INVALID : P) - d + 1;
        check(go(kind, 0, at - 64, 1) == 0x25, "an address with every bit the other way", kinds[kind].name, (int)d);
    }
    /* One that reads and one that writes, given their entries at the same turn: what the reading one found, in a page that may only
       be read or that has code in it, is no leave for the other to write there. */
    for (int r = 0; r < KINDS; r++) for (int w = 0; w < KINDS; w++) if (!kinds[r].stores && kinds[w].stores && (groups || (r < 5 && w < 5))) for (int code = 0; code < 2; code++) {
        int n = r << 8 | w << 4 | code;
        uint64_t v = 0xd4000001d2800003ull | 7u << 5, to = 0xd4000001d2800003ull | 70u << 5; /* movz x3, #n; svc */
        fresh(), hv_flush_blocks(&m);
        memset(m.next_ksite, 0, sizeof m.next_ksite);
        go(r, 0, P, 1), go(w, 1, ALIAS, 1);
        memcpy(ram + PAGE + 64, &v, 8);
        atomic_store(leaf(P), desc(1, code ? KERNEL : KERNEL_RO)), hv_tlb_flush(c);
        if (code) check(run(c, CODEVA + 64, 1, 0, 0) == 0x15 && c->x[3] == 7, "the code there", kinds[w].name, n);
        for (int i = 0; i < 3; i++) go(r, 0, P, 1);
        uint32_t ec = go(w, 1, P, to);
        if (code) check(ec == 0x15 && word(1) == to && run(c, CODEVA + 64, 1, 0, 0) == 0x15 && c->x[3] == 70, "a store to code that a load remembers", kinds[w].name, n);
        else check(ec == 0x25 && word(1) == v, "a store to a read-only page that a load remembers", kinds[w].name, n);
    }
    /* And at any turn: no entry is ever used by both, nor by both tables. */
    static uint8_t used[HV_KSITES];
    memset(used, 0, sizeof used);
    for (uint32_t turn = 0; turn < 2 * HV_KSITES_TABLE; turn += 13) for (pan = 0; pan < 2; pan++) for (int kind = 0; kind < KINDS; kind++) {
        if (!groups && kind >= 5) continue;
        if (!kind) {
            fresh(), hv_flush_blocks(&m);
            for (int t = 0; t < 2; t++) m.next_ksite[t][0] = m.next_ksite[t][1] = turn;
        }
        hv_tlb_flush(c);
        for (int i = 0; i < 3; i++) go(kind, 0, P, 1);
        for (uint32_t i = 0; i < HV_KSITES; i++) if (c->ksites[i].page != HV_TLB_INVALID) used[i] |= (uint8_t)((kinds[kind].stores ? 2 : 1) << 2 * pan);
    }
    int reads = 0, writes = 0, mixed = 0;
    for (uint32_t i = 0; i < HV_KSITES; i++) {
        int u = used[i];
        reads += u == 1 || u == 4, writes += u == 2 || u == 8, mixed += u && u != 1 && u != 2 && u != 4 && u != 8;
    }
    check(!mixed && reads > 200 && writes > 100, "entries that both a load and a store use, or both tables", "any", mixed);
    hv_machine_free(&m);
}

static void *run_cpu(void *c) { hv_run(c); return NULL; }

/* The L3 table, mapped at HIGH + 12 pages for the mover; page 5 at HIGH + 11 pages: its counts. */
static void mover_tables(void) {
    atomic_store(leaf(HIGH + 8 * PAGE), desc(7, KERNEL));
    atomic_store(leaf(HIGH + 9 * PAGE), desc(1, KERNEL)), atomic_store(leaf(HIGH + 10 * PAGE), desc(3, KERNEL)), atomic_store(leaf(HIGH + 11 * PAGE), desc(5, KERNEL));
    atomic_store(leaf(HIGH + 12 * PAGE), (PT + 3 * PAGE) | 3 | 3u << 8 | 1u << 10 | KERNEL);
    atomic_store(leaf(P - PAGE), desc(6, KERNEL));
}

/* One CPU loads and stores numbers in the page at EL1, by a register; the other moves the page between two pages of memory and, after
   its TLBI, looks for numbers that still arrive in the old one (as in test_kstack). */
static void two_cpus(double secs, int groups, int with_pan) {
    setup(groups, 0);
    memset(ram, 0, RAM_PAGES * PAGE);
    mover_tables();
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0x91000400;                                   /* add x0, x0, #1 */
    c[n++] = 0xf9000020;                                   /* str x0, [x1] */
    c[n++] = 0xa9010020;                                   /* stp x0, x0, [x1, #16] */
    c[n++] = 0xf8226820;                                   /* str x0, [x1, x2] */
    c[n++] = 0xf9401023;                                   /* ldr x3, [x1, #32] */
    c[n++] = 0xa9420c24;                                   /* ldp x4, x3, [x1, #32] */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    static const uint32_t mover[] = {0xf9000001, 0xd5033b9f, 0xd5088325, 0xd5033b9f, 0xf9400087, 0xd2801908, 0xd1000508, 0xb5ffffe8, 0xf9400089, 0xeb07013f, 0xf94000ca, 0x9a8a054a,
        0xf90000ca, 0xf94004ca, 0x9100054a, 0xf90004ca, 0xaa0103eb, 0xaa0203e1, 0xaa0b03e2, 0xaa0303eb, 0xaa0403e3, 0xaa0b03e4};
    n = sizeof mover / 4;
    c = (uint32_t *)(void *)(ram + 7 * PAGE);
    memcpy(c, mover, sizeof mover);
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff);
    for (int i = 0; i < 2; i++) cpus[i].el = 1, cpus[i].spsel = 1, cpus[i].sp = HIGH + PAGE;
    cpus[0].pstate_extra = with_pan ? HV_PSTATE_PAN : 0;
    cpus[0].pc = HIGH, cpus[0].x[1] = P, cpus[0].x[2] = 0;
    cpus[1].pc = HIGH + 8 * PAGE, cpus[1].x[0] = HIGH + 12 * PAGE + (l3_index(P) - 6144) * 8;
    cpus[1].x[1] = desc(3, KERNEL), cpus[1].x[2] = desc(1, KERNEL);
    cpus[1].x[3] = HIGH + 10 * PAGE, cpus[1].x[4] = HIGH + 9 * PAGE;
    cpus[1].x[5] = by_va(P), cpus[1].x[6] = HIGH + 11 * PAGE;
    m.stop_pc = ~0ull;
    pthread_t th[2];
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    usleep((useconds_t)(secs * 1e6));
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    uint64_t late, moves;
    memcpy(&late, ram + 5 * PAGE, 8), memcpy(&moves, ram + 5 * PAGE + 8, 8);
    uint64_t stored = cpus[0].x[0];
    printf("  kernel page moved %llu times under %llu runs of stores (groups %d, PAN %d), %llu numbers came late; at the end %s\n", (unsigned long long)moves,
           (unsigned long long)stored, groups, with_pan, (unsigned long long)late, cpus[0].ksites_used ? "with sites" : "without");
    check(moves > 100 && stored > 100 && !late, "stores in a page after the TLBI that took it away", "two CPUs", groups << 1 | with_pan);
    hv_machine_free(&m);
}

/* The same with the CPU's thread stopped wherever it is, soon after its page went, while the page goes again: now and then in the
   middle of remembering it, between its look at the entry and what it writes down. */
static void stopped(double secs, int groups) {
    setup(groups, 0);
    memset(ram, 0, RAM_PAGES * PAGE);
    mover_tables();
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    c[n++] = 0xf9000020; /* str x0, [x1] */
    c[n++] = 0xf9000420; /* str x0, [x1, #8] */
    c[n++] = 0xd1401021; /* sub x1, x1, #16384: a page that stays, which is remembered instead */
    c[n++] = 0xf9000020;
    c[n++] = 0x91401021; /* add x1, x1, #16384 */
    c[n++] = 0xf8226820; /* str x0, [x1, x2]: and this one again: what is wrong with it now, the first store finds after the CPU has said it is done */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    cpus[0].el = 1, cpus[0].spsel = 1, cpus[0].pc = HIGH, cpus[0].sp = HIGH + PAGE, cpus[0].x[1] = P, cpus[0].x[2] = 0;
    cpus[0].pstate_extra = HV_PSTATE_PAN;
    m.stop_pc = ~0ull;
    pthread_t th;
    pthread_create(&th, NULL, run_cpu, &cpus[0]);
    mach_port_t port = pthread_mach_thread_np(th);
    usleep(20000);
    uint64_t moves = 0, late = 0, posted = 0, end = mach_absolute_time() + (uint64_t)(secs * 24e6);
    uint32_t seed = 1, page = 1;
    while (mach_absolute_time() < end) {
        seed = seed * 1103515245 + 12345;
        for (volatile uint32_t i = 0; i < (seed >> 16 & 1023); i++) ;
        thread_suspend(port);
        thread_state_data_t st;
        mach_msg_type_number_t cnt = ARM_THREAD_STATE64_COUNT;
        thread_get_state(port, ARM_THREAD_STATE64, (thread_state_t)st, &cnt); /* only then has it really stopped */
        page ^= 2; /* 1, 3 */
        atomic_store(leaf(P), desc(page, KERNEL));
        int wait = 0, r = hv_tlbi_drop_remote_va(&cpus[0], P, 0, &wait);
        uint64_t seq = r == 1 ? wait & HV_DROP_WAIT ? hv_cpu_post(&cpus[0], reqs(wait)) : 0
                              : (posted++, hv_cpu_post_tlbi(&cpus[0], 0, 8, 3, 1, by_va(P)));
        thread_resume(port);
        if (seq) hv_cpu_sync(NULL, &cpus[0], seq);
        hv_tlbi_drop_over(&cpus[0], wait);
        _Atomic uint64_t *old = (_Atomic uint64_t *)(void *)(ram + (page ^ 2) * PAGE);
        uint64_t was = atomic_load(old);
        for (volatile int i = 0; i < 100; i++) ;
        late += atomic_load(old) != was, moves++;
    }
    hv_machine_halt(&m, HV_HALT_HOST);
    pthread_join(th, NULL);
    printf("  kernel page moved %llu times with the CPU stopped (groups %d), %llu left to it, %llu numbers came late\n", (unsigned long long)moves, groups,
           (unsigned long long)posted, (unsigned long long)late);
    check(moves > 100 && !late, "stores in a page after the TLBI that took it away", "a stopped CPU", groups);
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 6 * PAGE), ram = aligned_alloc(PAGE, RAM_PAGES * PAGE);
    double secs = getenv("SECS") ? atof(getenv("SECS")) : 1;
    for (int groups = 0; groups < 2; groups++) {
        for (int nocopies = 0; nocopies < 1 + groups; nocopies++) one_cpu(groups, nocopies);
        for (int p = 0; p < 2; p++) two_cpus(secs, groups, p);
        stopped(2 * secs, groups);
    }
    printf("kernel sites: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
