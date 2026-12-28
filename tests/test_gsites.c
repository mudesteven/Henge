// HV_GSITES: groups, stores and pairs remember the page they last found their address in, as loads do with HV_SITES (test_sites.c).
// Whatever takes the page away, changes it, makes it read-only or turns it into code must make them forget: with the page's TLB
// entry still there and with another page's in its slot.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT 0x80000000ull
#define PT2 0xa0000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull /* page 0: code, 2: the page, 3: the page again, to run */
#define P (VA + 2 * PAGE)
#define ALIAS (P + (1ull << 28)) /* another page of its TLB slot */
#define VEC 0x600000000ull
#define AP_RW (1u << 6)
#define AP_RO (3u << 6)

static HvMachine m;
static HvCpu cpu, cpu2;
static uint8_t *pt, *pt2, *ram;
static int failures, checks;
/* SITES_BASE=29 or 31: the same accesses off x29 or SP instead of x1 (HV_SITE_STACK gives those sites of their own part). */
static int base_reg = 1;
static uint32_t rebase(uint32_t insn) { return (insn >> 5 & 31) == 1 ? (insn & ~(31u << 5)) | (uint32_t)base_reg << 5 : insn; }
static int stack_base(void) { /* whether HV_SITE_STACK takes these as the stack's */
    return (base_reg == 31 && (hv_knob[HV_K_SITESTACK] & HV_SITE_STACK_SP)) || (base_reg == 29 && (hv_knob[HV_K_SITESTACK] & HV_SITE_STACK_FP));
}
static void set_base(HvCpu *c, uint64_t v) {
    if (base_reg == 31) c->sp = v;
    else c->x[base_reg] = v;
}

static void check(int ok, const char *what, const char *how, int n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL %s: %s (%d)\n", how, what, n);
}
static uint64_t desc(uint32_t page, uint32_t ap) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | ap; }
static uint64_t *leaf(uint8_t *t, uint64_t va) { return (uint64_t *)(void *)t + 6144 + (va >> 14 & 0x7ff) + ((va >> 25 & 0x7ff) == (VA >> 25 & 0x7ff) ? 0 : 2048); }
static void tables(uint8_t *t8, uint64_t at) {
    uint64_t *t = (uint64_t *)(void *)t8;
    memset(t, 0, 5 * PAGE);
    t[VA >> 47] = (at + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (at + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (at + 3 * PAGE) | 3;
    t[4096 + (ALIAS >> 25 & 0x7ff)] = (at + 4 * PAGE) | 3;
    *leaf(t8, VA) = desc(0, AP_RO), *leaf(t8, P) = desc(1, AP_RW), *leaf(t8, P + PAGE) = desc(1, AP_RO), *leaf(t8, ALIAS) = desc(2, AP_RW);
}

/* Each has code of its own at 64 * its number, and another copy (its own sites) at 1024 on, for the other page. */
static const struct { const char *name; uint32_t code[3]; int loads, stores; } kinds[] = {
    {"a store", {0xf8226825}, 0, 1},                              /* str x5, [x1, x2] */
    {"a pair's load", {0xa9400c24}, 1, 0},                        /* ldp x4, x3, [x1] */
    {"a pair's store", {0xa9001825}, 0, 1},                       /* stp x5, x6, [x1] */
    {"a group of loads", {0xf9400024, 0xf9400423}, 1, 0},         /* ldr x4, [x1]; ldr x3, [x1, #8] */
    {"a group with a store", {0xf9400424, 0xf9000025}, 0, 1},     /* ldr x4, [x1, #8]; str x5, [x1] */
};
#define KINDS (int)(sizeof kinds / sizeof *kinds)

static uint64_t word(uint32_t page) { uint64_t v; memcpy(&v, ram + page * PAGE + 64, 8); return v; }
static uint32_t run(HvCpu *c, uint64_t pc, uint64_t base, uint64_t value) {
    c->el = 0, c->daif = 0, c->spsel = 0, c->pc = pc, c->x[1] = base, c->x[2] = 0, c->x[3] = c->x[4] = 0, c->x[5] = value, c->x[6] = 1;
    set_base(c, base);
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(c->esr_el1 >> 26);
}
static uint32_t go(int kind, int other, uint64_t va, uint64_t value) { return run(&cpu, VA + 64u * (uint32_t)kind + (other ? 1024 : 0), va + 64, value); }

static void cpu_open(HvCpu *c, uint32_t index) {
    hv_cpu_reset_index(c, &m, index);
    c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff, c->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32, c->vbar_el1 = VEC, c->ttbr0_el1 = PT;
    c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
}
static void fresh(void) {
    tables(pt, PT), tables(pt2, PT2);
    for (uint32_t p = 1; p < 8; p++) for (uint32_t o = 0; o < PAGE; o += 8) { uint64_t v = 0x1000000ull * p + 7; memcpy(ram + p * PAGE + o, &v, 8); }
    cpu.ttbr0_el1 = PT;
    hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 5 * PAGE), pt2 = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    if (getenv("SITES_BASE")) base_reg = atoi(getenv("SITES_BASE"));
    if (!stack_base()) hv_knob[HV_K_SITESTACK] &= ~HV_SITE_STACK_ONLY; /* about sites these loads and stores have */
    if (hv_knob[HV_K_HOT] > 0) hv_knob[HV_K_HOT] = -1; /* this is about what only hot code has: all of it at once */
    hv_knob[HV_K_SITES] = 2, hv_knob[HV_K_GSITES] = 15, hv_knob[HV_K_GROUPS] = 1, hv_knob[HV_K_REGIONS] = 64;
    if (getenv("GSITES_PLAIN")) hv_knob[HV_K_GSITES] = 15 | HV_GSITES_PLAIN, hv_knob[HV_K_REGIONS] = 0; /* groups outside regions */
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0), hv_machine_add_ram(&m, PT2, 5 * PAGE, pt2, 0), hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint32_t *c = (uint32_t *)(void *)ram;
    for (int k = 0; k < KINDS; k++) for (int o = 0; o < 2; o++) {
        uint32_t *at = c + 16 * k + 256 * o, i = 0;
        for (; i < 3 && kinds[k].code[i]; i++) at[i] = rebase(kinds[k].code[i]);
        at[i] = 0xd4000001; /* svc #0 */
    }
    cpu_open(&cpu, 0), cpu_open(&cpu2, 1);
    m.stop_pc = VEC + 0x400;
    static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_va", "hv_tlb_flush_va_page", "hv_tlb_flush_user", "hv_tlb_flush_user_range",
                                      "a remote drop of the page", "a remote drop of a range", "hv_tlb_switch_user", "TLBI VAE1", "TLBI RVAE1", "TLBI ASIDE1", "TLBI VMALLE1"};
    enum { MOVED, GONE, READONLY };
    for (int kind = 0; kind < KINDS; kind++)
    for (int exact = 0; exact < 2; exact++) for (int reval = 0; reval < 2; reval++) for (int k = 0; k < 13; k++) for (int loose = 0; loose < 2; loose++) for (int now = MOVED; now <= READONLY; now++) {
        int n = kind << 8 | exact << 4 | reval << 3 | loose << 2 | now;
        hv_knob[HV_K_TLBIEXACT] = exact, hv_knob[HV_K_REVAL] = reval;
        fresh();
        for (int i = 0; i < 3; i++) {
            check(go(kind, 0, P, 100) == 0x15, "the access", kinds[kind].name, n);
            check(kinds[kind].stores ? word(1) == 100 : cpu.x[4] == 0x1000007, "what it does", kinds[kind].name, n);
        }
        check(cpu.sites_used, "it remembers its page", kinds[kind].name, n);
        if (loose) {
            check(go(kind, 1, ALIAS, 50) == 0x15 && cpu.sites_used && cpu.sites_loose, "another page in the slot", kinds[kind].name, n);
            uint64_t *t = leaf(pt, P), was = *t; /* no TLBI: it goes on with the page it remembers */
            *t = desc(5, AP_RW);
            check(go(kind, 0, P, 101) == 0x15 && (kinds[kind].stores ? word(1) == 101 && word(5) == 0x5000007 : cpu.x[4] == 0x1000007), "a page remembered beyond its entry", kinds[kind].name, n);
            *t = was;
        }
        *leaf(k == 8 ? pt2 : pt, P) = now == GONE ? 0 : now == READONLY ? desc(1, AP_RO) : desc(3, AP_RW);
        int wait = 0;
        cpu.el = 1;
        switch (k) {
        case 0: hv_tlb_flush(&cpu); break;
        case 1: hv_tlb_flush_all(&cpu); break;
        case 2: hv_tlb_flush_va(&cpu, P); break;
        case 3: hv_tlb_flush_va_page(&cpu, P, 0); break;
        case 4: hv_tlb_flush_user(&cpu); break;
        case 5: hv_tlb_flush_user_range(&cpu, P - PAGE, 2 * PAGE); break;
        case 6: case 7: /* as another CPU's TLBI does it (hv_sysreg_sys) */
            check((k == 6 ? hv_tlbi_drop_remote_va(&cpu, P, 0, &wait) : hv_tlbi_drop_remote_range(&cpu, P - PAGE, 2, 0, &wait)) == 1, kinds[kind].name, how[k], n);
            check((wait & HV_DROP_WAIT) && (wait & HV_DROP_SITES), "a remote drop finds that it must wait", how[k], n);
            hv_cpu_post(&cpu, wait & HV_DROP_SITES ? HV_REQ_SITES : 0);
            hv_tlbi_drop_over(&cpu, wait);
            break;
        case 8: {
            uint64_t to = PT2 | 1ull << 48;
            cpu.ttbr0_el1 = to;
            hv_tlb_switch_user(&cpu, PT, to), hv_ijc_switch(&cpu);
            break;
        }
        case 9: hv_tlbi_apply(&cpu, 0, 8, 7, 1, P >> 12); break;
        case 10: hv_tlbi_apply(&cpu, 0, 8, 6, 1, P >> 14 | 2ull << 46); break;
        case 11: hv_tlbi_apply(&cpu, 0, 8, 7, 2, 0); break;
        case 12: hv_tlbi_apply(&cpu, 0, 8, 7, 0, 0); break;
        }
        uint64_t before = word(1);
        uint32_t ec = go(kind, 0, P, 102);
        int faults = now == GONE || (now == READONLY && kinds[kind].stores);
        check(ec == (faults ? 0x24u : 0x15u), kinds[kind].name, how[k], n);
        if (kinds[kind].stores) check(word(1) == before && word(3) == (now == MOVED ? 102 : 0x3000007), "where the store went", how[k], n);
        else if (!faults) check(cpu.x[4] == (now == MOVED ? 0x3000007 : 0x1000007), "what the load returns", how[k], n);
    }
    hv_knob[HV_K_TLBIEXACT] = hv_knob[HV_K_REVAL] = 0;
    /* A page becomes code (no page table changes, no TLBI): a store that remembers it must be noticed, whichever CPU translates the
       code, and with its entry gone from the TLB too. The code at the page's word 16 is movz x3, #n; svc. */
    for (int kind = 0; kind < KINDS; kind++) if (kinds[kind].stores)
        for (int loose = 0; loose < 2; loose++) for (int who = 0; who < 2; who++) for (int again = 0; again < 3; again++) {
            int n = kind << 8 | loose << 2 | who << 1 | again;
            HvCpu *by = who ? &cpu2 : &cpu;
            if (!again) {
                fresh(), hv_flush_blocks(&m);
                hv_tlb_flush(&cpu2);
            }
            uint64_t v = 0xd4000001d2800003ull | (uint64_t)(7 + again) << 5, w = 0xd4000001d2800003ull | (uint64_t)(70 + again) << 5;
            for (int i = 0; i < 3; i++) check(go(kind, 0, P, v) == 0x15 && word(1) == v, "the store", "code", n);
            if (loose) check(go(kind, 1, ALIAS, 50) == 0x15, "another page in the slot", "code", n);
            check(run(by, P + PAGE + 64, 0, 0) == 0x15 && by->x[3] == 7u + (unsigned)again, "the code there", kinds[kind].name, n);
            check(go(kind, 0, P, w) == 0x15 && word(1) == w, "the store to code", kinds[kind].name, n);
            check(run(by, P + PAGE + 64, 0, 0) == 0x15 && by->x[3] == 70u + (unsigned)again, "the code after the store", kinds[kind].name, n);
        }
    /* The page's ends: neighbours in address that are not neighbours in memory. */
    fresh();
    *leaf(pt, P - PAGE) = desc(6, AP_RW), *leaf(pt, P + PAGE) = desc(4, AP_RW);
    hv_tlb_flush(&cpu);
    for (int kind = 0; kind < KINDS; kind++) for (int d = -24; d <= 8; d++) for (int end = 0; end < 2; end++) {
        uint64_t at = P + (end ? PAGE : 0) + (uint64_t)(int64_t)d;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) go(kind, 0, P, 1); /* remembers P */
            for (uint32_t b = 0; b < 16; b++) ram[(at + b < P ? 6 : at + b < P + PAGE ? 1 : 4) * PAGE + ((at + b) & (PAGE - 1))] = (uint8_t)(b + 1);
            check(go(kind, 0, at - 64, 0xf1f2f3f4f5f6f7f8ull) == 0x15, "at a page's end", kinds[kind].name, d);
            uint64_t x4 = 0, want = kind == 4 ? 0x100f0e0d0c0b0a09ull : 0x0807060504030201ull;
            for (uint32_t b = 0; b < 8; b++) x4 |= (uint64_t)ram[(at + b < P ? 6 : at + b < P + PAGE ? 1 : 4) * PAGE + ((at + b) & (PAGE - 1))] << 8 * b;
            if (kinds[kind].stores) check(x4 == 0xf1f2f3f4f5f6f7f8ull, "what a store at a page's end writes", kinds[kind].name, d);
            if (kinds[kind].loads || kind == 4) check(cpu.x[4] == want, "what a load at a page's end returns", kinds[kind].name, d);
        }
    }
    /* One that reads and one that writes, given their entries at the same turn: what the reading one found, in a page that may only be
       read or that has code in it, is no leave for the other to write there. */
    for (int r = 0; r < KINDS; r++) for (int w = 0; w < KINDS; w++) if (!kinds[r].stores && kinds[w].stores) for (int code = 0; code < 2; code++) {
        int n = r << 8 | w << 4 | code;
        uint64_t v = 0xd4000001d2800003ull | 7u << 5, to = 0xd4000001d2800003ull | 70u << 5; /* movz x3, #n; svc */
        fresh(), hv_flush_blocks(&m);
        m.next_site[0] = m.next_site[1] = 0;
        go(r, 0, P, 1), go(w, 1, ALIAS, 1);
        memcpy(ram + PAGE + 64, &v, 8);
        *leaf(pt, P) = desc(1, code ? AP_RW : AP_RO), hv_tlb_flush(&cpu);
        if (code) check(run(&cpu, P + PAGE + 64, 0, 0) == 0x15 && cpu.x[3] == 7, "the code there", kinds[w].name, n);
        for (int i = 0; i < 3; i++) go(r, 0, P, 1);
        uint32_t ec = go(w, 1, P, to);
        if (code) check(ec == 0x15 && word(1) == to && run(&cpu, P + PAGE + 64, 0, 0) == 0x15 && cpu.x[3] == 70, "a store to code that a load remembers", kinds[w].name, n);
        else check(ec == 0x24 && word(1) == v, "a store to a read-only page that a load remembers", kinds[w].name, n);
    }
    /* And at any turn: no entry is ever used by both. */
    static uint8_t used[HV_SITES];
    for (uint32_t turn = 0; turn < 2 * HV_SITES; turn += 11) for (int kind = 0; kind < KINDS; kind++) {
        if (!kind) fresh(), hv_flush_blocks(&m), m.next_site[0] = m.next_site[1] = m.next_ssite[0] = m.next_ssite[1] = turn;
        hv_tlb_flush(&cpu);
        for (int i = 0; i < 3; i++) go(kind, 0, P, 1);
        for (uint32_t i = 0; i < HV_SITES; i++) if (cpu.sites[i].page != HV_TLB_INVALID) used[i] |= kinds[kind].stores ? 2 : 1;
    }
    int reads = 0, writes = 0, both = 0;
    for (uint32_t i = 0; i < HV_SITES; i++) reads += used[i] == 1, writes += used[i] == 2, both += used[i] == 3;
    int least = stack_base() ? 50 : 200, outside = 0; /* HV_SITE_STACK: 128 and 64 of them, the last of each part, and only those */
    for (uint32_t i = 0; i < HV_SITES; i++)
        if (used[i] && hv_knob[HV_K_SITESTACK] && !hv_knob[HV_K_HOT])
            outside += stack_base() != (i < HV_SITES_READ ? i >= HV_SITES_READ - HV_SITES_STACK_READ : i >= HV_SITES - HV_SITES_STACK_WRITE);
    check(!outside, "the stack's sites in their part, and the others not", "any", outside);
    check(!both && reads > least && writes > least, "entries that both a load and a store use", "any", both);
    printf("group, store and pair sites: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
