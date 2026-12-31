// HV_SITES: a user load remembers the page it last found its address in. Whatever takes the page away, changes it or puts
// another in its place must make it forget: here the page tables change under a load that remembers a page, by every way a
// TLB entry goes, with the page's TLB entry still there and with another page's in its slot.
#include <mach/mach_time.h>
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
#define VA 0x40000000ull /* page 0: code, 2: the page */
#define ALIAS (VA + (1ull << 28) + 2 * PAGE) /* another page of its TLB slot */
#define VEC 0x600000000ull
#define AP_RW (1u << 6)

static HvMachine m;
static HvCpu cpu;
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

static void check(int ok, const char *what, int n) {
    checks++;
    if (!ok) printf("  FAIL %s (%d)\n", what, n), failures++;
}
static uint64_t desc(uint32_t page) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | AP_RW; }
static uint64_t *leaf(uint8_t *t, uint64_t va) { return (uint64_t *)(void *)t + 6144 + (va >> 14 & 0x7ff) + ((va >> 25 & 0x7ff) == (VA >> 25 & 0x7ff) ? 0 : 2048); }

static void tables(uint8_t *t8, uint64_t at) { /* root, two levels, the last level for VA's 32 MB and for ALIAS's */
    uint64_t *t = (uint64_t *)(void *)t8;
    memset(t, 0, 5 * PAGE);
    t[VA >> 47] = (at + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (at + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (at + 3 * PAGE) | 3;
    t[4096 + (ALIAS >> 25 & 0x7ff)] = (at + 4 * PAGE) | 3;
    *leaf(t8, VA) = desc(0), *leaf(t8, VA + 2 * PAGE) = desc(1), *leaf(t8, ALIAS) = desc(2);
}

/* The loads at entry `at`, from base + off; returns the exception's class. */
static uint32_t go(uint32_t at, uint64_t base, uint64_t off) {
    cpu.el = 0, cpu.daif = 0, cpu.spsel = 0, cpu.pc = VA + at, cpu.x[1] = base, cpu.x[2] = off, cpu.x[3] = cpu.x[4] = 0;
    set_base(&cpu, base);
    int r = hv_run(&cpu);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(cpu.esr_el1 >> 26);
}
static uint64_t word(uint32_t page, uint32_t off) { return 0x1000000ull * (page + 1) + off; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 5 * PAGE), pt2 = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    if (getenv("SITES_BASE")) base_reg = atoi(getenv("SITES_BASE"));
    if (!stack_base()) hv_knob[HV_K_SITESTACK] &= ~HV_SITE_STACK_ONLY; /* about sites these loads and stores have */
    if (hv_knob[HV_K_HOT] > 0) hv_knob[HV_K_HOT] = -1; /* this is about what only hot code has: all of it at once */
    hv_knob[HV_K_SITES] = 2;
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0), hv_machine_add_ram(&m, PT2, 5 * PAGE, pt2, 0), hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    for (uint32_t p = 1; p < 8; p++) for (uint32_t o = 0; o < PAGE; o += 8) { uint64_t v = word(p, o); memcpy(ram + p * PAGE + o, &v, 8); }
    uint32_t *c = (uint32_t *)(void *)ram;
    c[0] = rebase(0xf8626823); /* ldr x3, [x1, x2] */
    c[1] = 0xd4000001; /* svc #0 */
    c[8] = rebase(0xf9400424); /* ldr x4, [x1, #8] */
    c[9] = 0xd4000001;
    c[16] = rebase(0x3c626820 | 0x00800000); /* ldr q0, [x1, x2] */
    c[17] = 0xd4000001;
    c[24] = rebase(0x38626823); /* ldrb w3, [x1, x2] */
    c[25] = 0xd4000001;
    /* The guest's flags live across a load with a site: its check may not touch the host's (HV_SITE_ROT's once did). */
    c[40] = 0xeb02005f; /* cmp x2, x2: Z set */
    c[41] = rebase(0xf8626823); /* ldr x3, [x1, x2] */
    c[42] = 0x9a9f17e5; /* cset x5, eq */
    c[43] = 0xd4000001;
    c[48] = 0xeb02003f; /* cmp x1, x2: Z clear */
    c[49] = rebase(0xf8626823);
    c[50] = 0x9a9f17e5;
    c[51] = 0xd4000001;
    hv_cpu_reset(&cpu, &m);
    cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32, cpu.vbar_el1 = VEC;
    cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    m.stop_pc = VEC + 0x400;
    const uint64_t P = VA + 2 * PAGE;
    static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_va", "hv_tlb_flush_va_page", "hv_tlb_flush_user", "hv_tlb_flush_user_range",
                                      "a remote drop of the page", "a remote drop of a range", "hv_tlb_switch_user", "TLBI VAE1", "TLBI RVAE1", "TLBI ASIDE1", "TLBI VMALLE1"};
    for (int exact = 0; exact < 2; exact++) for (int reval = 0; reval < 2; reval++) for (int k = 0; k < 13; k++) for (int loose = 0; loose < 2; loose++) for (int gone = 0; gone < 2; gone++) {
        int n = exact << 4 | reval << 3 | loose << 1 | gone;
        hv_knob[HV_K_TLBIEXACT] = exact;
        hv_knob[HV_K_REVAL] = reval;
        tables(pt, PT), tables(pt2, PT2);
        cpu.ttbr0_el1 = PT;
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        for (int i = 0; i < 2; i++) check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64) && go(32, P, 0) == 0x15 && cpu.x[4] == word(1, 8), "the loads", n);
        check(cpu.sites_used, "the loads remember their page", n);
        if (loose) { /* the other page takes the slot, through another load; the first ones still remember theirs */
            check(go(64, ALIAS, 0) == 0x15 && cpu.sites_used && cpu.sites_loose, "another page in the slot", n);
            uint64_t *t = leaf(pt, P), was = *t;
            *t = desc(5); /* no TLBI: a load that remembers its page may go on with it, and this one does */
            check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64), "a page remembered beyond its entry", n);
            *t = was;
            /* TLBIs of pages that are not the one remembered beyond its entry leave the sites, and nobody waits for them */
            int w = 0;
            hv_tlb_flush_va(&cpu, P + PAGE), hv_tlb_flush_va(&cpu, 0xfffffe0000000000ull + 2 * PAGE); /* the second: of its slot, too */
            check(hv_tlbi_drop_remote_va(&cpu, P + 3 * PAGE, 0, &w) == 1 && !w && cpu.sites_used, "another page's TLBI", n);
        }
        uint64_t *t = leaf(k == 8 ? pt2 : pt, P);
        *t = gone ? 0 : desc(3);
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
            check((k == 6 ? hv_tlbi_drop_remote_va(&cpu, P, 0, &wait) : hv_tlbi_drop_remote_range(&cpu, P - PAGE, 2, 0, &wait)) == 1, how[k], n);
            check((wait & HV_DROP_WAIT) && (wait & HV_DROP_SITES), "a remote drop finds that it must wait", n);
            hv_cpu_post(&cpu, HV_REQ_SITES);
            hv_tlbi_drop_over(&cpu, wait);
            break;
        case 8: {
            uint64_t now = PT2 | 1ull << 48;
            cpu.ttbr0_el1 = now;
            hv_tlb_switch_user(&cpu, PT, now), hv_ijc_switch(&cpu);
            break;
        }
        case 9: hv_tlbi_apply(&cpu, 0, 8, 7, 1, P >> 12); break;
        case 10: hv_tlbi_apply(&cpu, 0, 8, 6, 1, P >> 14 | 2ull << 46); break;
        case 11: hv_tlbi_apply(&cpu, 0, 8, 7, 2, 0); break;
        case 12: hv_tlbi_apply(&cpu, 0, 8, 7, 0, 0); break;
        }
        uint32_t ec = go(0, P, 64);
        check(ec == (gone ? 0x24u : 0x15u) && (gone || cpu.x[3] == word(3, 64)), how[k], n);
        ec = go(32, P, 0);
        check(ec == (gone ? 0x24u : 0x15u) && (gone || cpu.x[4] == word(3, 8)), how[k], n);
        if (k == 8) { /* and back */
            uint64_t was = cpu.ttbr0_el1;
            cpu.ttbr0_el1 = PT;
            hv_tlb_switch_user(&cpu, was, PT), hv_ijc_switch(&cpu);
            check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64), "back in the first address space", n);
        }
    }
    /* A TLBI of everything that keeps what still holds (HV_REVAL): the code's page, now only for execution, keeps its entry
       for that; a load that remembers it must not. */
    for (int reval = 0; reval < 2; reval++) {
        tables(pt, PT);
        hv_knob[HV_K_REVAL] = reval;
        cpu.ttbr0_el1 = PT;
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        for (int i = 0; i < 2; i++) check(go(0, VA, 0) == 0x15 && (uint32_t)cpu.x[3] == c[0], "a load from the code's page", i);
        *leaf(pt, VA) &= ~(uint64_t)AP_RW;
        hv_tlb_flush_all(&cpu);
        check(go(0, VA, 0) == 0x24, "a page left only for execution", reval);
    }
    /* The page's ends: neighbours in address that are not neighbours in memory. */
    tables(pt, PT);
    hv_knob[HV_K_REVAL] = 0;
    cpu.ttbr0_el1 = PT;
    *leaf(pt, P - PAGE) = desc(6), *leaf(pt, P + PAGE) = desc(4);
    hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
    for (int size = 0; size < 3; size++) for (int d = -20; d <= 4; d++) for (int end = 0; end < 2; end++) {
        uint32_t entry = size == 0 ? 96 : size == 1 ? 0 : 64, bytes = size == 0 ? 1 : size == 1 ? 8 : 16;
        uint8_t want[16], got[16] = {0};
        uint64_t at = P + (end ? PAGE : 0) + (uint64_t)(int64_t)d;
        for (uint32_t i = 0; i < bytes; i++) { uint64_t b = at + i; want[i] = ram[(b < P ? 6 : b < P + PAGE ? 1 : 4) * PAGE + (b & (PAGE - 1))]; }
        for (int i = 0; i < 3; i++) {
            go(entry, P, 4096); /* remembers P */
            check(go(entry, at - 0x1000, 0x1000) == 0x15, "a load at a page's end", d);
            if (size == 2) memcpy(got, &cpu.v[0], 16);
            else memcpy(got, &cpu.x[3], bytes);
            check(!memcmp(got, want, bytes), "what a load at a page's end returns", d);
        }
    }
    /* Three CPUs: one has taken the page's entry out of this CPU's TLB for its TLBI, and has not got to asking for the sites (it
       stands still here). A second's TLBI of the page is left to this CPU, which finds no entry; that one is over once this CPU
       has acknowledged it, so by then the sites must be gone. from 1: the second is this CPU's own; 2: so many are posted that
       the queue runs over and all goes instead. */
    const struct { uint32_t crm, op2; uint64_t xt; const char *name; } second[] = {
        {3, 1, P >> 12, "VAE1"}, {5, 1, P >> 14 | 2ull << 46, "RVAE1"}, {5, 1, P >> 14 | 2ull << 46 | 1ull << 44 | 31ull << 39, "RVAE1, a big range"},
        {3, 0, 0, "VMALLE1"}, {7, 0, 0, "VMALLE1 just after a switch"}};
    int switch_flush = hv_knob[HV_K_SWITCHFLUSH];
    for (int from = 0; from < 3; from++) for (int k = 0; k < 5; k++) for (int reval = 0; reval < 2; reval++) {
        int n = from * 100 + reval, wait = 0;
        hv_knob[HV_K_REVAL] = reval, hv_knob[HV_K_SWITCHFLUSH] = k == 4;
        tables(pt, PT);
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        for (int i = 0; i < 2; i++) check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64), "the loads", n);
        *leaf(pt, P) = desc(3);
        check(hv_tlbi_drop_remote_va(&cpu, P, 0, &wait) == 1 && (wait & HV_DROP_SITES), "the first TLBI drops the entry", n);
        cpu.el = 1;
        if (k == 4) cpu.ttbr0_changed_at = mach_absolute_time();
        if (from == 1) hv_tlbi_apply(&cpu, 0, 8, second[k].crm, second[k].op2, second[k].xt);
        else for (int i = 0; i < (from ? 100 : 1); i++) hv_cpu_post_tlbi(&cpu, 0, 8, second[k].crm, second[k].op2, second[k].xt);
        check(go(0, P, 64) == 0x15 && cpu.x[3] == word(3, 64), second[k].name, n);
        hv_cpu_post(&cpu, HV_REQ_SITES);
        go(0, P, 64);
        hv_tlbi_drop_over(&cpu, wait);
    }
    hv_knob[HV_K_SWITCHFLUSH] = switch_flush;
    hv_knob[HV_K_REVAL] = 0;
    tables(pt, PT);
    *leaf(pt, P - PAGE) = desc(6), *leaf(pt, P + PAGE) = desc(4);
    hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
    /* An address that differs from the page remembered, or from what stands for none, in every bit but the last few: the check's
       sum must not come round to a small number. The kernel's half, or no address at all: a fault, whatever is remembered. */
    for (int size = 0; size < 3; size++) for (int none = 0; none < 2; none++) for (uint64_t d = 1; d <= 24; d++) {
        uint32_t entry = size == 0 ? 96 : size == 1 ? 0 : 64;
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        if (!none) go(entry, P, 0), go(entry, P, 0); /* remembers P */
        check(go(entry, ~(none ? HV_TLB_INVALID : P) - d + 1, 0) == 0x24, "an address with every bit the other way", (int)d);
    }
    /* A load that only ever finds its address in a page's last bytes: once the page is in the TLB no helper is needed. */
    for (int size = 0; size < 3; size++) for (int d = 1; d <= 16; d++) {
        uint32_t entry = size == 0 ? 96 : size == 1 ? 0 : 64, bytes = size == 0 ? 1 : size == 1 ? 8 : 16;
        if ((uint32_t)d < bytes) continue;
        hv_flush_blocks(&m), hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        go(entry, P + PAGE - (uint64_t)d, 0);
        uint64_t slow = m.stat_slow_mem;
        for (int i = 0; i < 3; i++) go(entry, P + PAGE - (uint64_t)d, 0);
        check(m.stat_slow_mem == slow, "helpers for a load in a page's last bytes", d);
    }
    /* HV_SITE_STAT: two loads in turn, of two pages, with an entry each and with one between them. */
    hv_knob[HV_K_SITESTAT] = 1;
    for (int shared = 0; shared < (hv_knob[HV_K_HOT] ? 1 : 2); shared++) { /* with HV_HOT no two blocks ever share one */
        hv_flush_blocks(&m), hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        /* (with HV_SITE_STACK, loads off SP or x29 go round in a part of their own) */
        uint32_t of = !hv_knob[HV_K_SITESTACK] ? HV_SITES_READ : stack_base() ? HV_SITES_STACK_READ : HV_SITES_READ - HV_SITES_STACK_READ;
        m.next_site[0] = m.next_ssite[0] = 5;
        for (int i = 0; i < 3; i++) go(0, P, 0);
        m.next_site[0] = m.next_ssite[0] = 5 + of + !shared;
        for (int i = 0; i < 3; i++) go(32, P + PAGE, 0), go(0, P, 0);
        HvSiteStat was = cpu.site_stat;
        uint64_t checked = cpu.site_checks;
        for (int i = 0; i < 10; i++) {
            check(go(0, P, 0) == 0x15 && cpu.x[3] == word(1, 0), "a counted load", shared);
            check(go(32, P + PAGE, 0) == 0x15 && cpu.x[4] == word(4, 8), "another", shared);
        }
        /* (the first of them finds its own page: it ran last) */
        check(cpu.site_stat.misses - was.misses == (shared ? 19 : 0) && cpu.site_stat.taken - was.taken == (shared ? 19 : 0) && cpu.site_stat.empty == was.empty,
              "misses counted", shared);
        check(cpu.site_checks - checked == 20, "checks counted, hits and misses", shared);
        hv_usite_drop(&cpu), was = cpu.site_stat, checked = cpu.site_checks; /* the TLB keeps the entries */
        go(0, P, 0), go(0, P, 0);
        check(cpu.site_stat.misses - was.misses == 1 && cpu.site_stat.empty - was.empty == 1 && cpu.site_stat.taken == was.taken && cpu.site_checks - checked == 2,
              "a miss at a dropped site", shared);
        hv_tlb_flush(&cpu), was = cpu.site_stat;
        go(0, P, 0), go(0, P, 0), go(0, P, 0);
        check(cpu.site_stat.misses - was.misses >= 1 && cpu.site_stat.taken == was.taken, "a miss after a drop is not another's doing", shared);
    }
    /* HV_SITE_STACK with HV_SITE_STACK_ONLY: loads off another register have none, and still load what is there. */
    if (!stack_base() && !hv_knob[HV_K_HOT]) {
        int was = hv_knob[HV_K_SITESTACK];
        hv_knob[HV_K_SITESTACK] = HV_SITE_STACK_SP | HV_SITE_STACK_FP | HV_SITE_STACK_ONLY;
        hv_flush_blocks(&m), hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        int any = 0;
        for (int i = 0; i < 3; i++) check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64), "a load without a site", i);
        for (int i = 0; i < HV_SITES; i++) any += cpu.sites[i].page != HV_TLB_INVALID;
        check(!any && !cpu.sites_used, "no site for what is not off the stack", any);
        /* HV_SITE_STACK_REGS: a load at a register offset has one (in the others' part), one at an immediate offset not */
        hv_knob[HV_K_SITESTACK] |= HV_SITE_STACK_REGS;
        hv_flush_blocks(&m), hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        for (int i = 0; i < 3; i++) check(go(32, P, 0) == 0x15 && cpu.x[4] == word(1, 8), "a load at an immediate offset", i);
        any = 0;
        for (int i = 0; i < HV_SITES; i++) any += cpu.sites[i].page != HV_TLB_INVALID;
        check(!any, "no site at an immediate offset", any);
        for (int i = 0; i < 3; i++) check(go(0, P, 64) == 0x15 && cpu.x[3] == word(1, 64), "a load at a register offset", i);
        int at = -1;
        for (int i = 0; i < HV_SITES; i++) if (cpu.sites[i].page != HV_TLB_INVALID) any++, at = i;
        check(any == 1 && at < HV_SITES_READ - HV_SITES_STACK_READ, "a site at a register offset", at);
        hv_knob[HV_K_SITESTACK] = was;
        hv_flush_blocks(&m);
    }
    tables(pt, PT);
    cpu.ttbr0_el1 = PT;
    hv_flush_blocks(&m), hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
    for (int i = 0; i < 3; i++)
        for (uint64_t off = 56; off < 66; off++) { /* aligned and not, a miss then hits */
            cpu.x[5] = 7;
            check(go(160, P, off) == 0x15 && cpu.x[5] == 1, "the flags across a load with a site (Z set)", (int)off);
            cpu.x[5] = 7;
            check(go(192, P, off) == 0x15 && cpu.x[5] == 0, "the flags across a load with a site (Z clear)", (int)off);
        }
    printf("load sites: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
