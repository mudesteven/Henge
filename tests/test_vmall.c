// A TLBI VMALLE1 asks that no translation read before it be used after it. A cached branch target is one: after the TLBI,
// a branch to a page remapped without a TLBI of its own must run the page's new code, whichever process or half it is in
// and whatever HV_VMALL_KEEP keeps. Each case caches a target (an indirect call to another page, run until it hits),
// remaps the page under it, sends the TLBI the way xnu's process switch does or otherwise, and calls it again.
//
// HV_VMALL_KEEP=3 and 4 bring a page's targets of before back after its first miss: each must be of the page's mapping
// and code now, so the same cases run with a second target in the page (case 9), and one whose code changed.
//
// With HV_VMALL_KEEP=2 another process's targets stay unchecked (xnu sends a TLBI for a process at its own switch when
// something of it may be stale), so the cases where a process not running at the TLBI, nor the first one after it, finds
// its page remapped without a TLBI are left out there; with a TLBI naming it they are not.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PAGE 16384ull
#define PT 0x80000000ull  /* the tables, one page each (below) */
#define RAM 0x90000000ull /* page 0: the caller, 1..7: callees that say their number in x4 */
#define VA 0x40000000ull  /* user: the caller at VA, the callee at VA + PAGE */
#define KVA 0xffffff8040000000ull
#define VEC 0x600000000ull
#define NG (1u << 11)

enum { ROOT_A, ROOT_B, ROOT_EMPTY, L1_A, L2_A, L3_A, L1_B, L2_B, L3_B, ROOT_K, L1_K, L2_K, L3_K, NPT };
enum { SPACE_A, SPACE_B, SPACE_EMPTY };

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static int failures, checks;
static const char *mode_name;

static uint64_t *table(int t) { return (uint64_t *)(void *)(pt + t * PAGE); }
static uint64_t pa_of(int t) { return PT + t * PAGE; }
static void check(int ok, const char *what) {
    checks++;
    if (!ok) printf("  FAIL (HV_VMALL_KEEP=%s) %s\n", mode_name, what), failures++;
}
static uint64_t user_desc(uint32_t page) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 3u << 6 | NG; }
static uint64_t kernel_desc(uint32_t page) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 2u << 6; }
static uint64_t *leaf(int l3, uint64_t va) { return table(l3) + (va >> 14 & 0x7ff); }
static void map_tables(int root, int l1, int l2, int l3, uint64_t va) {
    table(root)[va >> 47 & 1] = pa_of(l1) | 3;
    table(l1)[va >> 36 & 0x7ff] = pa_of(l2) | 3;
    table(l2)[va >> 25 & 0x7ff] = pa_of(l3) | 3;
}
static uint64_t ttbr0(int s) { return s == SPACE_A ? pa_of(ROOT_A) | 1ull << 48 : s == SPACE_B ? pa_of(ROOT_B) | 2ull << 48 : pa_of(ROOT_EMPTY); }

/* A process switch, as the MSR to TTBR0_EL1 does it. */
static void enter(int s) {
    uint64_t old = cpu.ttbr0_el1;
    cpu.ttbr0_el1 = ttbr0(s);
    hv_tlb_switch_user(&cpu, old, cpu.ttbr0_el1), hv_ijc_switch(&cpu);
}
/* TLBIs from EL1, as hv_sysreg_sys does them on this CPU. */
static void tlbi(uint32_t crm, uint32_t op2, uint64_t xt) {
    uint32_t el = cpu.el;
    cpu.el = 1;
    hv_tlbi_apply(&cpu, 0, 8, crm, op2, xt);
    cpu.el = el;
}
static void vmalle1(void) { tlbi(7, 0, 0); }

/* The caller at EL0 (or EL1 at KVA) calls to: x4 is the number of the page it called, 0 if that faulted. */
static uint64_t call_to(int kernel, uint64_t to) {
    uint64_t at = kernel ? KVA : VA;
    cpu.el = kernel ? 1 : 0, cpu.daif = 0, cpu.spsel = kernel, cpu.pc = at, cpu.x[2] = to, cpu.x[4] = 0;
    int r = hv_run(&cpu);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return cpu.esr_el1 >> 26 == 0x15 ? cpu.x[4] : 0;
}
static uint64_t call(int kernel) { return call_to(kernel, (kernel ? KVA : VA) + PAGE); }
static uint64_t call2(int kernel) { return call_to(kernel, (kernel ? KVA : VA) + PAGE + 0x100); } /* the page's second callee: 16 + its number */
/* Is to in this CPU's branch cache now, under the salt of the half (flags: the caller's block's)? */
static int cached(uint64_t to, uint32_t flags) {
    uint64_t tag = to ^ cpu.ijc_salt[flags & 1];
    const uint64_t *e = cpu.pc_state->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
    return e[0] == tag || e[2] == tag;
}
/* Called until it is sure to be a cached target. */
static void warm(int kernel, uint64_t want, const char *what) {
    for (int i = 0; i < 4; i++) check(call(kernel) == want, what);
}

static void reset(void) {
    *leaf(L3_A, VA + PAGE) = user_desc(1);
    *leaf(L3_B, VA + PAGE) = user_desc(3);
    *leaf(L3_K, KVA + PAGE) = kernel_desc(5);
    cpu.ttbr0_el1 = ttbr0(SPACE_A);
    hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
}

static void cases(int mode) {
    static char name[8];
    snprintf(name, sizeof name, "%d", mode);
    mode_name = name;
    hv_knob[HV_K_VMALLKEEP] = mode;
    char what[160];
#define WHAT(...) (snprintf(what, sizeof what, __VA_ARGS__), what)

    /* 1. The running process's own page. */
    for (int k = 0; k < 2; k++) {
        reset();
        warm(0, 1, "own page, before");
        *leaf(L3_A, VA + PAGE) = k ? 0 : user_desc(2);
        vmalle1();
        check(call(0) == (k ? 0 : 2), WHAT("own page %s, after VMALLE1", k ? "unmapped" : "remapped"));
    }

    /* 2. A switch, then the TLBI: both processes' pages remapped before it. */
    reset();
    warm(0, 1, "A, before");
    enter(SPACE_B);
    warm(0, 3, "B, before");
    *leaf(L3_A, VA + PAGE) = user_desc(2), *leaf(L3_B, VA + PAGE) = user_desc(4);
    vmalle1();
    check(call(0) == 4, "B, remapped before the VMALLE1 just after a switch to it");
    enter(SPACE_A);
    check(call(0) == 2, "A, remapped before the VMALLE1 just after a switch away from it");

    /* 3. xnu's order between shared regions: TTBR0 to an empty table (ASID 0), the TLBI, then the next process (with
       via, by way of the empty table again first, as a switch to a kernel thread would). */
    for (int kv = 0; kv < 4; kv++) {
        int k = kv & 1, via = kv >> 1;
        reset();
        warm(0, 1, "A, before");
        enter(SPACE_B);
        warm(0, 3, "B, before");
        enter(SPACE_EMPTY);
        *leaf(L3_A, VA + PAGE) = user_desc(2), *leaf(L3_B, VA + PAGE) = user_desc(4);
        vmalle1();
        if (via) enter(SPACE_EMPTY);
        enter(k ? SPACE_A : SPACE_B);
        check(call(0) == (k ? 2 : 4), WHAT("%s, the first process after an empty TTBR0 and a VMALLE1%s", k ? "A" : "B", via ? ", by way of it again" : ""));
        /* The other one, at a later switch. xnu would have sent a TLBI naming it if its page had changed: so does the
           second round, for HV_VMALL_KEEP=2. */
        for (int named = 0; named < 2; named++) {
            if (!named && mode == 2) continue;
            int other = k ? SPACE_B : SPACE_A;
            if (named) {
                enter(other);
                *leaf(other == SPACE_A ? L3_A : L3_B, VA + PAGE) = user_desc(other == SPACE_A ? 6 : 7);
                tlbi(7, 1, (VA + PAGE) >> 12 | (uint64_t)(other == SPACE_A ? 1 : 2) << 48); /* VAE1, its ASID */
                enter(k ? SPACE_A : SPACE_B);
            }
            enter(SPACE_EMPTY);
            enter(other);
            uint64_t want = named ? (other == SPACE_A ? 6 : 7) : (other == SPACE_A ? 2 : 4);
            check(call(0) == want, WHAT("%s, a later process after the VMALLE1%s", other == SPACE_A ? "A" : "B", named ? ", its page remapped with a TLBI by VA" : ""));
        }
    }

    /* 4. A process that does not run until two switches after the TLBI, remapped after it (no TLB may hold its
       page then, so no TLBI is owed). */
    if (mode != 2) {
        reset();
        warm(0, 1, "A, before");
        enter(SPACE_B);
        warm(0, 3, "B, before");
        enter(SPACE_EMPTY);
        vmalle1();
        enter(SPACE_B);
        check(call(0) == 3, "B, kept");
        *leaf(L3_A, VA + PAGE) = user_desc(2);
        enter(SPACE_EMPTY);
        enter(SPACE_A);
        check(call(0) == 2, "A, remapped after the VMALLE1 while it was not running");
    }

    /* 5. The kernel's page, alone or right after a switch; the kernel's targets after a TLBI that keeps them, and a
       mapping that stays as it was. */
    for (int k = 0; k < 3; k++) {
        reset();
        warm(1, 5, "kernel, before");
        if (k == 1) enter(SPACE_B);
        if (k < 2) *leaf(L3_K, KVA + PAGE) = kernel_desc(6);
        vmalle1();
        check(call(1) == (k < 2 ? 6 : 5), WHAT("kernel page %s, after VMALLE1%s", k < 2 ? "remapped" : "as it was", k == 1 ? " just after a switch" : ""));
        if (k < 2) {
            *leaf(L3_K, KVA + PAGE) = 0;
            vmalle1();
            check(call(1) == 0, "kernel page unmapped, after VMALLE1");
        }
    }

    /* 6. A TLBI by VA after a fill of another page took the hint slot of the target's page (ijc_clear_page reads it): the
       slot of a live id's page is never given away. */
    {
        reset();
        warm(0, 1, "A, before");
        uint64_t salt = cpu.ijc_salt[0], page2 = 0;
        uint32_t want_slot = (uint32_t)(((((VA + PAGE) ^ salt) | 1) * 0x9e3779b97f4a7c15ull) >> 52);
        /* The 32 MB after VA's share its last-level table, so there are pages enough to choose from. */
        for (uint64_t p = VA + 2 * PAGE; p < VA + (16ull << 25) && !page2; p += PAGE)
            if ((p >> 14 & 0x7ff) > 1 && (uint32_t)((((p ^ salt) | 1) * 0x9e3779b97f4a7c15ull) >> 52) == want_slot) page2 = p;
        check(page2 != 0, "a page with the same hint slot");
        if (page2) {
            *leaf(L3_A, page2) = user_desc(7);
            hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
            warm(0, 1, "A, before, again");
            for (int i = 0; i < 3; i++) check(call_to(0, page2) == 7, "the page with the same hint slot");
            *leaf(L3_A, VA + PAGE) = user_desc(2);
            tlbi(7, 1, (VA + PAGE) >> 12 | 1ull << 48); /* VAE1, A's ASID */
            check(call(0) == 2, "remapped with a TLBI by VA, its hint slot shared");
            *leaf(L3_A, page2) = 0;
        }
    }

    /* 7. Many ids given out with no reset of the user half in between (a process dropped at each switch after a VMALLE1):
       a code change still drops the targets of every process that has one in the page. */
    {
        reset();
        uint64_t c3 = pa_of(ROOT_B) | 3ull << 48; /* a third process, B's tables */
        warm(0, 1, "A, before");
        for (int i = 0; i < 700; i++) {
            vmalle1();
            enter(SPACE_B);
            uint64_t old = cpu.ttbr0_el1;
            cpu.ttbr0_el1 = c3, hv_tlb_switch_user(&cpu, old, c3), hv_ijc_switch(&cpu);
            enter(SPACE_A);
        }
        warm(0, 1, "A, after many ids");
        enter(SPACE_B);
        uint32_t *w = (uint32_t *)(void *)(ram + PAGE);
        w[0] = 0xd2800004 | 9u << 5; /* mov x4, #9 */
        hv_invalidate_code(&m, RAM + PAGE);
        enter(SPACE_A);
        check(call(0) == 9, "A, its called page's code changed, after many ids");
        w[0] = 0xd2800004 | 1u << 5;
        hv_invalidate_code(&m, RAM + PAGE);
        check(call(0) == 1, "A, its called page's code changed back");
    }

    /* 9. Two targets in the page, of a process that does not run at the TLBI (k & 1: the kernel's, which always runs), the
       page remapped or unmapped before it without a TLBI of its own: after the TLBI, neither may be of the old page, whichever
       is called first. The cases HV_VMALL_KEEP=2 is not for are left out there. */
    for (int k = 0; k < 8; k++) {
        int kernel = k & 1, gone = k >> 1 & 1, second = k >> 2;
        if (mode == 2 && !kernel) continue;
        reset();
        warm(kernel, kernel ? 5 : 1, "before, the first");
        for (int i = 0; i < 3; i++) check(call2(kernel) == (kernel ? 21 : 17), "before, the second");
        if (!kernel) enter(SPACE_B);
        uint64_t *l = kernel ? leaf(L3_K, KVA + PAGE) : leaf(L3_A, VA + PAGE);
        *l = gone ? 0 : kernel ? kernel_desc(6) : user_desc(2);
        vmalle1();
        if (!kernel) {
            check(call(0) == 3, "B, after");
            enter(SPACE_EMPTY), enter(SPACE_B), enter(SPACE_EMPTY), enter(SPACE_A);
        }
        uint64_t want = gone ? 0 : kernel ? 6 : 2;
        for (int i = 0; i < 2; i++) {
            if ((i == 0) == !second) check(call(kernel) == want, WHAT("%s page %s before a VMALLE1%s, its first target", kernel ? "kernel" : "A's", gone ? "unmapped" : "remapped", kernel ? "" : " while it did not run"));
            else check(call2(kernel) == (gone ? 0 : want + 16), WHAT("%s page %s before a VMALLE1%s, its second target", kernel ? "kernel" : "A's", gone ? "unmapped" : "remapped", kernel ? "" : " while it did not run"));
        }
    }

    /* 10. With HV_VMALL_KEEP=3 and 4 the second target is back after the first one's miss; one whose code changed meanwhile is
       its new code. */
    for (int kernel = 0; kernel < 2; kernel++) {
        uint32_t flags = kernel ? HV_BLOCK_EL1 | HV_BLOCK_SPX : 0;
        uint64_t at2 = (kernel ? KVA : VA) + PAGE + 0x100;
        reset();
        warm(kernel, kernel ? 5 : 1, "before, the first");
        for (int i = 0; i < 3; i++) check(call2(kernel) == (kernel ? 21 : 17), "before, the second");
        if (!kernel) enter(SPACE_B);
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu); /* the TLBI of everything as it was (HV_VMALL_KEEP=0) */
        if (!kernel) enter(SPACE_A);
        check(!cached(at2, flags), "the second target, gone with the reset");
        check(call(kernel) == (kernel ? 5 : 1), "the first target, after the reset");
        if (mode >= 3) check(cached(at2, flags), WHAT("%s: the second target, back after the first one's miss", kernel ? "kernel" : "user"));
        check(call2(kernel) == (kernel ? 21 : 17), "the second target, after the reset");
        uint32_t *w = (uint32_t *)(void *)(ram + (kernel ? 5 : 1) * PAGE + 0x100);
        uint32_t was = w[0];
        w[0] = 0xd2800004 | 99u << 5; /* mov x4, #99 */
        hv_invalidate_code(&m, RAM + (kernel ? 5 : 1) * PAGE + 0x100);
        vmalle1();
        check(call(kernel) == (kernel ? 5 : 1), "the first target, after a code change and a VMALLE1");
        check(call2(kernel) == 99, "the second target, its code changed before a VMALLE1");
        w[0] = was;
        hv_invalidate_code(&m, RAM + (kernel ? 5 : 1) * PAGE + 0x100);
        check(call2(kernel) == (kernel ? 21 : 17), "the second target, its code changed back");
    }

    /* 11. A user page as it was is still called, through the cache or not. */
    reset();
    warm(0, 1, "A, before");
    vmalle1();
    warm(0, 1, "A, mapping as it was, after VMALLE1");
#undef WHAT
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, NPT * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    memset(pt, 0, NPT * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, NPT * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    m.chain = 1;
    uint32_t *c = (uint32_t *)(void *)ram;
    c[0] = 0xd63f0040; /* blr x2 */
    c[1] = 0xd4000001; /* svc #0 */
    for (uint32_t p = 1; p < 8; p++) {
        uint32_t *w = (uint32_t *)(void *)(ram + p * PAGE);
        w[0] = 0xd2800004 | p << 5; /* mov x4, #p */
        w[1] = 0xd65f03c0;          /* ret */
        w[64] = 0xd2800004 | (p + 16) << 5; /* at 0x100: mov x4, #16 + p */
        w[65] = 0xd65f03c0;
    }
    map_tables(ROOT_A, L1_A, L2_A, L3_A, VA);
    map_tables(ROOT_B, L1_B, L2_B, L3_B, VA);
    map_tables(ROOT_K, L1_K, L2_K, L3_K, KVA);
    for (uint64_t c = 1; c < 16; c++) table(L2_A)[(VA >> 25 & 0x7ff) + c] = pa_of(L3_A) | 3;
    *leaf(L3_A, VA) = user_desc(0), *leaf(L3_B, VA) = user_desc(0);
    *leaf(L3_K, KVA) = kernel_desc(0);
    hv_cpu_reset(&cpu, &m);
    /* 16 KB granules, 48-bit VAs both halves, 16-bit ASIDs in TTBR0. */
    cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32 | 1ull << 36;
    cpu.ttbr1_el1 = pa_of(ROOT_K), cpu.vbar_el1 = VEC;
    cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    m.stop_pc = VEC + 0x400, m.stop_pc2 = VEC + 0x200; /* an SVC or abort from EL0; from EL1 */
    int start = hv_knob[HV_K_VMALLKEEP];
    for (int mode = 0; mode < 5; mode++) cases(mode);
    hv_knob[HV_K_VMALLKEEP] = start;
    printf("VMALLE1 and cached branch targets: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
