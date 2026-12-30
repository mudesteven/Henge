// HV_IJC_GLOBAL: targets in the shared region (0x180000000-0x27fffffff) from global pages are cached once per CPU, under a salt
// every process looks them up under. Two processes (ASIDs 1 and 2) each call a function in the region through BLR. Checked,
// with the knob on and off:
//   - the second process finds the first one's target cached (no fill in C), with the knob on only, and the lookup in
//     translated code is the one by piece of VA;
//   - the target's code changing, its page mapped elsewhere and a TLBI by VA (naming either ASID, or none), by range, or from
//     another CPU, reach every process;
//   - a switch between two shared regions (each process's tables map the target elsewhere) and the TLBI VMALLE1 xnu follows it
//     with: each process gets its own region's code;
//   - a page of the region that is not global: each process its own code, and its piece turned off until the next TLBI of all;
//   - a TLBI by ASID leaves the shared targets alone.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT 0x80000000ull /* per process s: root, L1, L2, the program's L3, the shared region's L3 at PT + (5s + k) pages */
#define RAM 0x90000000ull
#define PAGE 16384ull
#define VA 0x40000000ull     /* each process's program: its own page (RAM page s) */
#define T 0x1a0000100ull     /* the function in the shared region */
#define VEC 0x600000000ull
#define NG (1u << 11)
#define PAGES 8u /* 0, 1 the programs; 2..5 copies of T's page, each adding its own number */

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static int failures, checks;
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
static uint64_t *table(int s, int k) { return (uint64_t *)(void *)(pt + (5 * s + k) * PAGE); }
static uint64_t desc(uint32_t page, int global) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 3u << 6 | (global ? 0 : NG); }
static void map_t(int s, uint32_t page, int global) { table(s, 4)[T >> 14 & 0x7ff] = desc(page, global); }
static uint64_t space(int s) { return (PT + 5 * s * PAGE) | (uint64_t)(s + 1) << 48; }
static void t_adds(uint32_t page, uint32_t k) { /* add x0, x0, #k; ret */
    uint32_t *c = (uint32_t *)(void *)(ram + page * PAGE + (T & (PAGE - 1)));
    c[0] = 0x91000000u | k << 10, c[1] = 0xd65f03c0;
}

static int cur = -1;
static void enter(int s) {
    uint64_t old = cpu.ttbr0_el1;
    cpu.ttbr0_el1 = space(s);
    if (cur >= 0) hv_tlb_switch_user(&cpu, old, cpu.ttbr0_el1);
    hv_ijc_switch(&cpu);
    cur = s;
}

/* Process s runs its loop `times` times: what one call added, or 0. */
static uint64_t go(int s, uint64_t times) {
    if (cur != s) enter(s);
    cpu.el = 0, cpu.spsel = 0, cpu.daif = 0, cpu.pc = VA, cpu.x[0] = 0, cpu.x[9] = T, cpu.x[20] = times;
    int r = hv_run(&cpu);
    int ok = r == HV_EXIT_HALT && cpu.esr_el1 >> 26 == 0x15 && !cpu.x[20] && cpu.x[0] % times == 0;
    if (!ok && failures < 40) printf("  run %d, pc %llx, esr %llx, x20 %llu, x0 %llu\n", r, (unsigned long long)cpu.pc, (unsigned long long)cpu.esr_el1, (unsigned long long)cpu.x[20], (unsigned long long)cpu.x[0]);
    return ok ? cpu.x[0] / times : 0;
}

static uint64_t fills(void) { return cpu.pc_state->hot.ijc_light + cpu.pc_state->hot.ijc_fills; }

/* add x6, x28, #rsalt, lsl #12 in some block: the lookup by piece of VA */
static int rsalt_lookup(void) {
    const uint32_t want = 0x91400000u | (HV_CPU_IJC_RSALT >> 12) << 10 | 28 << 5 | 6;
    for (uint64_t i = 0; i < m.max_blocks; i++) {
        HvBlock *b = &m.blocks[i];
        if (!b->code || b->jit_gen != m.jit_gen || (b->va & HV_PAGE_OFF) != (VA & HV_PAGE_OFF)) continue;
        for (uint32_t k = 0; k < 120; k++)
            if (b->code[k] == want) return 1;
    }
    return 0;
}

static void fresh(int knob) {
    hv_knob[HV_K_IJCGLOBAL] = knob;
    memset(pt, 0, 10 * PAGE), memset(ram, 0, PAGES * PAGE);
    for (int s = 0; s < 2; s++) {
        table(s, 0)[VA >> 47] = (PT + (5 * s + 1) * PAGE) | 3;
        table(s, 1)[VA >> 36 & 0x7ff] = (PT + (5 * s + 2) * PAGE) | 3;
        table(s, 2)[VA >> 25 & 0x7ff] = (PT + (5 * s + 3) * PAGE) | 3;
        table(s, 2)[T >> 25 & 0x7ff] = (PT + (5 * s + 4) * PAGE) | 3;
        table(s, 3)[VA >> 14 & 0x7ff] = desc((uint32_t)s, 0);
        map_t(s, 2, 1);
        /* loop: blr x9; sub x20, x20, #1; cbnz x20, loop; svc #0 */
        uint32_t *c = (uint32_t *)(void *)(ram + s * PAGE);
        c[0] = 0xd63f0120, c[1] = 0xd1000694, c[2] = 0xb5ffffd4, c[3] = 0xd4000001;
    }
    for (uint32_t p = 2; p < PAGES; p++) t_adds(p, p);
    m.stop_pc = VEC + 0x400;
    hv_flush_blocks(&m);
    hv_cpu_reset_index(&cpu, &m, 0);
    cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32 | 1ull << 36, cpu.vbar_el1 = VEC;
    cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    cur = -1;
    cpu.ttbr0_el1 = space(0);
    hv_tlb_flush(&cpu);
    enter(0);
}

/* TLBI kinds for the page of T: by VA (naming an ASID, or every one), last level, by range, and from another CPU (as
   hv_sysreg_sys does it). asid: the one it names. */
static const char *const how[] = {"VAE1", "VALE1", "VAAE1", "RVAE1", "RVAE1, a big range", "VAE1 from another CPU", "RVAE1 from another CPU"};
static void tlbi(int k, uint64_t asid) {
    uint64_t va = T & ~(PAGE - 1);
    int wait = 0, r;
    asid <<= 48;
    uint32_t el = cpu.el;
    cpu.el = 1;
    switch (k) {
    case 0: hv_tlbi_apply(&cpu, 0, 8, 7, 1, va >> 12 | asid); break;
    case 1: hv_tlbi_apply(&cpu, 0, 8, 7, 5, va >> 12 | asid); break;
    case 2: hv_tlbi_apply(&cpu, 0, 8, 7, 3, va >> 12); break;
    case 3: hv_tlbi_apply(&cpu, 0, 8, 6, 1, va >> 14 | 2ull << 46 | asid); break;
    case 4: hv_tlbi_apply(&cpu, 0, 8, 6, 1, (va - 64 * PAGE) >> 14 | 2ull << 46 | 1ull << 44 | 15ull << 39 | asid); break;
    default:
        r = k == 5 ? hv_tlbi_drop_remote_va(&cpu, va, (int)(asid >> 48), &wait) : hv_tlbi_drop_remote_range(&cpu, va, 2, (int)(asid >> 48), &wait);
        if (r != 1) hv_cpu_post_tlbi(&cpu, 0, 8, k == 5 ? 3 : 2, 1, k == 5 ? va >> 12 | asid : va >> 14 | 2ull << 46 | asid);
        else if (wait) hv_cpu_post(&cpu, wait & HV_DROP_RET ? HV_REQ_RET : 0);
        if (wait & HV_DROP_SITES) hv_cpu_post(&cpu, HV_REQ_SITES);
        hv_tlbi_drop_over(&cpu, wait);
    }
    cpu.el = el;
}
static void vmalle1(void) {
    uint32_t el = cpu.el;
    cpu.el = 1;
    hv_tlbi_apply(&cpu, 0, 8, 7, 0, 0);
    cpu.el = el;
}

static void one(int knob) {
    char name[64];
    snprintf(name, sizeof name, "HV_IJC_GLOBAL=%d", knob);
    now = name;
    alarm(60);
    fresh(knob);
    /* Shared: the second process finds the target cached. */
    check(go(0, 5) == 2 && go(0, 5) == 2, "process 1", 0);
    check(rsalt_lookup() == knob, "the lookup by piece of VA in translated code, with the knob only", rsalt_lookup());
    uint64_t f = fills(), l = cpu.pc_state->hot.ijc_light, g = cpu.pc_state->hot.gfill[0] + cpu.pc_state->hot.gfill[1];
    check(go(1, 5) == 2, "process 2", 0);
    /* Its first run: its own blocks (another page at the same VA) come from the dispatcher; the shared target, made by
       process 1, needs a fill in C (hv_ijc_resolve) only without the knob. */
    uint64_t f2 = fills() - f, l2 = cpu.pc_state->hot.ijc_light - l;
    if (getenv("DBG")) printf("process 2's first run: %llu fills, %llu in C\n", (unsigned long long)f2, (unsigned long long)l2);
    check(l2 == (knob ? 0u : 1u), "the shared target filled in C in process 2's first run", (long long)l2);
    f = fills();
    check(go(1, 5) == 2 && go(0, 5) == 2 && go(1, 5) == 2, "back and forth", 0);
    check(fills() - f == 3, "fills in three more runs: their loops", (long long)(fills() - f));
    check(knob ? g > 0 : cpu.pc_state->hot.gfill[0] + cpu.pc_state->hot.gfill[1] == 0, "fills under the shared salt", (long long)g);
    check(!!cpu.ijc_gcid == knob, "a shared id with the knob only", cpu.ijc_gcid);

    /* A TLBI by ASID (process 1's) leaves the shared targets: process 2 still finds it cached. */
    if (knob) {
        go(0, 3), go(1, 3);
        uint32_t el = cpu.el;
        cpu.el = 1;
        hv_tlbi_apply(&cpu, 0, 8, 7, 2, 1ull << 48);
        cpu.el = el;
        f = cpu.pc_state->hot.ijc_light;
        check(go(1, 5) == 2, "after a TLBI by the other ASID", 0);
        check(cpu.pc_state->hot.ijc_light == f, "no fill after a TLBI by the other ASID", (long long)(cpu.pc_state->hot.ijc_light - f));
    }

    /* The target's code changes. */
    t_adds(2, 40);
    hv_invalidate_code(&m, RAM + 2 * PAGE);
    check(go(0, 5) == 40 && go(1, 5) == 40 && go(0, 3) == 40, "code changed", 0);
    t_adds(2, 2);
    hv_invalidate_code(&m, RAM + 2 * PAGE);
    check(go(1, 5) == 2 && go(0, 5) == 2, "and back", 0);

    /* Mapped elsewhere for everyone (global), one TLBI from process 1 or 2, naming either ASID: both see it. */
    uint32_t page = 2;
    for (int k = 0; k < 7; k++)
        for (int from = 0; from < 2; from++)
            for (int named = 1; named <= 3; named++) {
                int n = k << 8 | from << 4 | named;
                check(go(0, 3) == page && go(1, 3) == page, "before", n);
                page = page == 2 ? 3 : 2;
                map_t(0, page, 1), map_t(1, page, 1);
                if (cur != from) enter(from);
                tlbi(k, (uint64_t)named);
                check(go(!from, 3) == page, how[k], n);
                check(go(from, 3) == page, how[k], n | 1 << 12);
            }

    /* Two shared regions: process 2's maps the target to page 4. A switch, then a TLBI VMALLE1. */
    map_t(0, 2, 1), map_t(1, 4, 1);
    vmalle1();
    for (int i = 0; i < 4; i++) {
        check(go(0, 3) == 2, "region 1", i);
        enter(1), vmalle1();
        check(go(1, 3) == 4, "region 2", i);
        enter(0), vmalle1();
    }

    /* Not global: each process its own page, no TLBI needed between them. */
    map_t(0, 5, 0), map_t(1, 4, 0);
    vmalle1();
    for (int i = 0; i < 4; i++) check(go(0, 3) == 5 && go(1, 3) == 4, "pages that are not global", i);
    if (knob) check(cpu.ijc_gbad != 0, "its piece turned off", cpu.ijc_gbad);
    vmalle1();
    check(cpu.ijc_gbad == 0, "and on again after a TLBI of all", cpu.ijc_gbad);
    /* Back to global for both, mixed with the region turned off and on. */
    map_t(0, 3, 1), map_t(1, 3, 1);
    tlbi(2, 0);
    check(go(0, 3) == 3 && go(1, 3) == 3, "global again", 0);
    alarm(0);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    signal(SIGALRM, hung);
    pt = aligned_alloc(PAGE, 10 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    if (hv_machine_init(&m, 64ull << 20)) return 1;
    hv_machine_add_ram(&m, PT, 10 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);
    m.chain = 1;
    m.stats_interval = 3600; /* counts fills (no line is due in a run this short) */
    for (int knob = 0; knob < 2; knob++) one(knob);
    printf("ijc global: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
