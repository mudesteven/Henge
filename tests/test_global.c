// A TLBI by VA or range that names one ASID drops a global page's translation whatever the ASID is (macOS names a dead
// process's for the shared region, which every process maps). So nothing another process keeps for the page may outlive it:
// its TLB entries put aside at a switch, its cached branch targets, or those of the one running. A page that is not global
// stays for the others.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT 0x80000000ull /* root 0, two levels, the last level; root 1 with the same tables */
#define RAM 0x90000000ull
#define PAGE 16384ull
#define VA 0x40000000ull /* page 0: code, 2: data, 3: code it calls */
#define VEC 0x600000000ull
#define NG (1u << 11)

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static int failures, checks;

static void check(int ok, const char *what, const char *how, int n) {
    checks++;
    if (!ok) printf("  FAIL %s: %s (%x)\n", how, what, n), failures++;
}
static uint64_t desc(uint32_t page, int global) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 3u << 6 | (global ? 0 : NG); } /* read-only: code may be in it */
static uint64_t *leaf(uint64_t va) { return (uint64_t *)(void *)pt + 6144 + (va >> 14 & 0x7ff); }
static uint64_t space(int s) { return (PT + (s ? 4 * PAGE : 0)) | (uint64_t)(s + 1) << 48; }

static void enter(int s) {
    uint64_t old = cpu.ttbr0_el1;
    cpu.ttbr0_el1 = space(s);
    hv_tlb_switch_user(&cpu, old, cpu.ttbr0_el1), hv_ijc_switch(&cpu);
}
/* Reads the data page (x3) and calls the code page (x4): 1 if nothing faulted. */
static int go(void) {
    cpu.el = 0, cpu.daif = 0, cpu.spsel = 0, cpu.pc = VA, cpu.x[3] = cpu.x[4] = 0, cpu.x[1] = VA + 2 * PAGE, cpu.x[2] = VA + 3 * PAGE;
    int r = hv_run(&cpu);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return cpu.esr_el1 >> 26 == 0x15;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    memset(pt, 0, 5 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    m.chain = 1;
    uint32_t *c = (uint32_t *)(void *)ram;
    c[0] = 0xf9400023; /* ldr x3, [x1] */
    c[1] = 0xd63f0040; /* blr x2 */
    c[2] = 0xd4000001; /* svc #0 */
    for (uint32_t p = 1; p < 8; p++) {
        uint32_t *w = (uint32_t *)(void *)(ram + p * PAGE);
        w[0] = 0xd2800004 | p << 5; /* mov x4, #p; the data pages' word says p in the same way */
        w[1] = 0xd65f03c0;          /* ret */
    }
    uint64_t *t = (uint64_t *)(void *)pt;
    for (int s = 0; s < 2; s++) t[(s ? 8192 : 0) + (VA >> 47)] = (PT + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    *leaf(VA) = desc(0, 1);
    hv_cpu_reset(&cpu, &m);
    cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32 | 1ull << 36, cpu.vbar_el1 = VEC;
    cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    m.stop_pc = VEC + 0x400;
    static const char *const how[] = {"VAE1", "VALE1", "RVAE1", "RVAE1, a big range", "VAE1 from another CPU", "RVAE1 from another CPU", "RVAE1 from another CPU, in one pass"};
    /* user: whose translations: 0 the one that runs, 1 one put aside, 2 both. named: the ASID in the TLBI: dead, the other's, its own. */
    for (int k = 0; k < 7; k++) for (int user = 0; user < 3; user++) for (int named = 0; named < 3; named++) for (int global = 0; global < 2; global++) for (int gone = 0; gone < 2; gone++) {
        int n = user << 12 | named << 8 | global << 4 | gone;
        *leaf(VA + 2 * PAGE) = desc(1, global), *leaf(VA + 3 * PAGE) = desc(2, global);
        cpu.ttbr0_el1 = space(0);
        hv_tlb_flush(&cpu), hv_ijc_switch(&cpu);
        for (int i = 0; i < 3; i++) check(go() && (cpu.x[3] >> 5 & 0xffff) == 1 && cpu.x[4] == 2, "before", how[k], n);
        if (user) enter(1);
        if (user == 2) for (int i = 0; i < 3; i++) check(go() && (cpu.x[3] >> 5 & 0xffff) == 1 && cpu.x[4] == 2, "before, the other", how[k], n);
        *leaf(VA + 2 * PAGE) = gone ? 0 : desc(3, global), *leaf(VA + 3 * PAGE) = gone ? 0 : desc(4, global);
        uint64_t asid = (named == 0 ? 9ull : named == 1 ? 2ull : 1ull) << 48;
        cpu.el = 1;
        for (int p = 2; p < 4; p++) {
            uint64_t va = VA + (uint64_t)p * PAGE;
            int wait = 0, r;
            switch (k) {
            case 0: hv_tlbi_apply(&cpu, 0, 8, 7, 1, va >> 12 | asid); break;
            case 1: hv_tlbi_apply(&cpu, 0, 8, 7, 5, va >> 12 | asid); break;
            case 2: hv_tlbi_apply(&cpu, 0, 8, 6, 1, va >> 14 | 2ull << 46 | asid); break;
            case 3: hv_tlbi_apply(&cpu, 0, 8, 6, 1, va >> 14 | 2ull << 46 | 1ull << 44 | 15ull << 39 | asid); break;
            default: /* as hv_sysreg_sys does it */
                if (k == 6 && p == 2) va -= PAGE; /* only data in it: done from outside altogether */
                r = k < 6 ? hv_tlbi_drop_remote_va(&cpu, va, (int)(asid >> 48), &wait) : hv_tlbi_drop_remote_range(&cpu, va, 2, (int)(asid >> 48), &wait);
                if (r != 1) hv_cpu_post_tlbi(&cpu, 0, 8, k == 4 ? 3 : 2, 1, k == 4 ? va >> 12 | asid : va >> 14 | 2ull << 46 | asid);
                else if (wait) hv_cpu_post(&cpu, wait & HV_DROP_RET ? HV_REQ_RET : 0);
                if (wait & HV_DROP_SITES) hv_cpu_post(&cpu, HV_REQ_SITES);
                hv_tlbi_drop_over(&cpu, wait);
            }
        }
        for (int s = user ? 1 : 0; s >= 0; s--) {
            if (user && !s) enter(0);
            if (user == 1 && s) continue; /* it never ran */
            int must = global || named == (s ? 1 : 2);
            int ok = go();
            uint64_t data = cpu.x[3] >> 5 & 0xffff, code = cpu.x[4];
            if (must) {
                check(gone ? !ok && !cpu.x[3] : data == 3, "the data page", how[k], n | s << 16);
                if (!gone) check(ok && code == 4, "the code page", how[k], n | s << 16);
            }
            if (must && gone) { /* the data page's fault came first: the code page by itself */
                *leaf(VA + 2 * PAGE) = desc(3, global);
                ok = go();
                check(!ok && cpu.x[3] && !cpu.x[4], "code that is gone", how[k], n | s << 16);
                *leaf(VA + 2 * PAGE) = 0;
                hv_tlbi_apply(&cpu, 0, 8, 7, 3, (VA + 2 * PAGE) >> 12);
            }
        }
    }
    printf("global pages: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
