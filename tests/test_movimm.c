// HV_MOVIMM: constants built in registers instead of loaded. The guest's ADR and ADRP give the same address whichever way, at
// user and kernel addresses, and an exit to another page still sees that the page is mapped elsewhere now.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VEC 0x600000000ull
#define PT_PAGES 16
#define LOOPS 50

static HvMachine m;
static HvCpu cpu;
static uint8_t *pt, *ram;
static uint32_t pt_next;
static int failures, checks;

static void check(int ok, const char *what, int level, uint64_t va) {
    checks++;
    if (!ok) printf("  FAIL %s: HV_MOVIMM=%d at %llx\n", what, level, (unsigned long long)va), failures++;
}

static void map(uint32_t root, uint64_t va, uint32_t ram_page, uint64_t attr) {
    uint64_t *t = (uint64_t *)(pt + root * PAGE);
    for (int shift = 47; shift > 14; shift -= 11) {
        uint64_t *e = &t[va >> shift & (shift == 47 ? 1 : 0x7ff)];
        if (!*e) *e = (PT + pt_next++ * PAGE) | 3;
        t = (uint64_t *)(pt + ((*e & 0xffffffffc000ull) - PT));
    }
    t[va >> 14 & 0x7ff] = (RAM + ram_page * PAGE) | 3 | 3u << 8 | 1u << 10 | attr;
}

static uint32_t adr(int page, int rd, int64_t imm) { /* imm: bytes, or 4 KB pages */
    return (uint32_t)page << 31 | (uint32_t)(imm & 3) << 29 | 0x10000000u | (uint32_t)(imm >> 2 & 0x7ffff) << 5 | (uint32_t)rd;
}

int main(void) {
    pt = aligned_alloc(PAGE, PT_PAGES * PAGE), ram = aligned_alloc(PAGE, 4 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    m.stats_interval = 1e9; /* what is counted only then */
    hv_machine_add_ram(&m, PT, PT_PAGES * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 4 * PAGE, ram, 0);
    memset(ram, 0, 4 * PAGE);
    static const int64_t pages[4] = {1, -3, 0xfffff, -0x100000};
    uint32_t *c = (uint32_t *)ram;
    for (int i = 0; i < 4; i++) c[i] = adr(1, 8 + i, pages[i]);  /* adrp x8..x11 */
    c[4] = adr(0, 12, -5);                                       /* adr x12, .-5 */
    c[5] = adr(1, 18, pages[2]);                                 /* adrp x18: one of the registers kept in memory */
    c[6] = 0x14000000u | (PAGE - 24) / 4;                        /* b page 1 */
    c[16] = 0xf1000400;                                          /* page 0 + 64: subs x0, x0, #1 */
    c[17] = 0x54000000u | ((PAGE - 68) / 4) << 5 | 1;            /* b.ne page 1 */
    c[18] = 0xd4000001;                                          /* svc #0 */
    for (int k = 1; k < 3; k++) {                                /* pages 1 and 2 */
        c = (uint32_t *)(ram + k * PAGE);
        c[0] = 0x91000021u | (uint32_t)(k == 1 ? 1 : 100) << 10; /* add x1, x1, #1 or #100 */
        c[1] = 0x14000000u | (((uint32_t)-(int)(PAGE + 4 - 64) / 4) & 0x3ffffff); /* b page 0 + 64 */
    }
    static const struct { uint64_t va; int el; } at[] = {{0x18abcc000ull, 0}, {0x7ff123454000ull, 0}, {0x100000000ull, 0}, {0xfffffe002059c000ull, 1}, {0xffff800100004000ull, 1}, {0x18abcc000ull, 1}};
    uint64_t sum[2] = {0};
    for (int anyva = 0; anyva < 3; anyva += 2)
        for (unsigned w = 0; w < sizeof at / sizeof *at; w++) {
            uint64_t pool[3];
            for (int level = 0; level < 3; level++) {
                uint64_t va = at[w].va;
                memset(pt, 0, PT_PAGES * PAGE);
                pt_next = 2;
                uint64_t attr = at[w].el ? 1ull << 54 : 3u << 6 | 1ull << 53; /* the kernel's; everyone's, read-only */
                uint32_t root = va >> 63;
                map(root, va, 0, attr), map(root, va + PAGE, 1, attr), map(0, VEC, 3, 1ull << 54);
                hv_knob[HV_K_MOVIMM] = level, hv_knob[HV_K_ANYVA] = anyva;
                hv_flush_blocks(&m);
                hv_cpu_reset(&cpu, &m);
                cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff;
                cpu.tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32;
                cpu.ttbr0_el1 = PT, cpu.ttbr1_el1 = PT + PAGE;
                cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
                cpu.vbar_el1 = VEC;
                hv_tlb_flush(&cpu);
                m.stop_pc = VEC + (at[w].el ? 0x200 : 0x400);
                pool[level] = m.stats.words_pool;
                for (int moved = 0; moved < 3; moved++) { /* page 1, page 2 there instead, page 1 again */
                    if (moved) {
                        map(root, va + PAGE, moved == 1 ? 2 : 1, attr);
                        hv_tlb_flush_va(&cpu, va + PAGE);
                    }
                    memset(cpu.x, 0, sizeof cpu.x);
                    cpu.el = (uint8_t)at[w].el, cpu.spsel = (uint8_t)at[w].el, cpu.daif = 0xf << 6;
                    cpu.x[0] = LOOPS, cpu.pc = va;
                    check(hv_run(&cpu) == HV_EXIT_HALT && cpu.esr_el1 >> 26 == 0x15, "the program ends", level, va);
                    for (int i = 0; i < 4; i++) check(cpu.x[8 + i] == (va & ~0xfffull) + ((uint64_t)pages[i] << 12), "ADRP", level, va);
                    check(cpu.x[12] == va + 16 - 5, "ADR", level, va);
                    check(cpu.x[18] == (va & ~0xfffull) + ((uint64_t)pages[2] << 12), "ADRP x18", level, va);
                    check(cpu.x[1] == (moved == 1 ? 100 : 1) * LOOPS, "the page mapped now runs", level, va);
                }
                pool[level] = m.stats.words_pool - pool[level];
            }
            check(pool[1] < pool[0], "fewer constants to load", 1, at[w].va);
            check(pool[2] <= pool[1], "no more constants to load", 2, at[w].va);
            sum[0] += pool[1], sum[1] += pool[2]; /* not each: a key has the host's address in it, and now and then takes only three */
        }
    check(sum[1] < sum[0], "fewer keys to load", 2, 0);
    printf("movimm: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
