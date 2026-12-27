// Accesses that must be aligned and are not, in a page the TLB has or not: an alignment fault, at both levels. The way that refills
// the TLB and runs the access again must not take them: their check fails with the entry there too, so a load-acquire would go
// round for ever, with no look at the interrupts.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull /* page 0: code, 1: data */
#define VEC 0x600000000ull

static HvMachine m;
static HvCpu cpu;
static const struct { const char *name; uint32_t insn, bytes; int store, load; } ops[] = { /* x1: the address, x5: what is stored, x4: what is loaded */
    {"ldar", 0xc8dffc24, 8, 0, 1},   {"ldar w", 0x88dffc24, 4, 0, 1}, {"ldarh", 0x48dffc24, 2, 0, 1}, {"ldarb", 0x08dffc24, 1, 0, 1},
    {"stlr", 0xc89ffc25, 8, 1, 0},   {"stlr w", 0x889ffc25, 4, 1, 0}, {"stlrh", 0x489ffc25, 2, 1, 0}, {"stlrb", 0x089ffc25, 1, 1, 0},
    {"ldapr", 0xf8bfc024, 8, 0, 1},  {"ldapr w", 0xb8bfc024, 4, 0, 1}, {"ldlar", 0xc8df7c24, 8, 0, 1}, {"stllr", 0xc89f7c25, 8, 1, 0},
    {"swp", 0xf8258024, 8, 1, 1},    {"ldadd w", 0xb8250024, 4, 1, 1}, {"cas", 0xc8a47c25, 8, 1, 0},
};

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int failures = 0, checks = 0;
    uint8_t *pt = aligned_alloc(PAGE, 4 * PAGE), *ram = aligned_alloc(PAGE, 2 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, 2 * PAGE, ram, 0);
    alarm(60); /* one that goes round for ever ends the test here */
    for (int el = 0; el < 2; el++) {
        uint64_t *t = (uint64_t *)(void *)pt, attr = 3 | 3u << 8 | 1u << 10;
        memset(pt, 0, 4 * PAGE), memset(ram, 0, 2 * PAGE);
        t[VA >> 47] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
        t[6144 + (VA >> 14 & 0x7ff)] = RAM | attr | (el ? 2u : 3u) << 6;
        t[6145 + (VA >> 14 & 0x7ff)] = (RAM + PAGE) | attr | (el ? 0u : 1u) << 6;
        for (unsigned k = 0; k < sizeof ops / sizeof *ops; k++) {
            uint32_t code[2] = {ops[k].insn, 0xd4000001}; /* svc #0 */
            memcpy(ram + 64 * k, code, sizeof code);
        }
        hv_flush_blocks(&m);
        hv_cpu_reset_index(&cpu, &m, 0);
        cpu.cpacr_el1 = 3u << 20, cpu.mair_el1 = 0xff, cpu.tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32, cpu.vbar_el1 = VEC, cpu.ttbr0_el1 = PT;
        cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        m.stop_pc = VEC + (el ? 0x200 : 0x400);
        for (unsigned k = 0; k < sizeof ops / sizeof *ops; k++) for (uint32_t off = 0; off < 48; off++) for (int warm = 0; warm < 2; warm++) {
            uint32_t at = off < 16 ? 64 + off : off < 32 ? off - 16 : PAGE - 48 + off; /* in the page, its first bytes, its last */
            for (uint32_t i = 0; i < PAGE; i++) ram[PAGE + i] = (uint8_t)(i * 7 + 1);
            uint64_t was = 0, now = 0, value = 0xf1f2f3f4f5f6f7f8ull, mask = ops[k].bytes == 8 ? ~0ull : (1ull << 8 * ops[k].bytes) - 1;
            uint32_t have = PAGE - at < ops[k].bytes ? PAGE - at : ops[k].bytes;
            memcpy(&was, ram + PAGE + at, have);
            if (!warm) hv_tlb_flush(&cpu);
            cpu.el = (uint32_t)el, cpu.daif = 0, cpu.spsel = (uint32_t)el, cpu.pc = VA + 64 * k;
            cpu.x[1] = VA + PAGE + at, cpu.x[4] = 0, cpu.x[5] = value;
            if (ops[k].insn == 0xc8a47c25) cpu.x[4] = was; /* cas x4, x5, [x1]: it is what is there */
            int r = hv_run(&cpu);
            uint32_t ec = (uint32_t)(cpu.esr_el1 >> 26);
            memcpy(&now, ram + PAGE + at, have);
            int ok = r == HV_EXIT_HALT;
            if (at & (ops[k].bytes - 1)) ok &= ec == 0x24u + (uint32_t)el && (cpu.esr_el1 & 0x3f) == 0x21 && cpu.far_el1 == cpu.x[1] && now == was;
            else {
                ok &= ec == 0x15;
                if (ops[k].load) ok &= cpu.x[4] == was;
                ok &= now == (!ops[k].store ? was : ops[k].insn == 0xb8250024 ? (was + value) & mask : value & mask);
            }
            checks++;
            if (!ok && failures++ < 20) printf("  FAIL %s at offset %u, el %d%s: exit %d esr %llx x4 %llx\n", ops[k].name, at, el, warm ? ", in the TLB" : "", r, (unsigned long long)cpu.esr_el1, (unsigned long long)cpu.x[4]);
        }
    }
    printf("misaligned accesses: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
