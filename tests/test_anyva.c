// HV_ANYVA: user code translated once for every address its page is mapped at gives what blocks made for one address
// give, bit for bit, at each; and running it at a new address translates nothing.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

extern const char anyva_far[], anyva_code[], anyva_other[], anyva_code_end[], anyva_vectors[], anyva_vectors_end[];

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 20)
#define CODE_PA 0x90000000ull
#define COPY_PA 0x94000000ull
#define VEC_PA 0x98000000ull
#define DATA_PA 0xa0000000ull
#define DATA_VA 0x500000000ull
#define VEC_VA 0x600000000ull
#define STOP_VA 0x700000000ull
#define DATA_SIZE 65536

static uint8_t *pt, *data;
static uint64_t pt_next;

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += 16384;
    return pa;
}

static void map(uint64_t root, uint64_t va, uint64_t pa, uint64_t size, uint64_t ap) {
    for (uint64_t off = 0; off < size; off += 16384) {
        uint64_t table = root;
        for (int level = 0; level < 3; level++) {
            uint64_t *e = (uint64_t *)(pt + (table - PT_PA)) + (((va + off) >> (14 + 11 * (3 - level))) & 0x7ff);
            if (!(*e & 1)) *e = alloc_table() | 3;
            table = *e & 0x0000ffffffffc000ull;
        }
        ((uint64_t *)(pt + (table - PT_PA)))[((va + off) >> 14) & 0x7ff] = (pa + off) | 3 | 3u << 8 | 1u << 10 | ap << 6;
    }
}

int main(void) {
    static HvMachine m;
    static HvCpu cpu;
    int failures = 0, checks = 0;
    if (hv_machine_init(&m, 8 << 20) != 0) return 1;
    size_t code_size = (size_t)(anyva_code_end - anyva_code);
    pt = aligned_alloc(16384, PT_SIZE);
    data = aligned_alloc(16384, DATA_SIZE);
    memset(pt, 0, PT_SIZE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_machine_add_ram(&m, CODE_PA, code_size, (void *)anyva_code, 1);
    hv_machine_add_ram(&m, VEC_PA, (uint64_t)(anyva_vectors_end - anyva_vectors), (void *)anyva_vectors, 1);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data, 0);
    /* Page offsets that differ in every way the translation could care about: bit 14, the TLB slot, far apart. */
    /* A copy in which one instruction of the second page differs. Some runs have the first page next to it: what a
       block was chained to in the second page of the original must not run there. */
    uint8_t *copy = aligned_alloc(16384, code_size);
    memcpy(copy, anyva_code, code_size);
    *(uint32_t *)(copy + (anyva_far - anyva_code)) = 0xd28b4b49; /* movz x9, #0x5a5a, was adr x9, . */
    hv_machine_add_ram(&m, COPY_PA, code_size, copy, 0);
    static const uint64_t at[6] = {0x100000000ull, 0x100004000ull + 0x40000000, 0x10cafc000ull, 0x7ff000014000ull, 0x400000000ull, 0x100000000ull};
    static uint8_t want[6][DATA_SIZE];
    static uint64_t want_x[6][31];
    m.stop_pc = STOP_VA;
    for (int superblocks = 0; superblocks < 2; superblocks++)
        for (int on = 0; on < 3; on++) {
            hv_knob[HV_K_SUPERBLOCKS] = superblocks;
            hv_knob[HV_K_ANYVA] = on;
            hv_flush_blocks(&m);
            for (int s = 0; s < 6; s++) {
                memset(pt, 0, PT_SIZE);
                pt_next = 0;
                uint64_t root = alloc_table(), alias = at[(s + 1) % 5] + 0x20000000;
                map(root, at[s], CODE_PA, code_size, 3);
                map(root, alias, CODE_PA, code_size, 3);
                int other = s == 2 || s == 3; /* the code after the first page is the copy's */
                if (other) map(root, at[s] + 16384, COPY_PA + 16384, code_size - 16384, 3);
                map(root, VEC_VA, VEC_PA, 16384, 2);
                map(root, DATA_VA, DATA_PA, DATA_SIZE, 1);
                memset(data, 0, DATA_SIZE);
                hv_cpu_reset(&cpu, &m);
                cpu.cpacr_el1 = 3u << 20;
                cpu.mair_el1 = 0xff;
                cpu.tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32;
                cpu.ttbr0_el1 = root | (uint64_t)(s + 1) << 48;
                cpu.sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
                cpu.vbar_el1 = VEC_VA;
                cpu.el = 0;
                cpu.daif = 0;
                hv_tlb_flush(&cpu);
                cpu.x[0] = DATA_VA;
                cpu.x[19] = alias + (uint64_t)(anyva_other - anyva_code);
                cpu.x[20] = STOP_VA;
                cpu.x[22] = 0x300000000ull;
                cpu.pc = at[s];
                uint64_t made = m.stats.translations - m.stats.plain_blocks; /* HV_NO_COPIES: those are made where a check first fails, which goes by the data */
                int r = hv_run(&cpu);
                made = m.stats.translations - m.stats.plain_blocks - made;
                checks++;
                if (r != HV_EXIT_HALT || cpu.x[0] < DATA_VA + 3 * 8 * 30) {
                    printf("  FAIL anyva %d at %llx: run returned %d at pc %llx, %llu results\n", on, (unsigned long long)at[s], r, (unsigned long long)cpu.pc, (unsigned long long)(cpu.x[0] - DATA_VA) / 8);
                    failures++;
                    continue;
                }
                if (!on) {
                    memcpy(want[s], data, DATA_SIZE);
                    memcpy(want_x[s], cpu.x, sizeof want_x[s]);
                    if (*(uint64_t *)data != at[s] + 4) printf("  FAIL the first ADR gave %llx\n", (unsigned long long)*(uint64_t *)data), failures++;
                    continue;
                }
                checks += 3;
                for (size_t off = 0; off < DATA_SIZE; off += 8)
                    if (memcmp(data + off, want[s] + off, 8)) {
                        printf("  FAIL at %llx: result %zu is %llx, want %llx\n", (unsigned long long)at[s], off / 8, (unsigned long long)*(uint64_t *)(data + off), (unsigned long long)*(uint64_t *)(want[s] + off));
                        failures++;
                        break;
                    }
                if (memcmp(cpu.x, want_x[s], sizeof want_x[s])) printf("  FAIL at %llx: registers differ\n", (unsigned long long)at[s]), failures++;
                if (s > 3 && made) printf("  FAIL at %llx: %llu blocks translated again\n", (unsigned long long)at[s], (unsigned long long)made), failures++;
            }
        }
    /* Set live, the knob counts only from the flush on: until then blocks of the old kind are in the branch caches. */
    m.stop_pc = ~0ull;
    for (int on = 1; on >= 0; on--) {
        hv_knob[HV_K_ANYVA] = on;
        hv_flush_blocks(&m);
        hv_knob_set(&m, "HV_ANYVA", !on);
        checks++;
        if (hv_anyva(&m, at[0], 0) != on) printf("  FAIL the knob changed blocks before the flush\n"), failures++;
        hv_flush_blocks(&m);
        checks++;
        if (hv_anyva(&m, at[0], 0) != !on) printf("  FAIL the knob did not change blocks at the flush\n"), failures++;
    }
    printf("anyva: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
