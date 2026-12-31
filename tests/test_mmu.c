// Stage 1 walker: granules, block sizes, TTBR0/TTBR1, TBI, permissions and
// fault codes, checked directly against hv_mmu_walk.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 20)

static uint8_t *pt;
static uint64_t pt_next;
static int failures, checks;

static uint64_t *host(uint64_t pa) {
    return (uint64_t *)(pt + (pa - PT_PA));
}

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += 65536; /* big enough and aligned for any granule */
    memset(host(pa), 0, 65536);
    return pa;
}

/* Install a leaf for va at `leaf_level`, creating tables from the start level. */
static uint64_t *map(uint64_t root, int g, int inputsize, uint64_t va, int leaf_level, uint64_t desc,
                     uint64_t table_bits) {
    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    uint64_t table = root;
    for (int level = 4 - levels;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t *e = &host(table)[(va >> shift) & ((1ull << idx_bits) - 1)];
        if (level == leaf_level) {
            *e = desc;
            return e;
        }
        if (!(*e & 1)) *e = alloc_table() | 3 | table_bits;
        table = *e & 0x0000fffffffff000ull & ~((1ull << g) - 1);
    }
}

#define AF (1ull << 10)
#define PAGE 3ull
#define BLOCK 1ull
#define AP(x) ((uint64_t)(x) << 6)
#define PXN (1ull << 53)
#define UXN (1ull << 54)
#define NG (1ull << 11)

static void expect(const char *what, HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t want_pa, uint32_t want_fsc) {
    HvWalk w;
    hv_mmu_walk(cpu, va, acc, el, &w);
    checks++;
    if (w.fsc != want_fsc || (!want_fsc && w.pa != want_pa)) {
        printf("  FAIL %s: va %llx -> pa %llx fsc %02x, expected pa %llx fsc %02x\n", what, (unsigned long long)va,
               (unsigned long long)w.pa, w.fsc, (unsigned long long)want_pa, want_fsc);
        failures++;
    }
}

int main(void) {
    static HvMachine m;
    static HvCpu cpu;
    hv_machine_init(&m, 1 << 20);
    pt = aligned_alloc(65536, PT_SIZE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_cpu_reset(&cpu, &m);

    expect("mmu off", &cpu, 0x12345678, HV_ACC_WRITE, 1, 0x12345678, 0);

    /* 16 KB granule, 48-bit TTBR0 (four levels), 39-bit TTBR1 (three levels). */
    uint64_t r0 = alloc_table(), r1 = alloc_table();
    cpu.ttbr0_el1 = r0 | 0x1234ull << 48; /* an ASID must not leak into the table address */
    cpu.ttbr1_el1 = r1;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32 | 1ull << 37; /* T0SZ 16, TG0 16K, T1SZ 25, TG1 16K, TBI0 */
    cpu.sctlr_el1 |= 1;

    map(r0, 14, 48, 0x100004000, 3, 0x40008000 | PAGE | AF | AP(0), 0);
    expect("16K page", &cpu, 0x100004abc, HV_ACC_READ, 1, 0x40008abc, 0);
    expect("16K page, next page unmapped", &cpu, 0x100008000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));
    expect("16K, no level 1 table", &cpu, 0x7f0000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(1));
    expect("16K, VA above T0SZ", &cpu, 0x0001000000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    expect("TBI0 ignores the top byte", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0x40008010, 0);
    cpu.tcr_el1 &= ~(1ull << 37);
    expect("without TBI0 a tag faults", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1ull << 37;

    map(r0, 14, 48, 0x200000000, 2, 0x82000000 | BLOCK | AF, 0);
    expect("16K: 32 MB block", &cpu, 0x201234560, HV_ACC_WRITE, 1, 0x83234560, 0);
    map(r0, 14, 48, 0x300000000, 3, 0x40010000 | PAGE, 0);
    expect("access flag clear", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_ACCESS(3));

    /* Permissions. */
    map(r0, 14, 48, 0x100010000, 3, 0x40010000 | PAGE | AF | AP(2), 0); /* EL1 RO */
    expect("EL1 RO: read", &cpu, 0x100010000, HV_ACC_READ, 1, 0x40010000, 0);
    expect("EL1 RO: write", &cpu, 0x100010000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL1 only: EL0 read", &cpu, 0x100004000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x100014000, 3, 0x40014000 | PAGE | AF | AP(1), 0); /* EL0 and EL1 RW */
    expect("EL0 RW: EL0 write", &cpu, 0x100014000, HV_ACC_WRITE, 0, 0x40014000, 0);
    expect("EL0 RW: EL1 cannot execute", &cpu, 0x100014000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL0 RW: EL0 executes", &cpu, 0x100014000, HV_ACC_EXEC, 0, 0x40014000, 0);
    cpu.pstate_extra |= HV_PSTATE_PAN;
    expect("PAN: EL1 read of an EL0 page", &cpu, 0x100014000, HV_ACC_READ, 1, 0, HV_FSC_PERMISSION(3));
    expect("PAN: EL1 page unaffected", &cpu, 0x100004000, HV_ACC_READ, 1, 0x40008000, 0);
    expect("PAN: LDTR uses EL0 rights", &cpu, 0x100014000, HV_ACC_READ, 0, 0x40014000, 0);
    cpu.pstate_extra &= ~(uint64_t)HV_PSTATE_PAN;
    map(r0, 14, 48, 0x100018000, 3, 0x40018000 | PAGE | AF | AP(3) | UXN, 0); /* RO both, EL0 XN */
    expect("UXN: EL0 exec", &cpu, 0x100018000, HV_ACC_EXEC, 0, 0, HV_FSC_PERMISSION(3));
    expect("UXN: EL1 exec", &cpu, 0x100018000, HV_ACC_EXEC, 1, 0x40018000, 0);
    map(r0, 14, 48, 0x10001c000, 3, 0x4001c000 | PAGE | AF | PXN, 0);
    expect("PXN: EL1 exec", &cpu, 0x10001c000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 |= 1u << 19;
    expect("WXN: writable is not executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 &= ~(1ull << 19);
    expect("no WXN: executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0x40008000, 0);

    /* APTable on a new level 1 table: bit 61 = no EL0, bit 62 = no writes. */
    map(r0, 14, 48, 0x500000000000, 3, 0x40020000 | PAGE | AF | AP(1), 1ull << 61);
    expect("APTable no-EL0", &cpu, 0x500000000000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x600000000000, 3, 0x40024000 | PAGE | AF | AP(0), 1ull << 62);
    expect("APTable read-only", &cpu, 0x600000000000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("APTable read-only: read", &cpu, 0x600000000000, HV_ACC_READ, 1, 0x40024000, 0);

    /* TTBR1, 39-bit: starts at level 1. */
    map(r1, 14, 39, 0xffffffc012340000, 3, 0x40028000 | PAGE | AF, 0);
    expect("TTBR1 page", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0x4002b210, 0);
    expect("TTBR1: hole between ranges", &cpu, 0xffff000012340000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1u << 23;
    expect("EPD1 disables TTBR1 walks", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 &= ~(1ull << 23);

    /* The TLB only takes 16 KB or larger mappings. */
    uint64_t pa;
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x100004000, HV_ACC_READ, 1, &pa);
    checks++;
    /* 0x40008000 is not RAM here, so nothing may be filled */
    if (cpu.tlb_r[hv_tlb_code((0x100004000 >> 14) & (HV_TLB_SIZE - 1), 1)].tag != HV_TLB_INVALID) {
        printf("  FAIL TLB filled for non-RAM\n");
        failures++;
    }

    /* 4 KB granule, 39-bit TTBR0 (levels 1-3): pages, 2 MB and 1 GB blocks. */
    pt_next = 2 * 65536;
    uint64_t r4 = alloc_table();
    cpu.ttbr0_el1 = r4;
    cpu.tcr_el1 = 25 | 0u << 14 | 1u << 23 | 5ull << 32;
    map(r4, 12, 39, 0x12345000, 3, 0x40001000 | PAGE | AF, 0);
    expect("4K page", &cpu, 0x12345678, HV_ACC_READ, 1, 0x40001678, 0);
    map(r4, 12, 39, 0x40200000, 2, 0x80400000 | BLOCK | AF, 0);
    expect("4K: 2 MB block", &cpu, 0x40212345, HV_ACC_READ, 1, 0x80412345, 0);
    map(r4, 12, 39, 0x4000000000 - 0x40000000, 1, 0xc0000000 | BLOCK | AF, 0);
    expect("4K: 1 GB block", &cpu, 0x3fc0123456, HV_ACC_READ, 1, 0xc0123456, 0);
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x12345678, HV_ACC_READ, 1, &pa);
    checks++;
    if (cpu.tlb_r[hv_tlb_code((0x12345678 >> 14) & (HV_TLB_SIZE - 1), 1)].tag != HV_TLB_INVALID) {
        printf("  FAIL a 4K mapping went into the 16K TLB\n");
        failures++;
    }

    /* 64 KB granule, 42-bit TTBR0 (levels 2-3): pages and 512 MB blocks. */
    uint64_t r6 = alloc_table();
    cpu.ttbr0_el1 = r6;
    cpu.tcr_el1 = 22 | 1u << 14 | 1u << 23 | 5ull << 32;
    map(r6, 16, 42, 0x123450000, 3, 0x40050000 | PAGE | AF, 0);
    expect("64K page", &cpu, 0x12345abcd, HV_ACC_READ, 1, 0x4005abcd, 0);
    map(r6, 16, 42, 0x200000000, 2, 0x60000000 | BLOCK | AF, 0);
    expect("64K: 512 MB block", &cpu, 0x21234abcd, HV_ACC_READ, 1, 0x7234abcd, 0);
    map(r6, 16, 42, 0x300000000, 3, 0x40060000 | BLOCK | AF, 0);
    expect("block descriptor at level 3 is invalid", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));

    /* TLBI RVAE1IS: 6 pages of 16 KB from the base drop, the ones after stay; also for a kernel range. */
    {
        static const uint64_t bases[2] = {0x100000000ull, 0xfffffe0012340000ull};
        for (int b = 0; b < 2; b++) {
            hv_tlb_flush(&cpu);
            int table = (bases[b] >> 55) & 1 ? 1 : 0;
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                HvTlbHalf *t = &cpu.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), table)];
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 2ull << 39 | ((bases[b] >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                int dropped = cpu.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), table)].tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (k < 6)) {
                    printf("  FAIL range TLBI, base %llx page %d: %s\n", (unsigned long long)bases[b], k,
                           dropped ? "dropped" : "kept");
                    failures++;
                }
            }
        }
    }

    /* A big kernel-range TLBI drops the kernel pages in the range and keeps the rest, the processes' entries included
       (it used to flush everything). 512 pages goes page by page, 6144 pages by a scan. */
    {
        static const struct { uint32_t scale, num, pages; } ranges[2] = {{1, 7, 512}, {2, 2, 6144}};
        const uint64_t base = 0xfffffe0040000000ull;
        for (int r = 0; r < 2; r++) {
            hv_tlb_flush(&cpu);
            const int32_t ks[6] = {0, 1, (int32_t)ranges[r].pages / 2, (int32_t)ranges[r].pages - 1, (int32_t)ranges[r].pages, (int32_t)ranges[r].pages + 300};
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbHalf *t = &cpu.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), 1)];
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            uint64_t uva = 0x100000000ull + ((uint64_t)7000 << 14); /* a process's page, in a slot outside the range's */
            HvTlbHalf *u = &cpu.tlb_r[hv_tlb_code((uva >> 14) & (HV_TLB_SIZE - 1), 0)];
            u->tag = uva - HV_TLB_ADJ;
            u->addend = 0;
            cpu.el = 1;
            cpu.x[1] = 0ull << 48 | 2ull << 46 | (uint64_t)ranges[r].scale << 44 | (uint64_t)ranges[r].num << 39 | ((base >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = cpu.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), 1)].tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (ks[k] < (int32_t)ranges[r].pages)) {
                    printf("  FAIL big kernel range %u pages, page %d: %s\n", ranges[r].pages, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            checks++;
            if (cpu.tlb_r[hv_tlb_code((uva >> 14) & (HV_TLB_SIZE - 1), 0)].tag == HV_TLB_INVALID) {
                printf("  FAIL big kernel range %u pages dropped a process's entry\n", ranges[r].pages);
                failures++;
            }
        }
    }

    /* A TLBI by VA and ASID forgets the indirect-branch cache entries of that page
       for that address space, and nothing else. Entries are filled the way the dispatcher does it. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        static const uint64_t vas[3] = {0x100004010ull, 0x100007ffcull, 0x100008010ull}; /* page P twice, then page Q */
        uint64_t *ents[3];
        static HvBlock fake[3];
        for (int i = 0; i < 3; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100004000ull, 7);
        int want[3] = {0, 0, 1};
        for (int i = 0; i < 3; i++) {
            checks++;
            if ((ents[i][0] != 0) != want[i]) {
                printf("  FAIL branch cache after TLBI of page P: entry %d %s\n", i, ents[i][0] ? "kept" : "dropped");
                failures++;
            }
        }
        /* Another address space's TLBI of page Q leaves this one's entry alone. */
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, 9);
        checks++;
        if (!ents[2][0]) {
            printf("  FAIL another ASID's TLBI dropped our entry\n");
            failures++;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, -1); /* all address spaces */
        checks++;
        uint64_t now = vas[2] ^ cpu.ijc_salt[0]; /* what a lookup would compare against now */
        if (m.percpu[0].ijc[(size_t)hv_ijc_index(now) * 2] == now) {
            printf("  FAIL an all-ASID TLBI kept the entry\n");
            failures++;
        }
    }

    /* A big range TLBI (128 MB) of one address space: only the cached targets in it go, found through the 32 MB chunks
       that hold any; the address space keeps its id (and so its other targets). */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        uint16_t cid = cpu.asid_cid[7];
        static const uint64_t vas[2] = {0x203004010ull, 0x210000020ull}; /* in the range (its 3rd chunk), past it */
        uint64_t *ents[2];
        static HvBlock fake[2];
        for (int i = 0; i < 2; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_ijc_drop_range(&cpu, 0x200000000ull, 128ull << 20, 7);
        checks += 3;
        if (ents[0][0] == (vas[0] ^ salt)) printf("  FAIL big range kept a target in it\n"), failures++;
        if (ents[1][0] != (vas[1] ^ salt)) printf("  FAIL big range dropped a target past it\n"), failures++;
        if (cpu.asid_cid[7] != cid) printf("  FAIL big range dropped the whole address space\n"), failures++;
    }

    /* A code change drops the cached branch targets into its page (HV_IJC_PAGES): noted under one VA page when they
       were cached, just that page's; noted under none, none (only the return predictions); under several, all. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        HvCpu *self = hv_self;
        hv_self = &cpu;
        int knob = hv_knob[HV_K_IJCPAGES];
        hv_knob[HV_K_IJCPAGES] = 1;
        HvRam *r = &m.ram[0];
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        static HvBlock fb[2];
        struct { uint64_t note; int p_kept, q_kept; const char *what; } cases[] = {
            {P | 2, 0, 1, "noted at P"}, {0, 1, 1, "noted nowhere"}, {~0ull, 0, 0, "noted at several"}};
        for (int c = 0; c < 3; c++) {
            uint64_t salt = cpu.ijc_salt[0];
            uint64_t *ents[2];
            for (int i = 0; i < 2; i++) {
                fb[i] = (HvBlock){.va = (i ? Q + 0x20 : P + 0x10), .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
                hv_ijc_fill(&cpu, &fb[i]);
                ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(fb[i].va ^ salt) * 2;
            }
            r->code_pages[10] = 1;
            r->ijc_va[10] = cases[c].note;
            hv_invalidate_code(&m, r->pa + (10ull << 14));
            for (int i = 0; i < 2; i++) {
                int kept = ents[i][0] == (fb[i].va ^ salt) && cpu.ijc_salt[0] == salt;
                checks++;
                if (kept != (i ? cases[c].q_kept : cases[c].p_kept)) {
                    printf("  FAIL code change %s: the target in %s %s\n", cases[c].what, i ? "Q" : "P", kept ? "kept" : "dropped");
                    failures++;
                }
            }
            checks++;
            if (r->ijc_va[10] != 0) printf("  FAIL code change left the page's note\n"), failures++;
        }
        hv_knob[HV_K_IJCPAGES] = knob;
        hv_self = self;
    }

    /* A code change unchains the exits from other pages chained into its page, and only those: each page's are a list
       (HvRam.xhead through slot_xnext), as chain() in dispatch.c makes it. */
    {
        HvRam *r = &m.ram[0];
        uint32_t base = m.nslots + 16, pages[4] = {10, 11, 10, 10}, n0 = m.nxchained;
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t idx = base + i, pg = pages[i];
            m.slots[idx] = 0x1000 + i;
            m.slot_site[idx] = 0;
            m.slot_xpa[idx] = (r->pa + ((uint64_t)pg << 14)) | 1;
            m.slot_xnext[idx] = r->xhead[pg];
            r->xhead[pg] = idx + 1;
            m.nxchained++;
        }
        r->code_pages[10] = 1;
        hv_invalidate_code(&m, r->pa + (10ull << 14) + 0x40);
        for (uint32_t i = 0; i < 4; i++) {
            int gone = m.slots[base + i] == 0 && m.slot_xpa[base + i] == 0;
            checks++;
            if (gone != (pages[i] == 10)) printf("  FAIL code change %s an exit chained into page %u\n", gone ? "unchained" : "kept", pages[i]), failures++;
        }
        checks += 3;
        if (r->xhead[10]) printf("  FAIL the changed page's list is not empty\n"), failures++;
        if (r->xhead[11] != base + 2) printf("  FAIL the other page's list changed\n"), failures++;
        if (m.nxchained != n0 + 1) printf("  FAIL chained count %u, want %u\n", m.nxchained, n0 + 1), failures++;
        r->code_pages[11] = 1;
        hv_invalidate_code(&m, r->pa + (11ull << 14));
        checks++;
        if (m.slots[base + 1] || r->xhead[11] || m.nxchained != n0) printf("  FAIL the second page's exit stayed chained\n"), failures++;
    }

    /* Another CPU's big range TLBI (64 user pages of ASID 5: over the 32 done from here by default). With HV_RANGE_DROP it is done from here in one pass:
       the second CPU's TLB slots and stashed entries in the range go, the rest stay, nothing is queued for it.
       Without, it is queued for that CPU to do (as before) and only happens when it does. */
    {
        static HvCpu cpu2;
        hv_cpu_reset_index(&cpu2, &m, 1);
        cpu2.sctlr_el1 = cpu.sctlr_el1, cpu2.tcr_el1 = cpu.tcr_el1, cpu2.mair_el1 = cpu.mair_el1;
        cpu2.ttbr0_el1 = 5ull << 48 | (cpu.ttbr0_el1 & 0x0000fffffffffffeull); /* running ASID 5: its live entries are that one's */
        HvPerCpu *p2 = cpu2.pc_state;
        const uint64_t base = 0x100000000ull;
        const int32_t ks[6] = {0, 1, 32, 63, 64, 100};
        for (int knob = 1; knob >= 0; knob--) {
            hv_knob[HV_K_RANGEDROP] = knob ? 1024 : 0;
            hv_tlb_flush(&cpu2);
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbHalf *t = &cpu2.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), 0)];
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            /* a stashed (switched-out) address space of ASID 5: one page inside the range, one past it */
            HvTlbStash *st = &p2->stash[0];
            st->ttbr0 = 5ull << 48 | 0x4000;
            st->n = 2;
            st->ent[0] = (HvTlbEntry){.read_tag = base + (40ull << 14) - HV_TLB_ADJ, .write_tag = HV_TLB_INVALID, .exec_tag = HV_TLB_INVALID};
            st->ent[1] = (HvTlbEntry){.read_tag = base + (200ull << 14) - HV_TLB_ADJ, .write_tag = HV_TLB_INVALID, .exec_tag = HV_TLB_INVALID};
            p2->nreq = 0, p2->req_flags = 0;
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 31ull << 39 | ((base >> 14) & 0x1fffffffffull); /* (31+1) << 1 = 64 pages */
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            int queued = p2->nreq != 0 || (p2->req_flags & ~HV_REQ_SITES) != 0;
            checks++;
            if (queued == knob) {
                printf("  FAIL remote range, HV_RANGE_DROP %d: %s\n", knob ? 1024 : 0, queued ? "queued for the other CPU" : "not queued");
                failures++;
            }
            if (!knob) hv_cpu_process_requests(&cpu2); /* what it does when it next runs */
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = cpu2.tlb_r[hv_tlb_code((va >> 14) & (HV_TLB_SIZE - 1), 0)].tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (ks[k] < 64)) {
                    printf("  FAIL remote range (knob %d), page %d: %s\n", knob, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            if (knob) { /* the stash is the dropping CPU's job only on this path; the target's own TLBI handles it otherwise */
                checks += 2;
                if (st->ent[0].read_tag != HV_TLB_INVALID) printf("  FAIL remote range kept a stashed page in the range\n"), failures++;
                if (st->ent[1].read_tag == HV_TLB_INVALID) printf("  FAIL remote range dropped a stashed page past the range\n"), failures++;
            }
            st->ttbr0 = 0, st->n = 0;
        }
        hv_knob[HV_K_RANGEDROP] = 0;
        /* A target in the middle of a page walk (of a page in the range): raced, so it is queued instead. */
        hv_tlb_flush(&cpu2);
        p2->walk_page[(p2->walk_seq >> 1) & 7] = base + (3ull << 14);
        __atomic_store_n(&p2->walk_seq, p2->walk_seq | 1, __ATOMIC_SEQ_CST);
        checks++;
        if (hv_tlbi_drop_remote_range(&cpu2, base, 64, 5, &(int){0}) != 0) printf("  FAIL remote range ignored a page walk in progress\n"), failures++;
        __atomic_store_n(&p2->walk_seq, p2->walk_seq + 1, __ATOMIC_SEQ_CST);
    }

    /* HV_WALK_LOG: a drop races only a walk of one of its pages, or a process switch's (any page); a walk of another
       page is let through. Walks under way, set up as walk_begin does (the page logged, then walk_seq odd). */
    {
        static HvCpu cpu3;
        hv_cpu_reset_index(&cpu3, &m, 1);
        HvPerCpu *p3 = cpu3.pc_state;
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        struct { const char *what; uint64_t walked; int knob, range, want; } cases[] = {
            {"a walk of another page", Q, 1, 0, 1},       {"a walk of the page", P + 0x10, 1, 0, 0},
            {"a process switch", ~0ull, 1, 0, 0},         {"a walk of another page, knob off", Q, 0, 0, 0},
            {"a range with the walked page in it", Q, 1, 1, 0}, {"a range without it", Q + (8ull << 14), 1, 1, 1},
            {"a tagged walk of another page", 0x5a00000000000000ull | Q, 1, 0, 1},
            {"a tagged walk of the page", 0x5a00000000000000ull | P, 1, 0, 0},
        };
        for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
            hv_knob[HV_K_WALKLOG] = cases[c].knob;
            uint32_t seq = __atomic_load_n(&p3->walk_seq, __ATOMIC_SEQ_CST) & ~1u;
            uint64_t pg = cases[c].walked == ~0ull ? ~0ull : cases[c].walked & 0x00ffffffffffc000ull;
            p3->walk_page[(seq >> 1) & 7] = pg;
            __atomic_store_n(&p3->walk_seq, seq + 1, __ATOMIC_SEQ_CST);
            int r = cases[c].range ? hv_tlbi_drop_remote_range(&cpu3, P, 2, 5, &(int){0}) : hv_tlbi_drop_remote_va(&cpu3, P, 5, &(int){0});
            __atomic_store_n(&p3->walk_seq, seq + 2, __ATOMIC_SEQ_CST);
            checks++;
            if ((r == 1) != cases[c].want) {
                printf("  FAIL remote drop during %s: %s\n", cases[c].what, r == 1 ? "done" : "raced");
                failures++;
            }
        }
        hv_knob[HV_K_WALKLOG] = 1;
    }

    /* A page dropped from another CPU's TLB: that CPU must be waited for if it had an entry of any kind for it, or if another
       CPU dropped one and is not done waiting; not for another page's entry in the slot, which stays. */
    {
        static HvCpu cpu4;
        hv_cpu_reset_index(&cpu4, &m, 1);
        const uint64_t P = 0x100004000ull, V = P + 16384, H = 0x700000000ull; /* V, the page after P, is at host page H */
        for (int c = 0; c < 24; c++) {
            int range = c & 1, kind = (c >> 1) % 3, alias = c / 6 & 1, tagged = c / 12;
            uint32_t code = hv_tlb_code((uint32_t)(V >> 14) & (HV_TLB_SIZE - 1), c % 3);
            uint64_t page = (alias ? V + ((uint64_t)HV_TLB_SIZE << 14) : V) | (tagged ? 0x5aull << 56 : 0);
            memset(cpu4.pc_state->walk_page, 0, sizeof cpu4.pc_state->walk_page);
            hv_tlb_flush(&cpu4);
            cpu4.tlb_r[code].addend = cpu4.tlb_w[code].addend = (int64_t)(H - page);
            uint64_t *tag = kind == 0 ? &cpu4.tlb_r[code].tag : kind == 1 ? &cpu4.tlb_w[code].tag : &cpu4.tlb_x[code];
            uint64_t was = *tag = kind < 2 ? page - HV_TLB_ADJ : hv_exec_key(page, (int64_t)(H - page));
            int w[3] = {0}, r[3], ok = 1;
            for (int k = 0; k < 3; k++) { /* one CPU; another before that one is done; one after both are */
                r[k] = range ? hv_tlbi_drop_remote_range(&cpu4, P, 2, 5, &w[k]) : hv_tlbi_drop_remote_va(&cpu4, V, 5, &w[k]);
                if (k == 1) hv_tlbi_drop_over(&cpu4, w[0]), hv_tlbi_drop_over(&cpu4, w[1]);
                ok &= r[k] == 1 && !!(w[k] & HV_DROP_WAIT) == (!alias && k < 2);
            }
            hv_tlbi_drop_over(&cpu4, w[2]);
            checks += 2;
            if (!ok) printf("  FAIL remote drop %d: returned %d %d %d, wait %d %d %d\n", c, r[0], r[1], r[2], w[0], w[1], w[2]), failures++;
            if (*tag != (alias ? was : HV_TLB_INVALID) || cpu4.pc_state->drops_open) printf("  FAIL remote drop %d: the entry or the count is not right\n", c), failures++;
        }
    }

    /* HV_REVAL: a TLBI of everything keeps what the page tables still say and nothing else: live entries, entries put
       aside for another address space, and cached branch targets of the running and of the other one. */
    {
        hv_cpu_reset(&cpu, &m);
        pt_next = 6 * 65536;
        uint64_t ta = alloc_table(), tb = alloc_table(), tk = alloc_table();
        const uint64_t A = ta | 7ull << 48, B = tb | 8ull << 48, V = 0x100000000ull, KV = 0xffffff8000000000ull;
        cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32 | 1ull << 37;
        cpu.sctlr_el1 |= 1;
        cpu.mair_el1 = 0x00ff;
        cpu.ttbr1_el1 = tk;
        int knob = hv_knob[HV_K_REVAL];
        hv_knob[HV_K_REVAL] = 1;
        for (int away = 0; away < 2; away++) { /* 1: the other address space runs when the TLBI comes */
            uint64_t *u[5], *k[2], pa, PG = PT_PA + 0xc0000;
            cpu.ttbr0_el1 = A;
            hv_tlb_flush(&cpu);
            for (int i = 0; i < 5; i++) u[i] = map(ta, 14, 48, V + ((uint64_t)i << 14), 3, (PG + ((uint64_t)i << 14)) | PAGE | AF | AP(1), 0);
            for (int i = 0; i < 2; i++) k[i] = map(tk, 14, 39, KV + ((uint64_t)i << 14), 3, (PG + ((uint64_t)i << 14)) | PAGE | AF, 0);
            for (int i = 0; i < 5; i++) hv_mmu_access(&cpu, V + ((uint64_t)i << 14), HV_ACC_WRITE, 0, &pa);
            for (int i = 0; i < 2; i++) hv_mmu_access(&cpu, KV + ((uint64_t)i << 14), HV_ACC_WRITE, 1, &pa);
            static HvBlock rb[7];
            for (int i = 0; i < 7; i++) {
                uint64_t off = (uint64_t)(i < 5 ? i : i - 5) << 14 | 0x40;
                rb[i] = (HvBlock){.va = (i < 5 ? V : KV) + off, .pa = PG + off, .ram = &m.ram[m.nram - 1], .flags = i < 5 ? 0 : HV_BLOCK_EL1, .code = (uint32_t *)(uintptr_t)0x1234};
                hv_ijc_fill(&cpu, &rb[i]);
            }
            if (away) cpu.ttbr0_el1 = B, hv_tlb_switch_user(&cpu, A, B), hv_ijc_switch(&cpu);
            *u[1] = 0;                                                  /* unmapped */
            *u[2] = (PG + (9ull << 14)) | PAGE | AF | AP(1);            /* another page */
            *u[3] = (PG + (3ull << 14)) | PAGE | AF | AP(3);            /* read-only */
            *u[4] = (PG + (4ull << 14)) | PAGE | AF | AP(1) | UXN;      /* no execution */
            *k[1] = 0;
            hv_tlb_flush_all(&cpu);
            if (away) cpu.ttbr0_el1 = A, hv_tlb_switch_user(&cpu, B, A), hv_ijc_switch(&cpu);
            static const int want_r[7] = {1, 0, 0, 1, 1, 1, 0}, want_w[7] = {1, 0, 0, 0, 1, 1, 0}, want_x[7] = {1, 0, 0, 1, 0, 1, 0};
            for (int i = 0; i < 7; i++) {
                uint64_t pva = rb[i].va & ~0x3fffull, tag = rb[i].va ^ cpu.ijc_salt[i >= 5];
                HvTlbEntry e = hv_tlb_get(&cpu, hv_tlb_code((uint32_t)(pva >> 14) & (HV_TLB_SIZE - 1), i >= 5));
                uint64_t *ent = m.percpu[0].ijc + (size_t)(rb[i].flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
                int r = e.read_tag == pva - HV_TLB_ADJ, w = e.write_tag == pva - HV_TLB_ADJ, x = ent[0] == tag || ent[2] == tag;
                checks++;
                if (r != want_r[i] || w != want_w[i] || x != want_x[i])
                    printf("  FAIL TLBI of everything (%s), page %d: r%d w%d target %d, want r%d w%d target %d\n", away ? "switched out" : "running", i, r, w, x, want_r[i], want_w[i], want_x[i]), failures++;
            }
        }
        /* EL1 targets at user VAs are in no list: the TLBI drops them. */
        cpu.ttbr0_el1 = A;
        static HvBlock lb;
        lb = (HvBlock){.va = V + 0x80, .flags = HV_BLOCK_EL1, .code = (uint32_t *)(uintptr_t)0x1234};
        hv_ijc_fill(&cpu, &lb);
        uint64_t salt1 = cpu.ijc_salt[1];
        hv_tlb_flush_all(&cpu);
        checks++;
        if (cpu.ijc_salt[1] == salt1) printf("  FAIL TLBI of everything kept an EL1 target at a user VA\n"), failures++;
        cpu.pc_state->ijc_low = 0;

        /* HV_REVAL=2: the branch targets alone are walked for. */
        hv_tlb_flush(&cpu);
        uint64_t pa2, P = PT_PA + 0xc0000;
        uint64_t *g = map(ta, 14, 48, V, 3, P | PAGE | AF | AP(1) | NG, 0);
        static HvBlock gb;
        gb = (HvBlock){.va = V + 0x40, .pa = P + 0x40, .ram = &m.ram[m.nram - 1], .code = (uint32_t *)(uintptr_t)0x1234};
#define CACHED(c) ({ uint64_t t_ = gb.va ^ (c), *e_ = m.percpu[0].ijc + (size_t)hv_ijc_index(t_) * 2; e_[0] == t_ || e_[2] == t_; })
#define CHECK(ok, what) (checks++, (ok) ? 0 : (failures++, printf("  FAIL %s\n", what)))
        for (int mode = 1; mode < 3; mode++) {
            hv_knob[HV_K_REVAL] = mode;
            hv_mmu_access(&cpu, V, HV_ACC_READ, 0, &pa2);
            hv_ijc_fill(&cpu, &gb);
            uint64_t salt = cpu.ijc_salt[0];
            hv_tlb_flush_all(&cpu);
            CHECK(CACHED(salt) && cpu.ijc_salt[0] == salt, "a TLBI of everything keeps the target");
            CHECK((cpu.tlb_r[hv_tlb_code((uint32_t)(V >> 14) & (HV_TLB_SIZE - 1), 0)].tag != HV_TLB_INVALID) == (mode == 1), "and the TLB entry with HV_REVAL=1 only");
        }
        /* The process's own page becomes a global one, and is kept, in its TLB (1) or as a cached target alone (2): from then on
           a TLBI that names another ASID is about it too. */
        for (int mode = 1; mode < 3; mode++)
            for (int away = 0; away < 2; away++) {
                hv_knob[HV_K_REVAL] = mode;
                cpu.ttbr0_el1 = A;
                memset(cpu.pc_state->global_pages, 0, sizeof cpu.pc_state->global_pages);
                cpu.pc_state->global_lo = ~0ull, cpu.pc_state->global_hi = 0;
                *g = P | PAGE | AF | AP(1) | NG;
                hv_tlb_flush(&cpu);
                hv_mmu_access(&cpu, V, HV_ACC_READ, 0, &pa2);
                hv_ijc_fill(&cpu, &gb);
                uint64_t salt = cpu.ijc_salt[0];
                *g = P | PAGE | AF | AP(1);
                hv_tlb_flush_all(&cpu);
                CHECK(CACHED(salt), "a page that became global keeps its target");
                if (away) cpu.ttbr0_el1 = B, hv_tlb_switch_user(&cpu, A, B), hv_ijc_switch(&cpu);
                hv_tlb_flush_va_page(&cpu, V, 99);
                CHECK(!CACHED(salt), "until a TLBI that names another ASID");
                if (away) cpu.ttbr0_el1 = A, hv_tlb_switch_user(&cpu, B, A), hv_ijc_switch(&cpu);
                CHECK(cpu.tlb_r[hv_tlb_code((uint32_t)(V >> 14) & (HV_TLB_SIZE - 1), 0)].tag == HV_TLB_INVALID || away, "its TLB entry goes then too");
            }

        /* The same for one that is global and for execution only now, with no target cached: a read faults, the entry stays. */
        hv_knob[HV_K_REVAL] = 1;
        memset(cpu.pc_state->global_pages, 0, sizeof cpu.pc_state->global_pages);
        cpu.pc_state->global_lo = ~0ull, cpu.pc_state->global_hi = 0;
        *g = P | PAGE | AF | AP(1) | NG;
        hv_tlb_flush(&cpu);
        hv_mmu_access(&cpu, V, HV_ACC_READ, 0, &pa2);
        *g = P | PAGE | AF;
        hv_tlb_flush_all(&cpu);
        uint32_t gc = hv_tlb_code((uint32_t)(V >> 14) & (HV_TLB_SIZE - 1), 0);
        CHECK(cpu.tlb_x[gc] != HV_TLB_INVALID && cpu.tlb_r[gc].tag == HV_TLB_INVALID, "an entry left for execution only");
        cpu.ttbr0_el1 = B, hv_tlb_switch_user(&cpu, A, B), hv_ijc_switch(&cpu);
        *g = 0;
        hv_tlb_flush_va_page(&cpu, V, 99);
        cpu.ttbr0_el1 = A, hv_tlb_switch_user(&cpu, B, A), hv_ijc_switch(&cpu);
        CHECK(cpu.tlb_x[gc] == HV_TLB_INVALID, "goes by a TLBI that names another ASID, put aside or not");
        *g = P | PAGE | AF | AP(1) | NG;

        /* HV_PAGE_IDS: a page dropped for every process: all live ids' targets in it, no others, however many ids there were. */
        hv_knob[HV_K_REVAL] = 1;
        int ids = hv_knob[HV_K_PAGEIDS];
        hv_knob[HV_K_PAGEIDS] = 1;
        hv_tlb_flush(&cpu);
        enum { N = 700 }; /* more than HV_ASID_LOG */
        static uint64_t salts[N];
        for (int i = 0; i < N; i++) {
            cpu.ttbr0_el1 = ta | (uint64_t)(i + 1) << 48;
            hv_ijc_switch(&cpu);
            salts[i] = cpu.ijc_salt[0];
            for (int k = 0; k < 2; k++) {
                gb.va = V + ((uint64_t)k << 14) + 0x40, gb.pa = P + ((uint64_t)k << 14) + 0x40;
                if (k || i % 3) hv_ijc_fill(&cpu, &gb); /* some have none in the first page */
            }
        }
        for (int i = 0; i < N; i += 5) hv_ijc_drop_asid(&cpu, (uint16_t)(i + 1)); /* processes that are gone */
        int left[2] = {0}, had[2] = {0};
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < N; i++)
                for (int k = 0; k < 2; k++) {
                    gb.va = V + ((uint64_t)k << 14) + 0x40;
                    if (i % 5) (pass ? left : had)[k] += CACHED(salts[i]);
                }
            if (!pass) hv_ijc_drop_code_page(&cpu, V);
        }
        CHECK(had[0] > 300 && left[0] == 0, "every process's targets in the page go");
        CHECK(had[1] > 500 && left[1] == had[1], "and no others");
        uint32_t chain = 0, live = 0;
        for (uint32_t i = 0; i < 1u << HV_PAGE_IDS_BITS; i++)
            for (uint32_t at = cpu.pc_state->page_head[i]; at; at = cpu.pc_state->page_next[at - 1])
                if (((cpu.pc_state->ucode[at - 1] - 1) & 0xffffffffffull) == V >> 14) chain++;
        for (int i = 0; i < N; i++) live += i % 5 && i % 3;
        CHECK(chain == live, "ids that are gone leave the page's chain");
        /* In every address space, by a TLBI: the second page now. */
        hv_tlb_flush_va_page(&cpu, V + 0x4000, -1);
        for (int i = left[1] = 0; i < N; i++) gb.va = V + 0x4040, left[1] += i % 5 && CACHED(salts[i]);
        CHECK(left[1] == 0 && cpu.asid_cid[2] == salts[1] >> 48, "a TLBI for every address space drops them, and no ids");
        /* The ids run out: the set and its chains start over, and work as before. */
        cpu.next_cid = 0x10000;
        cpu.ttbr0_el1 = ta | 1000ull << 48;
        hv_ijc_switch(&cpu);
        uint32_t linked = 0;
        for (uint32_t i = 0; i < 1u << HV_PAGE_IDS_BITS; i++) linked += cpu.pc_state->page_head[i] != 0;
        gb.va = V + 0x40, gb.pa = P + 0x40;
        hv_ijc_fill(&cpu, &gb);
        int was_in = CACHED(cpu.ijc_salt[0]);
        if (!linked) hv_ijc_drop_code_page(&cpu, V);
        CHECK(!linked && was_in && !CACHED(cpu.ijc_salt[0]), "when the ids run out the chains start over");
        hv_knob[HV_K_PAGEIDS] = ids;
        {
        /* A process's own page that is global by the time its cached targets are checked: they stay, and from then on a TLBI
           that names another ASID is about them too. A big range with a global page in it has them checked whatever HV_REVAL
           says (0): at once for the running process, for another (away) when it runs next. HV_REVAL: so does one of everything. */
        const uint64_t P = PT_PA + 0xc0000, G = V + (8ull << 14);
        uint64_t *own = map(ta, 14, 48, V, 3, 0, 0), pa2;
        map(ta, 14, 48, G, 3, (P + (8ull << 14)) | PAGE | AF | AP(1), 0);
        static HvBlock gb;
        gb = (HvBlock){.va = V + 0x40, .pa = P + 0x40, .ram = &m.ram[m.nram - 1], .code = (uint32_t *)(uintptr_t)0x1234};
        for (int c = 0; c < 4; c++) {
            int away = c & 1, all = c >> 1;
            hv_knob[HV_K_REVAL] = all;
            cpu.ttbr0_el1 = A;
            memset(cpu.pc_state->global_pages, 0, sizeof cpu.pc_state->global_pages);
            cpu.pc_state->global_lo = ~0ull, cpu.pc_state->global_hi = 0;
            *own = P | PAGE | AF | AP(1) | NG;
            hv_tlb_flush(&cpu);
            hv_mmu_access(&cpu, V, HV_ACC_READ, 0, &pa2);
            if (!all) hv_mmu_access(&cpu, G, HV_ACC_READ, 0, &pa2); /* the global page that makes the range everyone's */
            hv_ijc_fill(&cpu, &gb);
            uint64_t salt = cpu.ijc_salt[0];
            *own = P | PAGE | AF | AP(1);
            if (away) cpu.ttbr0_el1 = B, hv_tlb_switch_user(&cpu, A, B), hv_ijc_switch(&cpu);
            if (all) hv_tlb_flush_all(&cpu);
            else hv_ijc_drop_range(&cpu, V, 1024ull << 14, 99);
            if (away) {
                cpu.ttbr0_el1 = A, hv_tlb_switch_user(&cpu, B, A), hv_ijc_switch(&cpu); /* checked here */
                cpu.ttbr0_el1 = B, hv_tlb_switch_user(&cpu, A, B), hv_ijc_switch(&cpu);
            }
            int kept = CACHED(salt);
            hv_tlb_flush_va_page(&cpu, V, 99);
            checks++;
            if (!kept || CACHED(salt)) printf("  FAIL a page that became global (%s, %s): its target %s\n", all ? "TLBI of everything" : "big range", away ? "switched out" : "running",
                                              kept ? "outlived a TLBI that names another ASID" : "was not kept"), failures++;
        }
        }
        /* HvPerCpu.fill_seen: a fill into a page whose bookkeeping (the (id, page) set, the filters) it did since they were
           last emptied skips it. Whatever empties them for the same id must make the next fill there do it again, or a drop
           that goes by them later misses the target: a page dropped by revalidation (same id, its host page forgotten), a
           page cached from another host page, and drops of the page that leave its bookkeeping (a TLBI by VA). With a second
           page filled in between, so that the page is not the last one filled (which last_fill alone used to cover). */
        {
            hv_knob[HV_K_REVAL] = 1;
            const uint64_t P = PT_PA + 0xc0000, P2 = P + (9ull << 14), Q = V + (1ull << 14);
            HvRam *rr = &m.ram[m.nram - 1];
            cpu.ttbr0_el1 = A;
            hv_tlb_flush(&cpu);
            uint64_t *pe = map(ta, 14, 48, V, 3, P | PAGE | AF | AP(1) | NG, 0);
            map(ta, 14, 48, Q, 3, (P + (1ull << 14)) | PAGE | AF | AP(1) | NG, 0);
            static HvBlock fp, fp2, fq, fp3, kb;
            fp = (HvBlock){.va = V + 0x40, .pa = P + 0x40, .ram = rr, .code = (uint32_t *)(uintptr_t)0x1234};
            fp2 = (HvBlock){.va = V + 0x1040, .pa = P2 + 0x1040, .ram = rr, .code = (uint32_t *)(uintptr_t)0x2234};
            fp3 = (HvBlock){.va = V + 0x40, .pa = P + 0x40, .ram = rr, .code = (uint32_t *)(uintptr_t)0x3234};
            fq = (HvBlock){.va = Q + 0x80, .pa = P + (1ull << 14) + 0x80, .ram = rr, .code = (uint32_t *)(uintptr_t)0x5678};
#define IN(b, s) ({ uint64_t t_ = (b).va ^ (s), *e_ = m.percpu[0].ijc + (size_t)((b).flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(t_) * 2; e_[0] == t_ || e_[2] == t_; })
            hv_ijc_fill(&cpu, &fp), hv_ijc_fill(&cpu, &fq);
            uint64_t salt = cpu.ijc_salt[0];
            *pe = P2 | PAGE | AF | AP(1) | NG; /* P's VA mapped elsewhere */
            hv_tlb_flush_all(&cpu);
            CHECK(!IN(fp, salt) && IN(fq, salt) && cpu.ijc_salt[0] == salt, "fill_seen: revalidation drops the remapped page's target, keeps the other, and the id");
            *pe = P | PAGE | AF | AP(1) | NG;
            hv_ijc_fill(&cpu, &fp), hv_ijc_fill(&cpu, &fq); /* the same page, id and host page as before its drop */
            *pe = P2 | PAGE | AF | AP(1) | NG;
            hv_tlb_flush_all(&cpu);
            CHECK(!IN(fp, salt) && IN(fq, salt) && cpu.ijc_salt[0] == salt, "fill_seen: a target cached again after its page's drop goes at the next one");
            /* From another host page: the page's targets from the first go. */
            *pe = P | PAGE | AF | AP(1) | NG;
            hv_ijc_fill(&cpu, &fp), hv_ijc_fill(&cpu, &fq), hv_ijc_fill(&cpu, &fp2);
            CHECK(!IN(fp, salt) && IN(fp2, salt) && IN(fq, salt), "fill_seen: a page cached from another host page drops what it had from the first");
            /* A TLBI by VA and ASID drops the page's targets and leaves its bookkeeping: a fill after it may skip that, and the
               next such TLBI still finds the page. */
            hv_ijc_fill(&cpu, &fp), hv_ijc_fill(&cpu, &fq);
            for (int i = 0; i < 3; i++) {
                hv_tlb_flush_va_asid(&cpu, V, 7);
                CHECK(!IN(fp, salt) && IN(fq, salt), "fill_seen: a TLBI by VA drops the page's target, every time");
                hv_ijc_fill(&cpu, &fq), hv_ijc_fill(&cpu, &fp);
                CHECK(IN(fp, salt), "fill_seen: and it is cached again");
            }
            /* The kernel's: a TLBI by VA goes by the keyed filter. */
            const uint64_t KP = 0xffffff8000000000ull + (5ull << 14);
            kb = (HvBlock){.va = KP + 0x100, .flags = HV_BLOCK_EL1, .code = (uint32_t *)(uintptr_t)0x4444};
            static HvBlock kq;
            kq = (HvBlock){.va = KP + (1ull << 14) + 0x100, .flags = HV_BLOCK_EL1, .code = (uint32_t *)(uintptr_t)0x4448};
            for (int i = 0; i < 3; i++) {
                hv_ijc_fill(&cpu, &kb), hv_ijc_fill(&cpu, &kq);
                uint64_t ks = cpu.ijc_salt[1];
                CHECK(IN(kb, ks) && IN(kq, ks), "fill_seen: kernel targets cached");
                hv_tlb_flush_va(&cpu, KP);
                CHECK(!IN(kb, ks) && IN(kq, ks) && cpu.ijc_salt[1] == ks, "fill_seen: a kernel TLBI by VA drops the page's target, every time");
            }
            /* The dispatcher's fill of a block cached already in way 0 changes nothing; of another block at the VA it does
               (way 0 to way 1), and one of the block in way 1 brings it back to way 0. */
            uint64_t pa3;
            CHECK(hv_mmu_access(&cpu, V, HV_ACC_EXEC, 0, &pa3) == 0 && hv_tlb_maps_block(&cpu, &fp), "fill_at: the page is in the TLB for execution");
            uint64_t *e = m.percpu[0].ijc + (size_t)hv_ijc_index(fp.va ^ salt) * 2;
            hv_ijc_fill(&cpu, &fp);
            int filled = hv_ijc_fill_entered(&cpu, &fp, fp.va);
            CHECK(filled == 1 && e[0] == (fp.va ^ salt) && e[1] == 0x1234, "fill_at: a cached block stays as it is");
            filled = hv_ijc_fill_entered(&cpu, &fp3, fp3.va);
            CHECK(filled == 1 && e[0] == (fp.va ^ salt) && e[1] == 0x3234, "fill_at: another block at the VA takes its place");
            filled = hv_ijc_fill_entered(&cpu, &fp, fp.va);
            CHECK(filled == 1 && e[0] == (fp.va ^ salt) && e[1] == 0x1234, "fill_at: and gives it back");
            static HvBlock fo; /* another VA in the same set (A ^ 0x80008 leaves the index as it is: see test_ijc) */
            fo = (HvBlock){.va = fp.va ^ 0x80008, .code = (uint32_t *)(uintptr_t)0x6666};
            hv_ijc_fill(&cpu, &fo);
            CHECK(e[0] == (fo.va ^ salt) && e[2] == (fp.va ^ salt) && e[3] == 0x1234, "fill_at: a target of the same set in way 0, ours in way 1");
            filled = hv_ijc_fill_entered(&cpu, &fp, fp.va);
            CHECK(filled == 1 && e[0] == (fp.va ^ salt) && e[1] == 0x1234 && e[2] == (fo.va ^ salt), "fill_at: the block in way 1 comes back to way 0");
            hv_tlb_flush_va_asid(&cpu, V, 7);
            CHECK(!IN(fp, salt), "fill_at: it goes with a TLBI of its page");
#undef IN
        }
        hv_knob[HV_K_REVAL] = knob;
    }

    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
