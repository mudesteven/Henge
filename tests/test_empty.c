// No guest address may hit an empty TLB entry. A load from 0x8080808080808080 did (the tag of an empty entry was that value, in
// the slot it names too), and went to a host address made of the entry's addend: a guest program could end all of Henge.
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "translate.h"

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 20)
#define RAM_PA 0x90000000ull
#define PG 16384u
#define CODE 0x100000000ull /* page 0: the instructions; 1: the vectors */
#define RO (0x140000000ull + ((uint64_t)HV_TLB_NAMES(HV_TLB_INVALID) << 14)) /* a page one may only read, in the slot the empty tag names */
#define RW (RO + 0x20000000ull) /* and one to write */
#define STOP (CODE + 0x800)

static uint8_t *pt, *mem;
static uint64_t pt_next = PG;
static HvMachine m;
static HvCpu cpu;
static int checks, failures;

static sigjmp_buf crashed;
static int resumed;
/* As Henge's own handler (host/vm.c): an empty site that a rotated check let through (HV_SITE_ROT) goes on to the exact lookup. */
static void on_crash(int sig, siginfo_t *info, void *ctx) {
    ucontext_t *uc = ctx;
    uint64_t pc = uc->uc_mcontext->__ss.__pc, rx = (uint64_t)(uintptr_t)m.jit.base;
    if ((uint64_t)(uintptr_t)info->si_addr != pc && pc >= rx + 16 && pc < rx + (uint64_t)m.jit.capacity * 4) {
        uint64_t to = hv_site_fault_resume(pc);
        if (to) {
            resumed++;
            uc->uc_mcontext->__ss.__pc = to;
            return;
        }
    }
    siglongjmp(crashed, sig);
}

static void map(uint64_t va, uint64_t pa, uint64_t bits) {
    uint64_t table = PT_PA;
    for (int level = 0; level < 3; level++) {
        uint64_t *e = (uint64_t *)(pt + (table - PT_PA)) + ((va >> (14 + 11 * (3 - level))) & 0x7ff);
        if (!(*e & 1)) *e = (PT_PA + pt_next) | 3, pt_next += PG;
        table = *e & 0x0000ffffffffc000ull;
    }
    ((uint64_t *)(pt + (table - PT_PA)))[(va >> 14) & 0x7ff] = pa | 3 | 3u << 8 | 1u << 10 | bits;
}

static const struct { const char *name; uint32_t w[4]; int store; } insns[] = {
    {"ldr x0, [x1]", {0xf9400020}, 0}, {"str x0, [x1]", {0xf9000020}, 1}, {"ldrb w0, [x1]", {0x39400020}, 0}, {"strb w0, [x1]", {0x39000020}, 1},
    {"ldr x0, [x1, #8]", {0xf9400420}, 0}, {"str x0, [x1, #8]!", {0xf8008c20}, 1}, {"ldr x0, [x1], #8", {0xf8408420}, 0},
    {"ldp x0, x2, [x1]", {0xa9400820}, 0}, {"stp x0, x2, [x1]", {0xa9000820}, 1}, {"ldr q0, [x1]", {0x3dc00020}, 0}, {"str q0, [x1]", {0x3d800020}, 1},
    {"ldp q0, q2, [x1]", {0xad400820}, 0}, {"stp q0, q2, [x1]", {0xad000820}, 1}, {"ld1 {v0.16b-v3.16b}, [x1]", {0x4c402020}, 0}, {"st1 {v0.16b-v3.16b}, [x1]", {0x4c002020}, 1},
    {"ldar x0, [x1]", {0xc8dffc20}, 0}, {"stlr x0, [x1]", {0xc89ffc20}, 1}, {"ldarb w0, [x1]", {0x08dffc20}, 0}, {"ldxr x0, [x1]", {0xc85f7c20}, 0},
    {"cas x0, x2, [x1]", {0xc8a07c22}, 1}, {"ldadd x0, x2, [x1]", {0xf8200022}, 1}, {"ldtr x0, [x1]", {0xf8400820}, 0}, {"sttr x0, [x1]", {0xf8000820}, 1},
    {"dc zva, x1", {0xd50b7421}, 1}, {"ldr x0, [x1]; ldr x2, [x1, #4080]", {0xf9400020, 0xf947f822}, 0}, {"str x0, [x1, #8]; str x2, [x1, #4080]", {0xf9000420, 0xf907f822}, 1},
    {"stp x0, x1, [sp]; stp x2, x3, [sp, #16]; ldr x4, [sp]; ldr x5, [sp, #24]", {0xa90007e0, 0xa9010fe2, 0xf94003e4, 0xf9400fe5}, 1}, /* HV_STACK */
    {"ldp x0, x1, [sp]; ldp x2, x3, [sp, #16]; ldr x4, [sp]; ldr x5, [sp, #24]", {0xa94007e0, 0xa9410fe2, 0xf94003e4, 0xf9400fe5}, 0},
};

/* What the check in translated code lets hit, for every length and form: not in the slot of any empty entry. */
static int can_hit(const char *when) {
    int bad = 0;
    for (uint32_t c = 0; c < HV_TLB_CODES; c++)
        for (int w = 0; w < 2; w++) {
            uint64_t tag = (w ? cpu.tlb_w : cpu.tlb_r)[c].tag;
            if (((tag + HV_TLB_ADJ) & (PG - 1)) == 0) continue; /* a page's */
            uint64_t lo = tag - HV_TLB_REACH, hi = tag + PG + 2 * HV_TLB_ADJ;
            for (uint64_t p = lo >> 14; p <= hi >> 14; p++) bad += (p & (HV_TLB_SIZE - 1)) == (c & (HV_TLB_SIZE - 1));
        }
    checks++;
    if (bad) printf("  FAIL %s: %d empty entries can be hit\n", when, bad), failures++;
    return bad;
}

static int near_tags(int w) { /* are there tags of pages in the slot the empty tag names? */
    return (((w ? cpu.tlb_w : cpu.tlb_r)[hv_tlb_code(HV_TLB_NAMES(HV_TLB_INVALID), 0)].tag + HV_TLB_ADJ) & (PG - 1)) == 0;
}

static void want(int ok, const char *what) {
    checks++;
    if (!ok) printf("  FAIL %s\n", what), failures++;
}

static void setup(int el, int pan, int mmu) {
    hv_cpu_reset(&cpu, &m);
    cpu.cpacr_el1 = 3u << 20;
    cpu.mair_el1 = 0xff;
    cpu.tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32 | 3ull << 37; /* both halves, top bytes ignored */
    cpu.ttbr0_el1 = PT_PA | 1ull << 48;
    cpu.ttbr1_el1 = PT_PA;
    if (mmu) cpu.sctlr_el1 |= 1;
    cpu.sctlr_el1 |= 1u << 2 | 1u << 12 | 1u << 14;
    cpu.vbar_el1 = CODE + PG;
    cpu.el = (uint32_t)el, cpu.daif = 0;
    cpu.pstate_extra = pan ? HV_PSTATE_PAN : 0;
    hv_tlb_flush(&cpu);
}

int main(void) {
    if (hv_machine_init(&m, 64 << 20) != 0) return 1;
    pt = aligned_alloc(PG, PT_SIZE), mem = aligned_alloc(PG, 4 * PG);
    memset(pt, 0, PT_SIZE), memset(mem, 0, 4 * PG);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_machine_add_ram(&m, RAM_PA, 4 * PG, mem, 0);
    m.stats_interval = 1000000;
    stack_t own = {.ss_sp = malloc(1 << 20), .ss_size = 1 << 20}; /* a block's SP is the guest's */
    sigaltstack(&own, NULL);
    struct sigaction sa = {.sa_sigaction = on_crash, .sa_flags = SA_ONSTACK | SA_SIGINFO};
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);

    /* Every way an entry becomes empty. */
    setup(0, 0, 1);
    can_hit("all flushed at once");
    for (uint32_t c = 0; c < HV_TLB_CODES; c++) hv_tlb_clear(&cpu, c);
    can_hit("cleared one by one");
    for (int k = 0; k < 4; k++) {
        for (uint32_t c = 0; c < HV_TLB_CODES; c++) {
            uint64_t va = (uint64_t)(c & (HV_TLB_SIZE - 1)) << 14;
            HvTlbEntry e = {va - HV_TLB_ADJ, va - HV_TLB_ADJ, 0, (int64_t)(uintptr_t)mem - (int64_t)va};
            e.exec_tag = hv_exec_key(va, e.addend);
            if (k & 1) e.read_tag = HV_TLB_INVALID;
            if (k & 2) e.write_tag = HV_TLB_INVALID;
            hv_tlb_set(&cpu, c, e);
            HvTlbEntry g = hv_tlb_get(&cpu, c);
            if (memcmp(&g, &e, sizeof e)) printf("  FAIL an entry does not come back as it was put\n"), failures++, c = HV_TLB_CODES;
        }
        can_hit("in part");
    }
    hv_tlb_protect_code(&cpu, mem);
    for (uint32_t c = 0; c < HV_TLB_CODES; c++) {
        uint64_t va = (uint64_t)(c & (HV_TLB_SIZE - 1)) << 14;
        hv_tlb_set(&cpu, c, (HvTlbEntry){va - HV_TLB_ADJ, va - HV_TLB_ADJ, HV_TLB_INVALID, (int64_t)(uintptr_t)mem - (int64_t)va});
    }
    hv_tlb_protect_code(&cpu, mem);
    can_hit("a page became code");
    for (uint64_t va = 0; va < (uint64_t)HV_TLB_SIZE << 14; va += PG) {
        int wait = 0;
        hv_tlbi_drop_remote_va(&cpu, va, -1, &wait);
        if (wait) hv_tlbi_drop_over(&cpu, wait);
    }
    can_hit("a TLBI of another CPU's");
    for (uint32_t k = 0; k < 8; k++) { /* and one about the very addresses, with nothing there */
        int wait = 0;
        hv_tlbi_drop_remote_va(&cpu, HV_TLB_INVALID + k * PG - 4 * PG, -1, &wait);
        if (wait) hv_tlbi_drop_over(&cpu, wait);
        hv_tlbi_drop_remote_va(&cpu, HV_TLB_INVALID2 + k * PG - 4 * PG, -1, &wait);
    }
    can_hit("a TLBI of the empty tags' own pages");

    /* Entries that lose a tag and keep the rest. */
    uint64_t pa;
    HvRam *ram = hv_ram_lookup(&m, RAM_PA);
    map(RW, RAM_PA + 3 * PG, 1u << 6);
    setup(0, 0, 1);
    want(!hv_mmu_access(&cpu, RW, HV_ACC_WRITE, 0, &pa) && near_tags(1), "a page to write is in the slot");
    hv_tlb_protect_code_page(&cpu, ram, 3);
    want(near_tags(0) && !near_tags(1), "the page became code: only the write tag went");
    can_hit("a page became code, by its hints");
    setup(0, 0, 1);
    hv_mmu_access(&cpu, RW, HV_ACC_WRITE, 0, &pa);
    hv_tlb_switch_user(&cpu, cpu.ttbr0_el1, PT_PA | 2ull << 48), cpu.ttbr0_el1 = PT_PA | 2ull << 48;
    can_hit("a process switch");
    ram->code_pages[3] = 1;
    hv_tlb_switch_user(&cpu, cpu.ttbr0_el1, PT_PA | 1ull << 48), cpu.ttbr0_el1 = PT_PA | 1ull << 48;
    ram->code_pages[3] = 0;
    want(near_tags(0) && !near_tags(1), "back, and the page is code by now: only the write tag went");
    can_hit("a page became code while its process was away");
    int reval = hv_knob[HV_K_REVAL];
    hv_knob[HV_K_REVAL] = 1;
    setup(0, 0, 1);
    hv_mmu_access(&cpu, RW, HV_ACC_WRITE, 0, &pa);
    map(RW, RAM_PA + 3 * PG, 0); /* to execute only */
    hv_tlb_flush_all(&cpu);
    want(!near_tags(0) && !near_tags(1) && cpu.tlb_x[hv_tlb_code(HV_TLB_NAMES(HV_TLB_INVALID), 0)] != HV_TLB_INVALID, "checked again: only the exec tag stays");
    can_hit("checked again (HV_REVAL)");
    hv_knob[HV_K_REVAL] = reval;

    /* And the instructions themselves: a fault for the guest. */
    uint32_t *code = (uint32_t *)mem;
    static const int64_t at[] = {-4096, -4080, -64, -16, -15, -8, -1, 0, 1, 7, 8, 15, 16, 128, 4096, 0x3f00, 0x3f60, 0x3f70, 0x3f78, 0x3f7f, 0x3f80, 16368, 16383, 16384, 16399, 16414};
    static const uint64_t bases[] = {HV_TLB_INVALID, HV_TLB_INVALID2, HV_TLB_INVALID << HV_TLB_PAGE_BITS /* the page with that number, if its top bits are lost (HvSite) */};
    for (int knobs = 0; knobs < 2; knobs++) {
        hv_knob[HV_K_GROUPS] = hv_knob[HV_K_RECHECK] = knobs;
        for (int i = 0; i < (int)(sizeof insns / sizeof insns[0]); i++) {
            hv_flush_blocks(&m);
            map(CODE, RAM_PA, 2u << 6), map(CODE + PG, RAM_PA + PG, 2u << 6), map(RO, RAM_PA + 2 * PG, 3u << 6);
            for (int k = 0; k < 4; k++) code[k] = insns[i].w[k] ? insns[i].w[k] : 0xd503201fu;
            code[4] = 0xd61f0280u; /* br x20 */
            for (int way = 0; way < 5; way++) /* EL0; EL0 with a page to read only in the slot; EL1; with PAN; with the MMU off */
                for (int b = 0; b < 3; b++)
                    for (int k = 0; k < (int)(sizeof at / sizeof at[0]); k++) {
                        uint64_t va = bases[b] + (uint64_t)at[k], vec = CODE + PG + (way < 2 ? 0x400 : 0x200);
                        volatile int sig = sigsetjmp(crashed, 1);
                        checks++;
                        if (sig) {
                            printf("  FAIL %s at %llx (way %d): signal %d in Henge itself; the rest is not tried\n", insns[i].name, (unsigned long long)va, way, sig);
                            return 1;
                        }
                        setup(way >= 2, way == 3, way < 4);
                        if (way == 1) hv_mmu_access(&cpu, RO, HV_ACC_READ, 0, &pa);
                        m.stop_pc = way == 4 ? RAM_PA + 0x800 : STOP;
                        m.stop_pc2 = way == 4 ? RAM_PA + PG + 0x200 : vec;
                        if (way == 4) cpu.vbar_el1 = RAM_PA + PG;
                        cpu.x[1] = cpu.sp = va, cpu.x[20] = m.stop_pc;
                        cpu.pc = way == 4 ? RAM_PA : CODE;
                        int r = hv_run(&cpu);
                        if (way == 4) continue; /* no translation: whatever is there, as long as it is not ours */
                        uint32_t ec = (uint32_t)(cpu.esr_el1 >> 26) & 63;
                        int64_t off = (int64_t)(cpu.far_el1 - va);
                        if (r != HV_EXIT_HALT || cpu.pc != vec || ec != (way < 2 ? 0x24u : 0x25u) || off < -64 || off > 4096) {
                            if (failures < 20) printf("  FAIL %s at %llx (way %d): run %d, pc %llx, esr %llx, far %llx, want a data abort\n", insns[i].name, (unsigned long long)va, way, r,
                                   (unsigned long long)cpu.pc, (unsigned long long)cpu.esr_el1, (unsigned long long)cpu.far_el1);
                            failures++;
                        }
                    }
        }
    }
    /* Running code there. */
    for (int el = 0; el < 2; el++)
        for (int b = 0; b < 3; b++)
            for (uint64_t off = 0; off < 2 * PG; off += PG / 4) {
                setup(el, 0, 1);
                m.stop_pc = STOP, m.stop_pc2 = CODE + PG + (el ? 0x200 : 0x400);
                cpu.x[20] = bases[b] + off;
                code[0] = 0xd61f0280u;
                hv_flush_blocks(&m);
                cpu.pc = CODE;
                checks++;
                if (sigsetjmp(crashed, 1) || hv_run(&cpu) != HV_EXIT_HALT || cpu.pc != m.stop_pc2 || (cpu.esr_el1 >> 26 & 63) != (el ? 0x21u : 0x20u))
                    printf("  FAIL a branch to %llx at EL%d\n", (unsigned long long)(bases[b] + off), el), failures++;
            }
    if (hv_knob[HV_K_SITEROT]) printf("  empty sites let through and taken to the lookup (HV_SITE_ROT): %d\n", resumed);
    printf("empty TLB entries: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
