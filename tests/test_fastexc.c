/* Exceptions, returns and timer registers on the light paths (core/light.c) against the same through the full helper:
   each program of fastexc_programs.S runs both ways and must leave the same CPU, SIMD registers included.
   `test_fastexc bench` times them. */
#include "harness.h"

#include <mach/mach_time.h>
#include <stdlib.h>

#include "mmu.h"
#include "translate.h"

extern const char fe_begin[], fe_finish[], fe_end[];
extern const char fe_syscalls[], fe_ksvc[], fe_pstate[], fe_el1t[], fe_excl[], fe_irq_eret[], fe_timer[], fe_timer_regs[], fe_tval[];

#define KVA 0xfffffe0000400000ull
#define UVA 0x0000000100400000ull
#define KDATA 0xfffffe0000800000ull
#define KACK 0xfffffe0000900000ull
#define ACK_PA 0x20000000ull
#define PT_PA 0x40000000ull

static HvMachine m;
static uint8_t *data;
static uint64_t *pt;
static int pt_next, failures, checks;
static uint64_t root0, root1;
static uint8_t levels[32];

static void check(const char *prog, const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        printf("  %s: %s = %llx, expected %llx\n", prog, what, (unsigned long long)got, (unsigned long long)want);
        failures++;
    }
}

static uint64_t pt_alloc(void) { return PT_PA + 16384ull * (uint64_t)pt_next++; }

static void map(uint64_t root, uint64_t va, uint64_t pa, uint64_t attr) {
    uint64_t table = root;
    for (int level = 0; level < 3; level++) {
        uint64_t *e = &pt[(table - PT_PA) / 8 + ((va >> (14 + 11 * (3 - level))) & (level ? 0x7ff : 1))];
        if (!(*e & 1)) *e = pt_alloc() | 3;
        table = *e & 0x0000ffffffffc000ull;
    }
    pt[(table - PT_PA) / 8 + ((va >> 14) & 0x7ff)] = pa | 3 | 3u << 8 | 1u << 10 | attr;
}

static void ack_write(void *opaque, uint64_t off, uint64_t val, unsigned size) {
    (void)opaque, (void)off, (void)val, (void)size;
    m.percpu[0].irq_line = 0;
}

/* The virtual timer on the FIQ line, as devices/timer.c and the GIC have it. */
static uint64_t tick(HvMachine *mm, HvCpu *cpu) {
    uint64_t now = mach_absolute_time() - cpu->cntvoff;
    int on = (cpu->cntv_ctl & 3) == 1, fired = on && now >= cpu->cntv_cval;
    levels[27] = (uint8_t)fired;
    mm->percpu[0].fiq_line = fired;
    return on && !fired ? cpu->cntv_cval + cpu->cntvoff : 0;
}

static int span; /* SCTLR_EL1.SPAN and DSSBS for the next run */

static int run(const char *prog, int knob, uint64_t x0, HvCpu *cpu) {
    hv_knob_set(&m, "HV_FAST_EXC", knob);
    static HvCpu init;
    seed_cpu(&init, 9, KDATA + 0x3000);
    hv_cpu_reset(cpu, &m);
    memcpy(cpu->x, init.x, sizeof cpu->x);
    memcpy(cpu->v, init.v, sizeof cpu->v);
    cpu->sp = init.sp;
    cpu->x[0] = x0;
    cpu->x[17] = KDATA;
    cpu->x[19] = KACK;
    cpu->x[27] = KVA - UVA;
    cpu->cpacr_el1 = 3u << 20;
    cpu->mair_el1 = 0xff;
    cpu->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32; /* 16 KB granule in both halves */
    cpu->ttbr0_el1 = root0 | 5ull << 48;
    cpu->ttbr1_el1 = root1;
    cpu->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    cpu->sctlr_el1 &= ~(1ull << 23 | 1ull << 44);
    if (span) cpu->sctlr_el1 |= 1ull << 23 | 1ull << 44;
    hv_tlb_flush(cpu);
    cpu->pc = KVA + (uint64_t)(prog - fe_begin);
    m.stop_pc = KVA + (uint64_t)(fe_end - fe_begin);
    int r = hv_run(cpu);
    if (r == HV_EXIT_HALT) return 0;
    printf("  dispatcher returned %d at %llx, esr %llx far %llx\n", r, (unsigned long long)cpu->pc,
           (unsigned long long)cpu->esr_el1, (unsigned long long)cpu->far_el1);
    failures++;
    return 1;
}

static HvCpu full, light;

/* Both ways, the same CPU at the end (but for `skip`, registers that hold times). Leaves it in `light`. */
static int both(const char *name, const char *prog, uint64_t x0, uint32_t skip) {
    int irq = m.percpu[0].irq_line;
    if (run(prog, 0, x0, &full)) return 1;
    m.percpu[0].irq_line = irq;
    if (run(prog, 7, x0, &light)) return 1;
    checks++;
    for (int i = 0; i < 31; i++)
        if (skip >> i & 1) full.x[i] = light.x[i];
    if (compare_cpus(name, &full, &light)) failures++;
    check(name, "EL", light.el, full.el);
    check(name, "SPSel", light.spsel, full.spsel);
    check(name, "SP_EL0", light.sp_el0, full.sp_el0);
    check(name, "SPSR", light.spsr_el1, full.spsr_el1);
    check(name, "ELR", light.elr_el1, skip >> 21 & 1 ? light.elr_el1 : full.elr_el1);
    check(name, "ESR", light.esr_el1, full.esr_el1);
    check(name, "DAIF", light.daif, full.daif);
    check(name, "PSTATE", light.pstate_extra, full.pstate_extra);
    check(name, "monitor", light.excl_addr, full.excl_addr);
    return 0;
}

static void bench(const char *name, const char *prog, uint64_t n, int knobs) {
    printf("%-22s", name);
    for (int k = 0; k <= knobs; k += knobs) {
        double best = 1e9;
        for (int i = 0; i < 9; i++) {
            uint64_t t0 = mach_absolute_time();
            if (run(prog, k, n, &light)) return;
            double ns = (double)(mach_absolute_time() - t0) * 125 / 3 / (double)n;
            if (ns < best) best = ns;
        }
        printf("  HV_FAST_EXC=%d %7.1f ns", k, best);
        if (!knobs) break;
    }
    printf("\n");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (hv_machine_init(&m, 8 << 20) != 0) return 1;
    m.chain = 1;
    data = aligned_alloc(16384, 16384);
    pt = aligned_alloc(16384, 16384 * 32);
    memset(data, 0, 16384);
    memset(pt, 0, 16384 * 32);
    size_t len = (size_t)(fe_finish - fe_begin);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)fe_begin, len, (void *)fe_begin, 1);
    hv_machine_add_ram(&m, 0x30000000, 16384, data, 0);
    hv_machine_add_ram(&m, PT_PA, 16384 * 32, pt, 0);
    hv_machine_add_mmio(&m, ACK_PA, 0x4000, &m, NULL, ack_write, "irq ack");
    root0 = pt_alloc(), root1 = pt_alloc();
    for (uint64_t off = 0; off < len; off += 16384) {
        map(root1, KVA + off, (uint64_t)(uintptr_t)fe_begin + off, 2u << 6);
        map(root0, UVA + off, (uint64_t)(uintptr_t)fe_begin + off, 3u << 6 | 1u << 11);
    }
    map(root1, KDATA, 0x30000000, 0);
    map(root1, KACK, ACK_PA, 0);
    m.tick = m.timer_tick = tick;
    m.percpu[0].ppi_level = levels;

    if (argc > 1) {
        int knobs = argc > 2 ? atoi(argv[2]) : 7;
        bench("SVC + ERET, EL0", fe_syscalls, 2000000, knobs);
        bench("SVC + ERET, EL1", fe_ksvc, 2000000, knobs);
        bench("MSR CNTV_TVAL", fe_tval, 2000000, knobs);
        return failures != 0;
    }

    for (span = 0; span < 2; span++) {
        if (!both("syscalls", fe_syscalls, 1000, 0)) {
            check("syscalls", "count", light.x[24], 1001);
            check("syscalls", "PAN at EL1", light.x[23], span ? 0 : 1u << 22);
            check("syscalls", "SPSR", light.x[22], 0x60000000); /* EL0t, Z C */
        }
        if (!both("ksvc", fe_ksvc, 1000, 0)) check("ksvc", "count", light.x[24], 1001);
        if (!both("pstate", fe_pstate, 0, 0)) {
            check("pstate", "NZCV", light.x[0], 0xa0000000);
            check("pstate", "DIT", light.x[1], 1u << 24);
            check("pstate", "SSBS", light.x[2], 1u << 12);
            check("pstate", "SP", light.x[3], KDATA);
            check("pstate", "SP_EL0 after", light.sp_el0, KDATA + 32);
            check("pstate", "NZCV after a call", light.x[4], 0xa0000000);
            check("pstate", "SVC number", light.x[8], 0xffff);
            check("pstate", "count", light.x[24], 3);
        }
        if (!both("el1t", fe_el1t, 0, 0)) {
            check("el1t", "SP", light.x[0], KDATA);
            check("el1t", "SPSel", light.x[1], 0);
            check("el1t", "PAN", light.x[2], 1u << 22);
            check("el1t", "NZCV", light.x[3], 0x60000000);
            check("el1t", "DAIF", light.x[4], 0x3c0);
            check("el1t", "SP after a call", light.x[5], KDATA);
            check("el1t", "SP at EL1h", light.x[11], KDATA + 0x3000);
            check("el1t", "PAN clear", light.x[12], 0);
            check("el1t", "DAIF part", light.x[14], 0xc0);
        }
        if (!both("excl", fe_excl, 0, 0)) {
            check("excl", "STXR alone", light.x[1], 0);
            check("excl", "after an exception", light.x[2], 1);
            check("excl", "after a return", light.x[3], 1);
        }
        m.percpu[0].irq_line = 1;
        if (!both("irq_eret", fe_irq_eret, 0, 0)) {
            check("irq_eret", "taken once, before the target ran", light.x[3], 0x100);
            check("irq_eret", "ELR", light.x[1], light.x[2]);
            check("irq_eret", "the target ran once", light.x[0], 1);
        }
        m.percpu[0].irq_line = 0;
        m.stats_interval = 1000000;
        for (int k = 0; k < 8; k += 7) {
            uint64_t f0 = m.percpu[0].hot.fr_fail[3];
            if (run(fe_timer, k, 0, &light)) continue;
            check("timer", "FIQ taken", light.x[24] >> 16, 1);
            check("timer", "within 100 ms (a busy host)", light.x[1] < 2400000, 1);
            if (k && !getenv("HV_NO_FAST_RESUME")) check("timer", "at most one trip out for it", m.percpu[0].hot.fr_fail[3] - f0 <= 1, 1);
        }
        m.stats_interval = 0;
        if (!both("timer_regs", fe_timer_regs, 50, 1u << 14 | 1u << 16 | 1u << 9)) {
            check("timer_regs", "on", light.x[1], 1);
            check("timer_regs", "no line", light.x[2], 0);
            check("timer_regs", "due", light.x[3], 5);
            check("timer_regs", "line", light.x[4], 0x40);
            check("timer_regs", "masked", light.x[5], 7);
            check("timer_regs", "line dropped", light.x[8], 0);
            check("timer_regs", "line back", light.x[10], 0x40);
            check("timer_regs", "CVAL", light.x[11], ~0ull);
            check("timer_regs", "not due", light.x[12], 1);
            check("timer_regs", "line dropped by CVAL", light.x[13], 0);
            check("timer_regs", "TVAL", light.x[14] - 0x100000 < 2400000, 1);
            check("timer_regs", "CTL in a kept register", light.x[28], 1);
        }
    }
    printf("fast exceptions: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
