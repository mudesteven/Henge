/* A CPU that does TLBIs, and leaves its block early after one (another CPU's was done while it waited, or its own was of the
   page it runs), goes on right after it: every instruction around it runs once, with the flags, the exclusive monitor and
   the exception state it had. And no interrupt or wakeup is lost meanwhile. Four CPUs do TLBIs of the page that all run
   code from, or of a data page, between counters, exclusives, SVCs and WFIs; a "device" raises interrupts at random
   moments and times them. There is no kicker here: a kick that is lost stays lost, and stops its CPU or its interrupt. */
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define ACK 0xa0000000ull
#define PAGE 16384u
#define VA 0xffff000040000000ull /* page 0: code, 1: data, 2: the device. The kernel's half: SVC and ERET go on without the dispatcher only there */
#define CPUS 4

__asm__(
    ".arch armv8.4-a\n .text\n .p2align 11\n"
    /* x5: the TLBI's operand, x10: this CPU's words {rounds, interrupts, mismatches, done}, x11: {stop, shared count}, x22: ack register,
       x25: rounds between WFIs, less one */
    "_i_code:\n 1:\n"
    " add x1, x1, #1\n tlbi vae1is, x5\n add x2, x2, #1\n dsb ish\n add x3, x3, #1\n"
    " cmp x1, x2\n ccmp x2, x3, #0, eq\n cinc x9, x9, ne\n"
    /* flags over a TLBI: N, C and V of a subtraction */
    " subs x6, xzr, x1\n mrs x7, nzcv\n subs x6, xzr, x1\n tlbi vae1is, x5\n mrs x8, nzcv\n cmp x7, x8\n cinc x9, x9, ne\n"
    /* memory over a TLBI */
    " ldr x6, [x10]\n add x6, x6, #1\n tlbi vae1is, x5\n str x6, [x10]\n cmp x6, x1\n cinc x9, x9, ne\n"
    /* a count that all share, with the TLBI inside the exclusive pair */
    " 2: ldaxr x6, [x12]\n add x6, x6, #1\n tlbi vae1is, x5\n stlxr w7, x6, [x12]\n cbnz w7, 2b\n"
    /* the handler does one too */
    " svc #0\n cmp x24, x1\n cinc x9, x9, ne\n"
    /* one with interrupts masked, then what is pending is taken */
    " msr daifset, #2\n tlbi vae1is, x5\n mov x7, x20\n isb\n mov x8, x20\n msr daifclr, #2\n isb\n cmp x7, x8\n cinc x9, x9, ne\n"
    /* asleep with interrupts masked till one is pending, then without */
    " tst x1, x25\n b.ne 3f\n msr daifset, #2\n wfi\n msr daifclr, #2\n wfi\n 3:\n"
    " str x9, [x10, #16]\n ldr x6, [x11]\n cbz x6, 1b\n mov x6, #1\n str x6, [x10, #24]\n 4: wfi\n b 4b\n"
    /* One CPU does TLBIs that wait for the others, stays in its block, and then only an interrupt gets it on: nobody else
       kicks it. One that came while it waited, in the SVC's handler or after, must still be taken. */
    "_i_one:\n 1:\n add x1, x1, #1\n svc #0\n add x2, x2, #1\n tlbi vae1is, x5\n add x3, x3, #1\n 2: ldr x6, [x10, #8]\n cmp x6, x1\n b.lo 2b\n"
    " str x1, [x10]\n ldr x6, [x11]\n cbz x6, 1b\n mov x6, #1\n str x6, [x10, #24]\n 3: b 3b\n"
    "_i_stay:\n mov x6, #1\n str x6, [x10, #24]\n 1: b 1b\n"
    ".p2align 11\n .global _i_vec\n _i_vec:\n .org _i_vec + 0x200\n" /* synchronous, from EL1h: the SVC */
    " add x24, x24, #1\n tlbi vae1is, x5\n dsb ish\n eret\n .org _i_vec + 0x280\n" /* IRQ */
    " add x20, x20, #1\n str x20, [x22]\n tlbi vae1is, x5\n str x20, [x10, #8]\n eret\n .org _i_vec + 0x800\n _i_end:\n .long 0\n");
extern const uint8_t i_one[], i_stay[], i_code[], i_vec[], i_end[];

static HvMachine m;
static HvCpu cpus[CPUS];
static uint8_t *pt, *ram;

static uint64_t tick(HvMachine *mm, HvCpu *c) { (void)mm, (void)c; return 0; }
static void *run_cpu(void *c) {
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL cpu %u: run returned %d at %llx, esr %llx\n", ((HvCpu *)c)->index, r, (unsigned long long)((HvCpu *)c)->pc, (unsigned long long)((HvCpu *)c)->esr_el1), exit(1);
    return NULL;
}
static void ack(void *opaque, uint64_t off, uint64_t val, unsigned size) {
    (void)opaque, (void)val, (void)size;
    __atomic_store_n(&m.percpu[off / 8].irq_line, 0, __ATOMIC_SEQ_CST);
}

static int round_of(const char *name, int own_page, uint64_t wfi_mask, int one, double secs) {
    memset(pt, 0, 4 * PAGE), memset(ram, 0, 2 * PAGE);
    memcpy(ram, i_code, (size_t)(i_end - i_code));
    if (hv_machine_init(&m, 8 << 20)) exit(1);
    if (one) hv_knob[HV_K_TLBIACK] = 2; /* wait for every CPU, whatever it has */
    hv_knob[HV_K_WFI_CAP] = 20000; /* 20 s: only a wakeup ends a WFI (CPU 0's: 10 ms) */
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 2 * PAGE, ram, 0);
    hv_machine_add_mmio(&m, ACK, PAGE, NULL, NULL, ack, "irq ack");
    uint64_t *t = (uint64_t *)(void *)pt, *pte = t + 6144 + (VA >> 14 & 0x7ff);
    const uint64_t valid = 3 | 3u << 8 | 1u << 10;
    t[VA >> 47 & 1] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    pte[0] = RAM | valid | 2u << 6, pte[1] = (RAM + PAGE) | valid, pte[2] = ACK | valid;
    _Atomic uint64_t *word = (_Atomic uint64_t *)(void *)(ram + PAGE), *shared = word + 64;
    pthread_t th[CPUS];
    for (uint32_t i = 0; i < CPUS; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, i);
        c->mpidr = 0x80000000u | i, c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32, c->ttbr0_el1 = c->ttbr1_el1 = PT, c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        hv_tlb_flush(c);
        c->pc = VA + (uint64_t)((!one ? i_code : i ? i_stay : i_one) - i_code), c->vbar_el1 = VA + (uint64_t)(i_vec - i_code), c->daif = 0;
        c->x[5] = (VA + (own_page ? 0 : PAGE)) >> 12 & 0xfffffffffffull, c->x[10] = VA + PAGE + 64 * i, c->x[11] = VA + PAGE + 512, c->x[12] = c->x[11] + 64;
        c->x[22] = VA + 2 * PAGE + 8 * i, c->x[25] = wfi_mask;
    }
    m.stop_pc = ~0ull;
    m.tick = m.timer_tick = tick;
    alarm(120); /* a deadlock ends the test, loudly */
    for (int i = 0; i < CPUS; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    uint64_t raised[CPUS] = {0}, at[CPUS] = {0}, seen[CPUS] = {0}, moved[CPUS] = {0}, start = mach_absolute_time(), worst = 0, late = 0, all = 0;
    uint32_t r = 1;
    int bad = 0, done = 0;
    while (done < CPUS && !bad) {
        uint64_t now = mach_absolute_time();
        if (now - start > (uint64_t)(secs * 24e6)) atomic_store(shared, 1);
        done = 0;
        for (int i = 0; i < CPUS && !bad; i++) {
            uint64_t rounds = atomic_load(&word[8 * i]), took = atomic_load(&word[8 * i + 1]);
            done += atomic_load(&word[8 * i + 3]) != 0;
            if (rounds != seen[i] || !moved[i]) seen[i] = rounds, moved[i] = now;
            else if (now - moved[i] > 48000000 && !atomic_load(&word[8 * i + 3])) printf("  FAIL cpu %d stands still at round %llu\n", i, (unsigned long long)rounds), bad = 1; /* 2 s */
            if (took > raised[i]) printf("  FAIL cpu %d took %llu interrupts of %llu\n", i, (unsigned long long)took, (unsigned long long)raised[i]), bad = 1;
            if (took == raised[i]) {
                if (at[i]) all++, late += now - at[i] > 24000, worst = now - at[i] > worst ? now - at[i] : worst;
                at[i] = 0;
                if (one && (i || atomic_load(&word[3]))) continue;
                r = r * 1664525u + 1013904223u;
                if (one ? 0 : wfi_mask != ~0ull ? r >> 26 : r >> 29) continue;
                if (one) for (uint64_t t0 = mach_absolute_time(); mach_absolute_time() - t0 < (r >> 10 & 1023);) {} /* to 40 us: anywhere in its round */
                raised[i]++, at[i] = mach_absolute_time();
                __atomic_store_n(&m.percpu[i].irq_line, 1, __ATOMIC_SEQ_CST); /* why first, then the wakeup: as the GIC does */
                hv_cpu_wake(&cpus[i]);
            } else if (now - at[i] > 48000000) printf("  FAIL cpu %d: an interrupt raised 2 s ago was not taken (line %d, exit_req %u, daif %llx, pc %llx)\n", i, m.percpu[i].irq_line, (unsigned)cpus[i].exit_req, (unsigned long long)cpus[i].daif, (unsigned long long)cpus[i].pc), bad = 1;
        }
    }
    if (bad) return printf("  %s: FAIL\n", name), exit(1), 1; /* its CPUs may never stop */
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < CPUS; i++) pthread_join(th[i], NULL);
    alarm(0);
    uint64_t sum = 0, wrong = 0;
    for (int i = 0; i < CPUS; i++) {
        HvCpu *c = &cpus[i];
        sum += c->x[1], wrong += c->x[9];
        wrong += c->x[2] != c->x[1] || c->x[3] != c->x[1] || c->x[24] != c->x[1] || atomic_load(&word[8 * i]) != c->x[1];
    }
    if (!one && atomic_load(shared + 8) != sum) wrong++, printf("  FAIL: %llu exclusive increments of %llu\n", (unsigned long long)atomic_load(shared + 8), (unsigned long long)sum);
    printf("  %-44s %5.0fK rounds, %6llu interrupts, slowest %.2f ms, %llu over 1 ms, %llu wrong%s\n", name, (double)sum / 1e3, (unsigned long long)all, (double)worst / 24e3, (unsigned long long)late, (unsigned long long)wrong, wrong ? "  FAIL" : "");
    hv_machine_free(&m);
    return wrong != 0;
}

int main(void) {
    double s = getenv("SECS") ? atof(getenv("SECS")) : 1.0;
    int f = 0;
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, 2 * PAGE);
    f += round_of("TLBIs of the page they run", 1, ~0ull, 0, s);
    f += round_of("TLBIs of a data page", 0, ~0ull, 0, s);
    f += round_of("TLBIs of the page they run, asleep at times", 1, 15, 0, s);
    f += round_of("TLBIs of a data page, asleep at times", 0, 15, 0, s);
    f += round_of("one CPU's, each followed by an interrupt", 0, ~0ull, 1, s);
    printf("TLBIs and interrupts: %d failures\n", f);
    return f != 0;
}
