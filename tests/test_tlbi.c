// After TLBI (broadcast) and DSB no CPU may still use the old translation: the page may be another process's by then. One
// CPU uses a page all the time (its thread is suspended at random moments, as a loaded host does); another maps other
// memory there, does TLBI and DSB, takes the old memory for itself (writes POISON) and looks for stores that still arrive
// in it. The user of the page looks for loads that return POISON. Neither may ever happen, for any form of TLBI or access.
#include <mach/mach.h>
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
#include "sysreg.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define ALIAS (VA + (1ull << 28) + 2 * PAGE)
#define VA 0x40000000ull /* page 0: the user's code, 2: the page that moves; 8 on, for EL1: see setup */

__asm__(
    ".arch armv8.4-a\n .text\n .p2align 4\n"
    /* x1: the address, x2: POISON, x3: loads that returned it, x4: rounds, x5: a value never POISON */
    /* one instruction a line: ';' starts a comment here, and in a macro's argument either separator loses what follows it */
    ".macro AGAIN\n cmp x6, x2\n cinc x3, x3, eq\n add x4, x4, #1\n b 1b\n .long 0\n .endm\n"
    "_g_plain:\n 1:\n str x5, [x1]\n ldr x6, [x1, #64]\n str x5, [x1]\n ldr x6, [x1, #64]\n AGAIN\n"
    "_g_pair:\n 1:\n stp x5, x5, [x1]\n ldp x6, x7, [x1, #64]\n AGAIN\n"
    "_g_offset:\n 1:\n mov x9, #64\n str x5, [x1]\n ldr x6, [x1, x9]\n ldr x7, [x1, x9]\n cmp x7, x2\n csel x6, x7, x6, eq\n AGAIN\n"
    "_g_displaced:\n 1:\n ldr x6, [x1, #64]\n str x5, [x10]\n AGAIN\n" /* x10: a page of the same TLB slot, so x1's is known only to the load (HV_SITES) */
    "_g_atomic:\n 1:\n ldr x6, [x1, #64]\n swpal x5, x8, [x1]\n AGAIN\n"
    /* The same but for the register they count in */
    "_g_copy1:\n 1:\n .rept 100\n add x1, x1, #1\n b . + 8\n nop\n .endr\n b 1b\n .long 0\n"
    "_g_copy2:\n 1:\n .rept 100\n add x2, x2, #1\n b . + 8\n nop\n .endr\n b 1b\n .long 0\n"
    /* x0: the PTE, x1, x2: its values, x3, x4: the memory of x1's and x2's page (EL1's own mapping), x5: the TLBI's operand,
       x6: results {late stores, moves}, x7: POISON, x12: the offset used in the page */
    ".macro MOVER name, tlbi:vararg\n _\\name:\n 1:\n str x1, [x0]\n dsb ish\n \\tlbi\n dsb ish\n"
    " add x9, x4, x12\n str x7, [x9]\n str x7, [x9, #64]\n"
    " ldr x10, [x6, #8]\n and x8, x10, #63\n lsl x8, x8, #9\n 2: subs x8, x8, #1\n b.gt 2b\n"
    " ldr x11, [x9]\n cmp x11, x7\n ldr x11, [x6]\n cinc x11, x11, ne\n str x11, [x6]\n"
    " str xzr, [x9]\n str xzr, [x9, #64]\n add x10, x10, #1\n str x10, [x6, #8]\n"
    " mov x11, x1\n mov x1, x2\n mov x2, x11\n mov x11, x3\n mov x3, x4\n mov x4, x11\n b 1b\n .long 0\n .endm\n"
    "MOVER g_vae1is, tlbi vae1is, x5\n"
    "MOVER g_vaae1is, tlbi vaae1is, x5\n"
    "MOVER g_vale1is, tlbi vale1is, x5\n"
    "MOVER g_rvae1is, tlbi rvae1is, x5\n"
    "MOVER g_aside1is, tlbi aside1is, x5\n"
    "MOVER g_vmalle1is, tlbi vmalle1is\n"
    /* Two CPUs do the TLBI of the same change: the first writes the entry and does its own; the second (above, with the
       entry's change waited for instead) must not go on because the first had dropped it already. x13: turn word. */
    "_g_first:\n 1: ldar x10, [x13]\n tbnz x10, #0, 1b\n str x1, [x0]\n dsb ish\n add x10, x10, #1\n stlr x10, [x13]\n tlbi vae1is, x5\n dsb ish\n"
    " mov x11, x1\n mov x1, x2\n mov x2, x11\n b 1b\n .long 0\n"
    "_g_second:\n 1: ldar x10, [x13]\n tbz x10, #0, 1b\n tlbi vae1is, x5\n dsb ish\n"
    " add x9, x4, x12\n str x7, [x9]\n str x7, [x9, #64]\n and x8, x10, #126\n lsl x8, x8, #8\n 2: subs x8, x8, #1\n b.gt 2b\n"
    " ldr x11, [x9]\n cmp x11, x7\n ldr x11, [x6]\n cinc x11, x11, ne\n str x11, [x6]\n str xzr, [x9]\n str xzr, [x9, #64]\n"
    " ldr x11, [x6, #8]\n add x11, x11, #1\n str x11, [x6, #8]\n mov x11, x3\n mov x3, x4\n mov x4, x11\n"
    " add x10, x10, #1\n stlr x10, [x13]\n b 1b\n .long 0\n");
extern const uint32_t g_copy1[], g_copy2[], g_plain[], g_pair[], g_offset[], g_atomic[], g_displaced[], g_vae1is[], g_vaae1is[], g_vale1is[], g_rvae1is[], g_aside1is[], g_vmalle1is[], g_first[], g_second[];

static HvMachine m;
static HvCpu cpus[3];
static uint8_t *pt, *ram;
static _Atomic int stop;

static void *run_cpu(void *c) {
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL cpu %u: run returned %d at %llx, esr %llx far %llx\n", ((HvCpu *)c)->index, r, (unsigned long long)((HvCpu *)c)->pc, (unsigned long long)((HvCpu *)c)->esr_el1, (unsigned long long)((HvCpu *)c)->far_el1), exit(1);
    return NULL;
}

static void *suspender(void *thread) {
    mach_port_t t = pthread_mach_thread_np(*(pthread_t *)thread);
    uint32_t r = 1;
    while (!atomic_load(&stop)) {
        r = r * 1664525u + 1013904223u;
        for (volatile uint32_t k = r >> 18 & 8191; k; k--) {}
        if (thread_suspend(t) != KERN_SUCCESS) break;
        thread_basic_info_data_t ti;
        mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
        thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt); /* it is off its core once this returns */
        uint64_t t0 = mach_absolute_time();
        while (mach_absolute_time() - t0 < 24 * (5 + (r >> 26))) {} /* 5 to 68 us */
        thread_resume(t);
    }
    return NULL;
}

static void put_code(uint32_t page, const uint32_t *from) {
    uint32_t *to = (uint32_t *)(void *)(ram + page * PAGE);
    while (*from) *to++ = *from++;
}

static int round_of(const char *name, const uint32_t *user, uint32_t off, const uint32_t *mover, const uint32_t *first, int off_core, double secs) {
    int n = first ? 3 : 2;
    memset(pt, 0, 5 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    int sites = hv_knob[HV_K_SITES];
    if (user == g_displaced) hv_knob[HV_K_SITES] = 2;
    hv_flush_blocks(&m);
    hv_knob[HV_K_SITES] = sites;
    uint64_t *t = (uint64_t *)(void *)pt, *pte = t + 6144 + (VA >> 14 & 0x7ff);
    const uint64_t valid = 3 | 3u << 8 | 1u << 10, poison = 0xdeadbeefcafef00dull, rw = 1u << 6 | 1u << 11, el1 = 1ull << 54;
    t[VA >> 47] = (PT + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    t[4096 + (ALIAS >> 25 & 0x7ff)] = (PT + 4 * PAGE) | 3;
    t[8192 + (ALIAS >> 14 & 0x7ff)] = (RAM + 7 * PAGE) | valid | rw;
    pte[0] = RAM | valid | rw;
    pte[2] = (RAM + PAGE) | valid | rw;
    pte[8] = (RAM + 4 * PAGE) | valid | 2u << 6, pte[9] = (RAM + PAGE) | valid | el1, pte[10] = (RAM + 3 * PAGE) | valid | el1;
    pte[11] = (RAM + 5 * PAGE) | valid | el1, pte[12] = (PT + 3 * PAGE) | valid | el1, pte[13] = (RAM + 6 * PAGE) | valid | 2u << 6;
    put_code(0, user), put_code(4, mover);
    if (first) put_code(6, first);
    for (int i = 0; i < n; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32;
        c->ttbr0_el1 = PT;
        c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        hv_tlb_flush(c);
        if (!i) {
            c->el = 0, c->daif = 0, c->spsel = 0, c->pc = VA;
            c->x[1] = VA + 2 * PAGE + off, c->x[2] = poison, c->x[5] = 5, c->x[10] = ALIAS;
            continue;
        }
        c->pc = VA + (i == 1 ? 8 : 13) * PAGE;
        c->x[0] = VA + 12 * PAGE + ((VA >> 14 & 0x7ff) + 2) * 8;
        c->x[1] = (RAM + 3 * PAGE) | valid | rw, c->x[2] = (RAM + PAGE) | valid | rw;
        c->x[3] = VA + 10 * PAGE, c->x[4] = VA + 9 * PAGE;
        c->x[5] = mover == g_rvae1is ? (VA + 2 * PAGE) >> 14 | 2ull << 46 : (VA + 2 * PAGE) >> 12;
        c->x[6] = VA + 11 * PAGE, c->x[7] = poison, c->x[12] = off, c->x[13] = VA + 11 * PAGE + 128;
    }
    m.stop_pc = ~0ull;
    atomic_store(&stop, 0);
    pthread_t th[3], sus;
    for (int i = 0; i < n; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    if (off_core) pthread_create(&sus, NULL, suspender, &th[0]);
    uint64_t t0 = mach_absolute_time();
    usleep((useconds_t)(secs * 1e6));
    atomic_store(&stop, 1);
    if (off_core) pthread_join(sus, NULL);
    double took = (double)(mach_absolute_time() - t0) / 24e6;
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
    uint64_t res[2];
    memcpy(res, ram + 5 * PAGE, sizeof res);
    int bad = res[0] || cpus[0].x[3] || res[1] < 100 || cpus[0].x[4] < 100;
    printf("  %-44s %8.0f moves/s, %6.1fM rounds/s, late: %llu stores, %llu loads%s\n", name, (double)res[1] / took, (double)cpus[0].x[4] / took / 1e6,
           (unsigned long long)res[0], (unsigned long long)cpus[0].x[3], bad ? "  FAIL" : "");
    hv_machine_free(&m);
    return bad;
}

/* A TLBI done after a block was left through an exit to its own page, and before the target is looked up: the exit must not
   be tied to the page that is there now. The tick, between the two, is the other CPU here: the
   first is at the dispatcher's 64th round, one of the 100 exits not taken before. */
static uint64_t *remapped, copy2_runs, strays;
static int step;
static uint64_t remap_tick(struct HvMachine *mm, HvCpu *c) {
    __atomic_store_n(&c->exit_req, 1, __ATOMIC_RELAXED); /* from now on at every checked exit */
    if (step == 0 || step == 100) {
        *remapped ^= 1ull << 14;
        hv_tlbi_apply(c, 0, 8, 3, 1, VA >> 12);
        copy2_runs = c->x[2];
    } else if (step == 200) {
        strays = c->x[2] - copy2_runs;
        hv_machine_halt(mm, HV_HALT_HOST);
    }
    step++;
    return 0;
}
static int exits_stay_in_their_page(void) {
    memset(pt, 0, 4 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) return 1;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[VA >> 47] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    remapped = t + 6144 + (VA >> 14 & 0x7ff), *remapped = RAM | 3 | 3u << 8 | 1u << 10 | 2u << 6;
    put_code(0, g_copy1), put_code(1, g_copy2);
    HvCpu *c = &cpus[0];
    hv_cpu_reset_index(c, &m, 0);
    c->mair_el1 = 0xff, c->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32, c->ttbr0_el1 = PT, c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    hv_tlb_flush(c);
    c->pc = VA, c->timer_due = 1, step = 0, strays = 0;
    m.stop_pc = ~0ull, m.tick = remap_tick;
    run_cpu(c);
    int bad = strays || step < 200 || !c->x[1] || !c->x[2];
    printf("  remapped between an exit and its target: %llu runs of the other page's code%s\n", (unsigned long long)strays, bad ? "  FAIL" : "");
    hv_machine_free(&m);
    return bad;
}

int main(void) {
    int f = 0;
    double s = getenv("SECS") ? atof(getenv("SECS")) : 0.7;
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    f += round_of("VAE1IS, plain accesses", g_plain, 0, g_vae1is, NULL, 1, s);
    f += round_of("VAE1IS, plain, never suspended", g_plain, 0, g_vae1is, NULL, 0, s);
    f += round_of("VAE1IS, pairs", g_pair, 0, g_vae1is, NULL, 1, s);
    f += round_of("VAE1IS, register offsets", g_offset, 0, g_vae1is, NULL, 1, s);
    f += round_of("VAE1IS, a page out of the TLB, HV_SITES", g_displaced, 0, g_vae1is, NULL, 1, s);
    f += round_of("RVAE1IS, a page out of the TLB, HV_SITES", g_displaced, 0, g_rvae1is, NULL, 1, s);
    f += round_of("VAE1IS, atomics", g_atomic, 0, g_vae1is, NULL, 1, s);
    f += round_of("VAE1IS, the page's end (the slow path)", g_plain, PAGE - 72, g_vae1is, NULL, 1, s); /* the load in the last 8 bytes */
    f += round_of("VAAE1IS", g_plain, 0, g_vaae1is, NULL, 1, s);
    f += round_of("VALE1IS", g_plain, 0, g_vale1is, NULL, 1, s);
    f += round_of("RVAE1IS", g_plain, 0, g_rvae1is, NULL, 1, s);
    f += round_of("ASIDE1IS", g_plain, 0, g_aside1is, NULL, 1, s);
    f += round_of("VMALLE1IS", g_plain, 0, g_vmalle1is, NULL, 1, s);
    f += round_of("two CPUs' VAE1IS of one change", g_plain, 0, g_second, g_first, 1, s);
    f += exits_stay_in_their_page();
    printf("TLBI: %d failures\n", f);
    return f != 0;
}
