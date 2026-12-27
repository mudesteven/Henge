// HV_KSTACK: at EL1 the stack's page is kept with its addend outside the TLB, one with PAN and one without. Whatever takes the
// page away must take that too: the page tables change under a program using its stack, by this CPU and by another.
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
#define LOW 0x40000000ull           /* the tables are the same for both: page 0: code, 1 and 2: the stack's, from 8 on: others */
#define HIGH 0xfffffe0040000000ull
#define VEC 0x600000000ull
#define KERNEL (1ull << 54)
#define KERNEL_RO (2ull << 6 | 1ull << 54)
#define USER_RW (1ull << 6 | 1ull << 53 | 1ull << 54)

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram;
static int failures, checks;

static _Atomic uint64_t *pte(uint32_t page) { return (_Atomic uint64_t *)(void *)pt + 6144 + (LOW >> 14 & 0x7ff) + page; }
static uint64_t desc(uint32_t ram_page, uint64_t attr) { return (RAM + ram_page * PAGE) | 3 | 3u << 8 | 1u << 10 | attr; }
static uint64_t word(uint32_t page, uint32_t off) { uint64_t v; memcpy(&v, ram + page * PAGE + off, 8); return v; }

static void check(int ok, const char *what, const char *how, int n) {
    checks++;
    if (!ok) printf("  FAIL %s: %s (%d)\n", how, what, n), failures++;
}

static int groups; /* HV_GROUPS */

static void setup(void) {
    memset(pt, 0, 4 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) exit(1);
    hv_knob[HV_K_KSTACK] = 1, hv_knob[HV_K_GROUPS] = groups, hv_knob[HV_K_REGIONS] = 0;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[0] = t[1] = (PT + PAGE) | 3;
    t[2048 + (LOW >> 36 & 0x7ff)] = t[2048 + (HIGH >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (LOW >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    atomic_store(pte(0), desc(0, 0)), atomic_store(pte(1), desc(2, KERNEL)), atomic_store(pte(2), desc(1, KERNEL));
    for (int i = 0; i < 2; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32;
        c->ttbr0_el1 = c->ttbr1_el1 = PT;
        c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        c->vbar_el1 = VEC;
        c->daif = 0xf << 6;
        hv_tlb_flush(c);
    }
    m.stop_pc = VEC + 0x200;
}

/* From base + at at EL1 to its SVC or a fault; returns the exception's class. */
static uint32_t go(uint64_t base, int pan, uint32_t at, uint64_t sp) {
    HvCpu *c = &cpus[0];
    c->el = 1, c->daif = 0xf << 6, c->spsel = 1, c->sp = sp, c->pc = base + at;
    c->pstate_extra = pan ? HV_PSTATE_PAN : 0;
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(c->esr_el1 >> 26);
}

static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_all, HV_REVAL", "hv_tlb_flush_va", "hv_tlb_flush_va_page", "TLBI VAE1", "TLBI VAE1, HV_TLBI_EXACT",
    "TLBI RVAE1", "TLBI RVAE1, a big range", "TLBI VMALLE1", "a TLBI by VA posted", "a remote drop of the page", "a remote drop of a range",
    "a TLBI during another CPU's drop", "a posted TLBI during another CPU's drop", "all dropped during another CPU's drop", "half a range"};
enum { FORMS = sizeof how / sizeof *how };

/* What a remote drop said. -1: only the CPU itself can do all of it (a global page in the user half): the TLBI is posted too, unless
   the drop is one that has stopped halfway. */
static void drop(HvCpu *c, int k, int r, int wait, uint64_t by_va) {
    check((r == 1 || r == -1) && (wait & HV_DROP_WAIT), "the CPU is waited for", how[k], r);
    if (r < 0 && k < 13) hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_va);
}

static void forget(HvCpu *c, int k, uint64_t sp) {
    int wait = 0;
    uint64_t by_va = sp >> 12 & 0xfffffffffffull, by_range = (sp >> 14 & 0x1fffffffffull) | 2ull << 46;
    hv_knob[HV_K_REVAL] = k == 2, hv_knob[HV_K_TLBIEXACT] = k == 6;
    c->el = 1;
    if (k >= 13 && k <= 15) drop(c, k, hv_tlbi_drop_remote_va(c, sp, 0, &wait), wait, by_va), c->kstack[0].page = c->kstack[1].page = sp >> 14; /* as if it stood still right after the tag went */
    switch (k) {
    case 0: hv_tlb_flush(c); break;
    case 1: case 2: hv_tlb_flush_all(c); break;
    case 3: hv_tlb_flush_va(c, sp); break;
    case 4: hv_tlb_flush_va_page(c, sp, 0); break;
    case 5: case 6: case 13: hv_tlbi_apply(c, 0, 8, 7, 1, by_va); break;
    case 7: hv_tlbi_apply(c, 0, 8, 6, 1, by_range); break;
    case 8: hv_tlbi_apply(c, 0, 8, 6, 1, by_range | 1ull << 44 | 31ull << 39); break;
    case 9: hv_tlbi_apply(c, 0, 8, 7, 0, 0); break;
    case 10: case 14: hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_va); break;
    case 11: drop(c, k, hv_tlbi_drop_remote_va(c, sp, 0, &wait), wait, by_va); break;
    case 12: drop(c, k, hv_tlbi_drop_remote_range(c, sp - PAGE, 2, 0, &wait), wait, by_va); break;
    case 15: for (int i = 0; i < 100; i++) hv_cpu_post_tlbi(c, 0, 8, 3, 1, by_va); break;
    case 16: hv_tlbi_apply(c, 0, 8, 6, 1, ((sp - PAGE) >> 14 & 0x1fffffffffull) | 2ull << 46); break;
    }
    if (k >= 13 && k <= 15) return; /* over only after what follows */
    hv_tlbi_drop_over(c, wait);
}

static void one_cpu(void) {
    setup();
    static const uint32_t code[] = {
        0xa90007e0, 0xa9010fe2, 0xf94003e4, 0xf9400fe5, 0xd4000001,             /* 0: stp x0, x1, [sp]; stp x2, x3, [sp, #16]; ldr x4, [sp]; ldr x5, [sp, #24]; svc: one group */
        0, 0, 0,
        0xf90003e0, 0xd4000001,                                                 /* 8: str x0, [sp] */
        0xf94003e4, 0xd4000001,                                                 /* 10: ldr x4, [sp] */
        0xa94017e4, 0xd4000001,                     /* 12: ldp x4, x5, [sp] */
        0xa9bf07e0, 0xd4000001,                                                 /* 14: stp x0, x1, [sp, #-16]! */
        0xa8c117e4, 0xd4000001,                                                 /* 16: ldp x4, x5, [sp], #16 */
        0xf85fc3e5, 0xd4000001,                                                 /* 18: ldur x5, [sp, #-4] */
        0xf85f83e4, 0xf85fc3e5, 0xd4000001,                                     /* 20: ldur x4, [sp, #-8]; ldur x5, [sp, #-4] */
        0, 0xf9400024, 0xd4000001,                                              /* 24: ldr x4, [x1]: any page */
    };
    memcpy(ram, code, sizeof code);
    HvCpu *c = &cpus[0];
    uint64_t n = 100;
    for (int half = 0; half < 2; half++) for (int pan = 0; pan < 2; pan++) {
        const uint64_t base = half ? HIGH : LOW, sp = base + 2 * PAGE;
        for (int k = 0; k < FORMS; k++) for (int to = 0; to < 3; to++) for (int one = 0; one < 2; one++) { /* the page then: another, read-only, nothing */
            int id = half << 6 | pan << 5 | to << 2 | one;
            atomic_store(pte(2), desc(1, KERNEL));
            hv_tlb_flush(c);
            for (int i = 0; i < 4; i++) c->x[i] = ++n;
            for (int i = 0; i < 2; i++) check(go(base, pan, 0, sp) == 0x15, "the stores", how[k], id);
            check(c->kstack[pan].page == sp >> 14 && c->kstack[!pan].page == HV_TLB_INVALID, "the page is kept, for this PAN", how[k], id);
            check(word(1, 0) == n - 3 && word(1, 24) == n && c->x[4] == n - 3 && c->x[5] == n, "what they stored", how[k], id);
            uint64_t was = n;
            atomic_store(pte(2), to == 0 ? desc(3, KERNEL) : to == 1 ? desc(1, KERNEL_RO) : 0);
            forget(c, k, sp);
            for (int i = 0; i < 4; i++) c->x[i] = ++n;
            uint32_t ec = go(base, pan, one ? 32 : 0, sp);
            check(ec == (to ? 0x25u : 0x15u), "the exception", how[k], id);
            check(word(1, 0) == was - 3 && word(1, 24) == was, "the page it was", how[k], id);
            if (!to) check(word(3, 0) == n - 3 && (one || word(3, 24) == n), "the page it is", how[k], id);
            ec = go(base, pan, 40, sp);
            check(ec == (to == 2 ? 0x25u : 0x15u) && (to == 2 || c->x[4] == (to ? was - 3 : n - 3)), "a load", how[k], id);
            if (k >= 13 && k <= 15) hv_cpu_post(c, HV_REQ_SITES), go(base, pan, 40, sp), hv_tlbi_drop_over(c, HV_DROP_OPEN);
        }
        /* SP moving over the page's start, by the accesses themselves; a page below that is elsewhere in memory. */
        hv_knob[HV_K_REVAL] = hv_knob[HV_K_TLBIEXACT] = 0;
        atomic_store(pte(2), desc(1, KERNEL));
        hv_tlb_flush(c);
        uint64_t below = 0x1122334455667788ull, above = 0x99aabbccddeeff00ull;
        for (int i = 0; i < 3; i++) {
            c->x[0] = ++n, c->x[1] = ++n;
            check(go(base, pan, 48, sp + 64) == 0x15 && c->kstack[pan].page == sp >> 14, "the upper page is kept", "ends", i);
            check(go(base, pan, 56, sp) == 0x15 && c->sp == sp - 16 && word(2, PAGE - 16) == n - 1 && word(2, PAGE - 8) == n, "a push into the page below", "ends", i);
            check(go(base, pan, 48, sp + 64) == 0x15, "back above", "ends", i);
            check(go(base, pan, 64, sp - 16) == 0x15 && c->sp == sp && c->x[4] == n - 1 && c->x[5] == n, "a pop out of it", "ends", i);
            memcpy(ram + 3 * PAGE - 8, &below, 8), memcpy(ram + PAGE, &above, 8);
            memset(ram + PAGE - 16, 0x55, 16); /* what is below the upper page in memory */
            for (int one = 0; one < 2; one++) {
                check(go(base, pan, 48, sp + 64) == 0x15, "back above", "ends", i);
                check(go(base, pan, one ? 72 : 80, sp) == 0x15 && c->x[5] == (below >> 32 | above << 32), "a load across the start", "ends", i);
            }
        }
        /* Other pages come and go in the TLB: it stays; another page in its own entry's place: not. */
        atomic_store(pte(9), desc(4, KERNEL));
        check(go(base, pan, 0, sp) == 0x15 && go(base, pan, 0, sp) == 0x15 && c->kstack[pan].page == sp >> 14, "the page is kept", "others", 0);
        c->x[1] = base + 9 * PAGE;
        check(go(base, pan, 96, sp) == 0x15 && c->kstack[pan].page == sp >> 14, "after a fill of another page", "others", 0);
        /* Every bit of the page different, or of what stands for none: a fault, not a wild access. */
        for (int none = 0; none < 2; none++) for (int one = 0; one < 2; one++) {
            hv_tlb_flush(c);
            if (!none) go(base, pan, 0, sp), go(base, pan, 0, sp);
            check(go(base, pan, one ? 72 : 80, ~(none ? HV_TLB_INVALID : sp) - 15) == 0x25, "an address with every bit the other way", "far", none);
        }
        /* The page becoming code. */
        for (int k = 0; k < 2; k++) {
            hv_tlb_flush(c);
            go(base, pan, 0, sp), go(base, pan, 0, sp);
            check(c->kstack[pan].page == sp >> 14, "the page to become code is kept", "code", k);
            HvRam *r = NULL;
            for (int i = 0; i < m.nram; i++) if (m.ram[i].pa == RAM) r = &m.ram[i];
            if (k) hv_tlb_protect_code(c, ram + PAGE);
            else check(hv_tlb_protect_code_page(c, r, 1) != 0, "a write entry was hinted", "code", k);
            check(c->kstack[pan].page == HV_TLB_INVALID, "then no longer", "code", k);
        }
    }
    /* A page user code may use too: without PAN the kernel may, with it not, whichever ran first. */
    atomic_store(pte(2), desc(1, USER_RW));
    hv_tlb_flush(c);
    for (int i = 0; i < 6; i++) check(go(LOW, i & 1, 0, LOW + 2 * PAGE) == (i & 1 ? 0x25 : 0x15), "a user page", "PAN", i);
    /* A read-only page is never kept, and loads from it need no helper. */
    atomic_store(pte(2), desc(1, KERNEL_RO));
    hv_tlb_flush(c);
    go(HIGH, 0, 40, HIGH + 2 * PAGE);
    uint64_t slow = m.stat_slow_mem;
    for (int i = 0; i < 4; i++) check(go(HIGH, 0, 40, HIGH + 2 * PAGE) == 0x15 && c->kstack[0].page == HV_TLB_INVALID, "a load", "read-only", i);
    check(m.stat_slow_mem == slow, "no helper", "read-only", 0);
    check(go(HIGH, 0, 32, HIGH + 2 * PAGE) == 0x25, "a store", "read-only", 0);
    hv_machine_free(&m);
}

static void *run_cpu(void *c) { hv_run(c); return NULL; }

/* One CPU stores numbers off its stack at EL1; the other moves the stack's page between two pages of memory and, after the TLBI,
   looks for numbers that still arrive in the old one (as in test_stack). */
static void two_cpus(double secs, int pan) {
    setup();
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    for (uint32_t i = 0; i < 6; i++) c[n++] = 0xa9000000u | (2 * i) << 15 | 31u << 5; /* stp x0, x0, [sp, #16 * i] */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    static const uint32_t mover[] = {0xf9000001, 0xd5033b9f, 0xd5088325, 0xd5033b9f, 0xf9400087, 0xd2801908, 0xd1000508, 0xb5ffffe8, 0xf9400089, 0xeb07013f, 0xf94000ca, 0x9a8a054a,
        0xf90000ca, 0xf94004ca, 0x9100054a, 0xf90004ca, 0xaa0103eb, 0xaa0203e1, 0xaa0b03e2, 0xaa0303eb, 0xaa0403e3, 0xaa0b03e4};
    n = sizeof mover / 4;
    c = (uint32_t *)(void *)(ram + 4 * PAGE);
    memcpy(c, mover, sizeof mover);
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff);
    atomic_store(pte(8), desc(4, 2u << 6));
    atomic_store(pte(9), desc(1, KERNEL)), atomic_store(pte(10), desc(3, KERNEL)), atomic_store(pte(11), desc(5, KERNEL));
    atomic_store(pte(12), (PT + 3 * PAGE) | 3 | 3u << 8 | 1u << 10 | KERNEL);
    for (int i = 0; i < 2; i++) cpus[i].el = 1, cpus[i].spsel = 1;
    cpus[0].pstate_extra = pan ? HV_PSTATE_PAN : 0;
    cpus[0].pc = HIGH, cpus[0].sp = HIGH + 2 * PAGE;
    cpus[1].pc = HIGH + 8 * PAGE, cpus[1].x[0] = HIGH + 12 * PAGE + ((LOW >> 14 & 0x7ff) + 2) * 8;
    cpus[1].x[1] = desc(3, KERNEL), cpus[1].x[2] = desc(1, KERNEL);
    cpus[1].x[3] = HIGH + 10 * PAGE, cpus[1].x[4] = HIGH + 9 * PAGE;
    cpus[1].x[5] = (HIGH + 2 * PAGE) >> 12 & 0xfffffffffffull, cpus[1].x[6] = HIGH + 11 * PAGE;
    m.stop_pc = ~0ull;
    pthread_t th[2];
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    usleep((useconds_t)(secs * 1e6));
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    uint64_t late = word(5, 0), moves = word(5, 8), stored = cpus[0].x[0];
    printf("  kernel stack page moved %llu times under %llu runs of stores, %llu numbers came late\n", (unsigned long long)moves, (unsigned long long)stored, (unsigned long long)late);
    check(moves > 100 && stored > 100 && !late, "stores in a page after the TLBI that took it away", "two CPUs", pan);
    hv_machine_free(&m);
}

/* The same with the CPU's thread stopped wherever it is, soon after its page went, while the page goes again: now and then in the
   middle of remembering it, between its look at the entry and what it writes down. */
static void stopped(double secs) {
    setup();
    uint32_t *c = (uint32_t *)(void *)ram, n = 0;
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    c[n++] = 0xf90003e0; /* str x0, [sp] */
    c[n++] = 0xd14013ff; /* sub sp, sp, #16384: a page that stays, which is remembered instead */
    c[n++] = 0xf90003e0;
    c[n++] = 0x914013ff; /* add sp, sp, #16384 */
    c[n++] = 0xf90003e0; /* and this one again: what is wrong with it now, the first store finds after the CPU has said it is done */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    cpus[0].el = 1, cpus[0].spsel = 1, cpus[0].pc = HIGH, cpus[0].sp = HIGH + 2 * PAGE;
    m.stop_pc = ~0ull;
    pthread_t th;
    pthread_create(&th, NULL, run_cpu, &cpus[0]);
    mach_port_t port = pthread_mach_thread_np(th);
    usleep(20000);
    uint64_t moves = 0, late = 0, posted = 0, end = mach_absolute_time() + (uint64_t)(secs * 24e6);
    uint32_t seed = 1, page = 1;
    while (mach_absolute_time() < end) {
        seed = seed * 1103515245 + 12345;
        for (volatile uint32_t i = 0; i < (seed >> 16 & 1023); i++) ;
        thread_suspend(port);
        thread_state_data_t st;
        mach_msg_type_number_t cnt = ARM_THREAD_STATE64_COUNT;
        thread_get_state(port, ARM_THREAD_STATE64, (thread_state_t)st, &cnt); /* only then has it really stopped */
        page ^= 2; /* 1, 3 */
        atomic_store(pte(2), desc(page, KERNEL));
        int wait = 0, r = hv_tlbi_drop_remote_va(&cpus[0], HIGH + 2 * PAGE, 0, &wait);
        uint64_t seq = r == 1 ? wait & HV_DROP_WAIT ? hv_cpu_post(&cpus[0], wait & HV_DROP_SITES ? HV_REQ_SITES : 0) : 0
                              : (posted++, hv_cpu_post_tlbi(&cpus[0], 0, 8, 3, 1, (HIGH + 2 * PAGE) >> 12 & 0xfffffffffffull));
        thread_resume(port);
        if (seq) hv_cpu_sync(NULL, &cpus[0], seq);
        hv_tlbi_drop_over(&cpus[0], wait);
        _Atomic uint64_t *old = (_Atomic uint64_t *)(void *)(ram + (page ^ 2) * PAGE);
        uint64_t was = atomic_load(old);
        for (volatile int i = 0; i < 100; i++) ;
        late += atomic_load(old) != was, moves++;
    }
    hv_machine_halt(&m, HV_HALT_HOST);
    pthread_join(th, NULL);
    printf("  kernel stack page moved %llu times with the CPU stopped, %llu left to it, %llu numbers came late\n", (unsigned long long)moves, (unsigned long long)posted, (unsigned long long)late);
    check(moves > 100 && !late, "stores in a page after the TLBI that took it away", "a stopped CPU", 0);
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    for (groups = 0; groups < 2; groups++) {
        one_cpu();
        for (int pan = 0; pan < 2; pan++) two_cpus(getenv("SECS") ? atof(getenv("SECS")) : 1, pan);
        stopped(getenv("SECS") ? atof(getenv("SECS")) : 2);
    }
    printf("kernel stack page: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
