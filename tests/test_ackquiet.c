// HV_ACK_QUIET: a CPU translating a block (or ticking devices) is quiet, and a TLBI need not wait for its ack. It must then not
// run what it translated for the mapping it looked up before: a TLBI over meanwhile may have taken that away.
//
// The protocol on its own first (a waiter gives up on a quiet CPU, which sees that once it is not; not on a loud one; a parked
// one as ever), then two CPUs: one calls a function in a page the other moves between two pages of memory, forcing the first
// to translate it again each time; after each TLBI the old page's code must not run any more.
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <signal.h>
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
#define PAGE 16384u
#define HIGH 0xfffffe0040000000ull  /* page 0: the caller, 1: the callee (RAM page 1 or 2), 3: the counts (RAM page 3) */
#define VEC 0x600000000ull

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram;
static int failures, checks;

static _Atomic uint64_t *pte(uint32_t page) { return (_Atomic uint64_t *)(void *)pt + 6144 + (HIGH >> 14 & 0x7ff) + page; }
static uint64_t desc(uint32_t ram_page) { return (RAM + ram_page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1ull << 54; }

static void check(int ok, const char *what, int quiet) {
    checks++;
    if (!ok) printf("  FAIL (HV_ACK_QUIET=%d) %s\n", quiet, what), failures++;
}

static void setup(void) {
    memset(pt, 0, 4 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) exit(1);
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[0] = t[1] = (PT + PAGE) | 3;
    t[2048 + (HIGH >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (HIGH >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    atomic_store(pte(0), desc(0)), atomic_store(pte(1), desc(1)), atomic_store(pte(3), desc(3));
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
    m.stop_pc = ~0ull;
}

static void protocol(int quiet) {
    setup();
    hv_knob[HV_K_ACKQUIET] = quiet;
    HvCpu *b = &cpus[1];
    HvPerCpu *p = b->pc_state;
    p->active = 1, p->tlb_live = 1; /* as if it ran */
    uint64_t xt = HIGH >> 12 & 0xfffffffffffull;

    /* Quiet, a TLBI posted for it: the wait is over at once (with the knob), and the TLBI is done when it is loud again. */
    uint32_t q = hv_cpu_quiet(b);
    check((q == ~0u) == !quiet && p->tlb_live == !quiet, "quiet: tlb_live as the knob says", quiet);
    uint64_t seq = hv_cpu_post_tlbi(b, 0, 8, 3, 1, xt);
    if (quiet) {
        hv_cpu_sync(NULL, b, seq);
        check(p->ack_seq < seq, "quiet: the TLBI is not done by it yet", quiet);
    }
    int again = hv_cpu_loud(b, q);
    check(again == !!quiet, "loud: a wait was given up meanwhile, or none was", quiet);
    check(p->tlb_live == 1 && (p->ack_seq >= seq) == !!quiet, "loud: live; the TLBI done if a wait was given up", quiet);
    hv_cpu_process_requests(b);

    /* Quiet, a TLBI posted but not yet waited for: loud does not ack it (its waiter would think the TLBI over while the
       CPU may still use what it looked up before). */
    q = hv_cpu_quiet(b);
    seq = hv_cpu_post_tlbi(b, 0, 8, 3, 1, xt);
    check(!hv_cpu_loud(b, q) && p->ack_seq < seq, "loud: a TLBI nobody gave up on is not acked yet", quiet);
    hv_cpu_process_requests(b);

    /* Quiet with nobody waiting: nothing to look up again. */
    q = hv_cpu_quiet(b);
    check(!hv_cpu_loud(b, q) && p->tlb_live == 1, "quiet with no TLBI: nothing again", quiet);

    /* Parked, as ever: no wait, and nothing counted for it. */
    p->active = 0, p->tlb_live = 0;
    uint32_t skips = p->quiet_skips;
    seq = hv_cpu_post_tlbi(b, 0, 8, 3, 1, xt);
    hv_cpu_sync(NULL, b, seq);
    check(p->quiet_skips == skips && p->ack_seq < seq, "parked: no wait, nothing counted", quiet);
    hv_cpu_process_requests(b);
    hv_machine_free(&m);
}

static void *run_cpu(void *c) { hv_run(c); return NULL; }

static void two_cpus(double secs, int quiet) {
    setup();
    hv_knob[HV_K_ACKQUIET] = quiet;
    m.stats_interval = 1; /* counted, not printed (no ticks) */
    uint32_t *c = (uint32_t *)(void *)ram;
    c[0] = 0xd63f0020;  /* blr x1 */
    c[1] = 0x17ffffff;  /* b .-4 */
    for (int k = 1; k <= 2; k++) {
        uint32_t *f = (uint32_t *)(void *)(ram + k * PAGE), r = k == 1 ? 3 : 4; /* page 1 counts at [x3], page 2 at [x4] */
        f[0] = 0xf9400006 | r << 5; /* ldr x6, [xr] */
        f[1] = 0x910004c6;          /* add x6, x6, #1 */
        f[2] = 0xf9000006 | r << 5; /* str x6, [xr] */
        f[3] = 0xd65f03c0;          /* ret */
    }
    HvCpu *a = &cpus[0];
    a->el = 1, a->spsel = 1, a->sp = HIGH + 3 * PAGE + PAGE, a->pc = HIGH;
    a->x[1] = HIGH + PAGE, a->x[3] = HIGH + 3 * PAGE, a->x[4] = HIGH + 3 * PAGE + 8;
    _Atomic uint64_t *count = (_Atomic uint64_t *)(void *)(ram + 3 * PAGE);
    pthread_t th;
    pthread_create(&th, NULL, run_cpu, a);
    usleep(20000);
    uint64_t moves = 0, late = 0, end = mach_absolute_time() + (uint64_t)(secs * 24e6), tr0 = m.stats.translations;
    uint32_t page = 1, seed = 1;
    while (mach_absolute_time() < end) {
        uint32_t old = page;
        page ^= 3; /* 1, 2 */
        atomic_store(pte(1), desc(page));
        hv_invalidate_code(&m, RAM + old * PAGE), hv_invalidate_code(&m, RAM + page * PAGE); /* translated again, both */
        int wait = 0, r = hv_tlbi_drop_remote_va(a, HIGH + PAGE, 0, &wait);
        uint64_t seq = r == 1 ? wait & HV_DROP_WAIT ? hv_cpu_post(a, (wait & HV_DROP_SITES ? HV_REQ_SITES : 0) | (wait & HV_DROP_RET ? HV_REQ_RET : 0)) : 0
                              : hv_cpu_post_tlbi(a, 0, 8, 3, 1, (HIGH + PAGE) >> 12 & 0xfffffffffffull);
        if (seq) hv_cpu_sync(NULL, a, seq);
        hv_tlbi_drop_over(a, wait);
        /* The TLBI is over: the old page's code may not run from now on. */
        uint64_t was = atomic_load(&count[old - 1]);
        seed = seed * 1103515245 + 12345;
        for (volatile uint32_t i = 0; i < 2000 + (seed >> 16 & 4095); i++) ;
        late += atomic_load(&count[old - 1]) != was, moves++;
    }
    hv_machine_halt(&m, HV_HALT_HOST);
    pthread_join(th, NULL);
    printf("  HV_ACK_QUIET=%d: callee moved %llu times, translated %llu blocks, %llu waits given up for a quiet CPU, %llu lookups again; "
           "the old page's code ran after the TLBI %llu times\n", quiet, (unsigned long long)moves, (unsigned long long)(m.stats.translations - tr0),
           (unsigned long long)m.stats.sync_quiet, (unsigned long long)m.stats.quiet_again, (unsigned long long)late);
    check(moves > 100 && !late, "old code ran after the TLBI that took its page away", quiet);
    check(atomic_load(&count[0]) > 0 && atomic_load(&count[1]) > 0, "both pages' code ran", quiet);
    if (quiet) check(m.stats.sync_quiet > 0, "some wait given up for a quiet CPU (the case is reached)", quiet);
    hv_machine_free(&m);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    alarm(120);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    for (int quiet = 0; quiet < 2; quiet++) protocol(quiet);
    for (int quiet = 0; quiet < 2; quiet++) two_cpus(secs, quiet);
    printf("HV_ACK_QUIET: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
