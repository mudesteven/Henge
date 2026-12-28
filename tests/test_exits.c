// HV_SHORT_EXITS: exits that share their way out, and far jumps for those chained out of a B's reach. A web of blocks in four pages,
// each block leading to one anywhere in them; with HV_K1 each has a piece of the code cache of its own, so most are far apart.
// It must add up to what it adds up to however it is chained, written, mapped elsewhere, evicted, flushed and translated again,
// and every exit must lead where its slot says.
#include <libproc.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull
#define VEC 0x600000000ull
#define PAGES 16 /* 0-3 code, 4-7 the same with other numbers, 8 and 9 data, 10 and 11 the CPUs' own */
#define DATA (VA + 8 * PAGE)
#define OWN (VA + 10 * PAGE)
#define BLOCKS 240u
#define FAR 230000 /* words: most of a CPU's 1 MB */

static HvMachine m;
static HvCpu cpu[2];
static uint8_t *pt, *ram;
static int failures, checks;
static _Atomic int stop;

static void check(int ok, const char *what, long long n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL %s (%lld)\n", what, n);
}
static void hung(int s) {
    (void)s;
    static const char msg[] = "  FAIL a CPU does not leave its code, or never gets to the end\n";
    write(1, msg, sizeof msg - 1);
    _exit(1);
}
static uint64_t *leaf(uint64_t va) { return (uint64_t *)(void *)pt + 6144 + (va >> 14 & 0x7ff); }
static uint64_t desc(uint32_t page, uint32_t ap) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | ap << 6; }
static uint32_t rnd(uint32_t *s) { return (*s = *s * 1664525u + 1013904223u) >> 8; }

/* Block k: 60 to a page, 32 instructions apart. */
static uint32_t place(uint32_t k) { return k % 4 * (PAGE / 4) + 64 + k / 4 * 32; }

/* x0 += the block's number, or that and 1000 in the other copy, which also counts itself in x2's page. */
static void web(void) {
    uint32_t order[BLOCKS], s = 7;
    for (uint32_t i = 0; i < BLOCKS; i++) order[i] = i;
    for (uint32_t i = BLOCKS - 1; i > 1; i--) { uint32_t j = 1 + rnd(&s) % i, t = order[i]; order[i] = order[j], order[j] = t; }
    for (uint32_t copy = 0; copy < 2; copy++) {
        uint32_t *c = (uint32_t *)(void *)(ram + copy * 4 * PAGE);
        for (uint32_t i = 0; i < BLOCKS; i++) {
            uint32_t k = order[i], at = place(k), to = place(order[(i + 1) % BLOCKS]);
            c[at++] = 0x91000000u | (k + 1 + copy * 1000) << 10;            /* add x0, x0, # */
            if (k % 4 == 1) { /* page 1 says which copy it is */
                c[at++] = 0xf9400000u | copy << 10 | 2 << 5 | 5;            /* ldr x5, [x2, #copy * 8] */
                c[at++] = 0x910004a5;                                       /* add x5, x5, #1 */
                c[at++] = 0xf9000000u | copy << 10 | 2 << 5 | 5;            /* str */
            }
            if (k % 7 == 3) { /* a group whose check fails each time: across two pages */
                c[at++] = 0xf9400023, c[at++] = 0xf9400424, c[at++] = 0xf9400826;               /* ldr x3, x4, x6, [x1, #0, #8, #16] */
                c[at++] = 0x8b030000, c[at++] = 0x8b040000, c[at++] = 0x8b060000;               /* add x0, x0, x3, x4, x6 */
            }
            if (i == BLOCKS - 1) c[at++] = 0xd1000694, c[at] = 0xb4000054, at++; /* sub x20, x20, #1; cbz x20, the svc */
            uint32_t d = to - at;
            int same = to / 4096 == at / 4096;
            if (i % 3 == 0 || i == BLOCKS - 1 || !same) c[at++] = 0x14000000u | (d & 0x3ffffff);  /* b */
            else if (i % 3 == 1) c[at++] = 0xb5000014u | (d & 0x7ffff) << 5;                      /* cbnz x20 */
            else c[at++] = 0x36000000u | (d & 0x3fff) << 5 | 31;                                  /* tbz wzr, #0 */
            c[at++] = 0xd4000001; /* svc */
        }
    }
}
/* A pass adds this, with page p from its second copy if bit p of other is set. */
static uint64_t pass(uint32_t other) {
    uint64_t sum = 0, w[3];
    memcpy(w, ram + 9 * PAGE - 8, 24);
    for (uint32_t k = 0; k < BLOCKS; k++) sum += k + 1 + (other >> k % 4 & 1) * 1000 + (k % 7 == 3 ? w[0] + w[1] + w[2] : 0);
    return sum;
}

static void fresh(int on, int anyva, int pad, int hot) {
    hv_knob[HV_K_SHORTEXITS] = on, hv_knob[HV_K_ANYVA] = anyva, hv_knob[HV_K_TEST1] = pad, hv_knob[HV_K_HOT] = hot;
    hv_knob[HV_K_GROUPS] = 1, hv_knob[HV_K_NOCOPIES] = 1, hv_knob[HV_K_JITSEGS] = 16;
    hv_knob[HV_K_SITES] = hot ? 2 : 0, hv_knob[HV_K_GSITES] = hot ? 14 : 0;
    memset(pt, 0, 4 * PAGE), memset(ram, 0, PAGES * PAGE);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[VA >> 47] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    for (uint32_t p = 0; p < 12; p++) *leaf(VA + p * PAGE) = desc(p, p < 8 ? 3 : 1);
    for (uint32_t i = 8 * PAGE; i < 10 * PAGE; i += 8) ram[i] = (uint8_t)(i / 8 % 5);
    web();
    m.stop_pc = VEC + 0x400;
    hv_flush_blocks(&m);
    for (int i = 0; i < 2; i++) {
        HvCpu *q = &cpu[i];
        hv_cpu_reset_index(q, &m, (uint32_t)i);
        q->cpacr_el1 = 3u << 20, q->mair_el1 = 0xff, q->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32, q->vbar_el1 = VEC, q->ttbr0_el1 = PT;
        q->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        hv_tlb_flush(q);
    }
}
static uint64_t go(int i, uint64_t times) { /* what one pass added, or 0 */
    HvCpu *q = &cpu[i];
    q->el = 0, q->daif = 0, q->spsel = 0, q->pc = VA + 4 * place(0), q->x[0] = 0, q->x[1] = DATA + PAGE - 8, q->x[2] = OWN + (uint64_t)i * PAGE, q->x[20] = times;
    int ok = hv_run(q) == HV_EXIT_HALT && q->esr_el1 >> 26 == 0x15 && !q->x[20] && q->x[0] % times == 0;
    return ok ? q->x[0] / times : 0;
}

/* Every exit goes to its stub, or to what its slot says: straight, or through a far jump no other exit has. With no CPU running. */
typedef struct { uint32_t chained, direct, own, by_stub, taken, dead, first; } Exits;
static int by_address(const void *a, const void *b) { uintptr_t x = *(const uintptr_t *)a, y = *(const uintptr_t *)b; return x < y ? -1 : x > y; }
static Exits consistent(const char *when) {
    Exits r = {0};
    uint32_t bad = 0, wrong = 0, twice = 0, n = 0, np = 0;
    const char *why = "";
    long long at = 0;
    uintptr_t *jumps = malloc((m.nslots + 1) * sizeof *jumps), *pools = malloc((m.nslots + 1) * sizeof *pools);
    for (uint32_t i = 0; i < m.nslots; i++) {
        uint32_t *site = hv_slot_dec(&m, m.slot_site[i]), *stub = hv_slot_dec(&m, m.slot_stub[i]);
        if (!site || !stub) continue;
        uint32_t *x = hv_exits_of(stub);
        if (x) pools[np++] = (uintptr_t)x;
        const uint32_t *to = *site == 0xd503201f ? site + (site[1] == 0xd503201f ? 2 : 1) : site + ((int32_t)(*site << 6) >> 6), *code = (const uint32_t *)(uintptr_t)m.slots[i];
        if (*site == 0xd503201f && code == site + 1) to = code;
        if (!code) { if (to != stub) bad++, why = "an empty slot"; continue; }
        r.chained++;
        if (to == code) r.direct++;
        else if (to == stub) r.by_stub++;
        else if (to[0] == 0x5800004f && to[1] == 0xd61f01e0) {
            uint64_t lit;
            memcpy(&lit, to + 2, 8);
            wrong += lit != m.slots[i];
            jumps[n++] = (uintptr_t)to;
        } else bad++, why = "a B";
        uint32_t *cond = hv_slot_dec(&m, m.slot_cond[i]); /* the branch before it goes there too, or to the exit's B */
        if (cond && (*cond & 0x7e000000) != 0x36000000) {
            const uint32_t *c = cond + ((*cond & 0x7c000000) == 0x14000000 ? (int32_t)(*cond << 6) >> 6 : (int32_t)(*cond << 8) >> 13);
            if (c != site && c != to && c != code) bad++, why = "a conditional branch", at = (long long)(c - site);
        }
    }
    for (uint32_t i = 0; i < HV_HOT_MAX && m.hots; i++) { /* HV_HOT: a first translation leads to the second, whoever comes by it */
        const HvHot *h = &m.hots[i];
        if (!h->b || !h->code) continue;
        r.first++;
        if ((*h->first & 0xfc000000) != 0x14000000 || h->first + ((int32_t)(*h->first << 6) >> 6) != h->code || h->b->code != h->code) bad++, why = "a first translation";
    }
    qsort(jumps, n, sizeof *jumps, by_address), qsort(pools, np, sizeof *pools, by_address);
    for (uint32_t i = 1; i < n; i++) twice += jumps[i] == jumps[i - 1];
    for (uint32_t i = 0; i < np; i++) {
        if (i && pools[i] == pools[i - 1]) continue;
        const uint32_t *x = (const uint32_t *)pools[i];
        uint32_t maps = (x[HV_EXITS_N] + 31) / 32;
        for (uint32_t k = 0; k < x[HV_EXITS_N]; k++) r.taken += x[HV_EXITS_MAPS + k / 32] >> k % 32 & 1, r.dead += x[HV_EXITS_MAPS + maps + k / 32] >> k % 32 & 1;
    }
    r.own = n;
    if (bad || wrong || twice || r.taken != r.own + r.dead) {
        if (failures++ < 40) printf("  FAIL %s: %u exits go somewhere else (%s, %lld), %u far jumps too, %u are shared; %u taken for %u and %u dead\n", when, bad, why, at, wrong, twice, r.taken, r.own, r.dead);
    }
    checks++;
    free(jumps), free(pools);
    return r;
}

static uint64_t instructions(void) {
    struct rusage_info_v4 r;
    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r);
    return r.ri_instructions;
}

/* Blocks are made as they first run, each next to the one before: every page's again, apart from the others'. */
static void scatter(void) {
    for (uint32_t p = 0; p < 4; p++) go(0, 2), hv_invalidate_code(&m, RAM + p * PAGE);
    go(0, 2);
}

static void one_cpu(int anyva, int pad) {
    const uint64_t good = pass(0);
    char name[64];
    snprintf(name, sizeof name, "HV_ANYVA %d, %s", anyva, pad ? "far apart" : "near");
    HvCpu *q = &cpu[0];
    scatter();
    for (int i = 0; i < 3; i++) check(go(0, 3) == good, name, i);
    Exits r = consistent(name);
    const int cross = anyva != 1; /* HV_ANYVA 1 chains nothing to other pages */
    check(r.chained > (cross ? BLOCKS : 40) && (pad ? !cross || (r.own > 60 && r.direct > 40) : !r.own && r.direct == r.chained) && !r.by_stub, "exits are chained, each straight or by its own jump", r.own);
    uint64_t v = q->icount;
    check(go(0, 10) == good, name, 10);
    uint64_t few = q->icount - v;
    v = q->icount;
    check(go(0, 500) == good, name, 500);
    check(q->icount - v <= few + 2, "visits to the dispatcher in 500 passes", (long long)(q->icount - v));
    /* Page p is written: what other pages chained into it goes back to its stubs; a jump that had is not for another exit yet. */
    for (uint32_t p = 0; p < 4; p++) {
        uint64_t dead = m.stats.far_dead;
        hv_invalidate_code(&m, RAM + p * PAGE);
        Exits was = r;
        r = consistent("after a write");
        check(!pad || !cross || (r.dead > was.dead && r.taken == was.taken && m.stats.far_dead > dead), "their jumps are kept until every CPU has been out", r.dead);
        check(go(0, 2) == good && go(0, 2) == good, "after a write", p);
        r = consistent("after a write and a run");
    }
    /* Pages 1 and 2 elsewhere, with other numbers, and back: exits chained into them must look the new ones up. */
    for (int i = 0; i < 6; i++) {
        uint32_t other = i % 2 ? 0 : i % 4 ? 2 : 6;
        for (uint32_t p = 1; p < 3; p++) *leaf(VA + p * PAGE) = desc(p + (other >> p & 1) * 4, 3), hv_tlb_flush_va(q, VA + p * PAGE);
        uint64_t got = go(0, 2), want = pass(other);
        check(got == want, "with pages mapped elsewhere", (long long)(got - want));
        got = go(0, 2);
        check(got == want, "with pages mapped elsewhere, again", (long long)(got - want));
        consistent("with pages mapped elsewhere");
        uint64_t visits = q->icount;
        check(go(0, 300) == want && q->icount - visits < 300, "visits to the dispatcher with pages mapped elsewhere", (long long)(q->icount - visits));
    }
    /* Segments go one after another, and what they had with them. */
    uint64_t unchained = m.stats.evict_unchained;
    for (uint32_t i = 0; i < 2 * m.jit.nseg + 3; i++) {
        hv_evict_blocks(&m);
        uint32_t seg = hv_jit_seg_of(&m, m.jit.base + m.jit.used);
        for (size_t mb = 0; mb < m.jit.seg_words; mb += 1 << 18) { /* nothing may lead there: the ends of each 1 MB, where the code is */
            uint32_t *at = m.jit.base + (size_t)seg * m.jit.seg_words + mb;
            hv_jit_poison(&m.jit, at, 8192), hv_jit_poison(&m.jit, at + (1 << 18) - 16384, 16384);
        }
        consistent("after an eviction");
        check(go(0, 2) == good, "after an eviction", i);
        r = consistent("after an eviction and a run");
    }
    check(!pad || m.stats.evict_unchained > unchained + (cross ? 50 : 5), "exits unchained by evictions", (long long)(m.stats.evict_unchained - unchained));
    if (!pad) return;
    /* No jumps left in any piece: the shared way does. Dead ones are there again after an eviction. */
    hv_flush_blocks(&m);
    hv_evict_blocks(&m);
    check(go(0, 1) == good, "before the jumps are used up", 0);
    uint32_t all = ~0u;
    for (uint32_t i = 0; i < m.nslots; i++) {
        uint32_t *x = hv_exits_of(hv_slot_dec(&m, m.slot_stub[i]));
        if (x) for (uint32_t k = 0; k < (x[HV_EXITS_N] + 31) / 32; k++) hv_jit_write(&m.jit, &x[HV_EXITS_MAPS + k], &all, 4);
    }
    hv_jit_finish(&m.jit, m.jit.base, 1);
    uint64_t shared = m.stats.far_shared;
    for (uint32_t p = 1; p < 3; p++) *leaf(VA + p * PAGE) = desc(p + 4, 3), hv_tlb_flush_va(q, VA + p * PAGE);
    for (int i = 0; i < 3; i++) check(go(0, 2) == pass(6), "with no jumps left", i);
    for (uint32_t p = 1; p < 3; p++) *leaf(VA + p * PAGE) = desc(p, 3), hv_tlb_flush_va(q, VA + p * PAGE);
    hv_invalidate_code(&m, RAM + 0 * PAGE);
    for (int i = 0; i < 3; i++) check(go(0, 2) == good, "with no jumps left", 3 + i);
    check(m.stats.far_shared > shared, "exits that share a jump", (long long)(m.stats.far_shared - shared));
}

static void dead_again(void) { /* the rule by itself */
    fresh(1, 0, 0, 0);
    go(0, 1);
    uint32_t *x = NULL, *stub = NULL, *site = NULL;
    for (uint32_t i = 0; i < m.nslots && !x; i++) x = hv_exits_of(stub = hv_slot_dec(&m, m.slot_stub[i])), site = hv_slot_dec(&m, m.slot_site[i]);
    if (!x) { check(0, "no short exit", 0); return; }
    uint32_t n = x[HV_EXITS_N], insn, was = *site;
    check(n == 2048, "far jumps in 1 MB", n);
    uint32_t *first = NULL, *j = NULL;
    for (uint32_t i = 0; i < n; i++) {
        j = hv_far_jump(&m, x, m.jit.base + i);
        if (!i) first = j;
        if (!j) break;
        insn = 0x14000000u | (uint32_t)((j - site) & 0x3ffffff), hv_jit_write(&m.jit, site, &insn, 4);
        if (i % 2) hv_far_free(&m, site, stub, 0);
    }
    check(first && j && !hv_far_jump(&m, x, m.jit.base), "as many as there are, and no more", 0);
    m.stats.evictions++; /* every CPU has been out: they go to themselves, and are free once it has been again */
    check(!hv_far_jump(&m, x, m.jit.base) && !hv_far_jump(&m, x, m.jit.base), "none before the second eviction", 0);
    uint32_t selves = 0, *jumps = (uint32_t *)((uintptr_t)first);
    for (uint32_t i = 0; i < n; i++) { uint64_t t; memcpy(&t, jumps + 4 * i + 2, 8); selves += t == (uintptr_t)(jumps + 4 * i); }
    check(selves == n / 2, "the dead ones go to themselves", selves);
    m.stats.evictions++;
    uint32_t again = 0;
    while (again < n && hv_far_jump(&m, x, m.jit.base)) again++;
    check(again == n / 2, "the dead ones again after that", again);
    insn = 0x14000000u | (uint32_t)((first - site) & 0x3ffffff), hv_jit_write(&m.jit, site, &insn, 4);
    hv_far_free(&m, site, stub, 1);
    uint64_t to;
    memcpy(&to, first + 2, 8);
    check(to == (uintptr_t)first, "a free one goes to itself", 0);
    check(hv_far_jump(&m, x, m.jit.base) == first, "and is there at once", 0);
    hv_jit_write(&m.jit, site, &was, 4), hv_jit_finish(&m.jit, site, 1);
    hv_flush_blocks(&m);
}

static uint64_t all_own, all_dead, all_first;
static void *runner(void *arg) {
    int i = (int)(intptr_t)arg;
    uint64_t a = pass(0), b = pass(2);
    while (!atomic_load(&stop)) {
        HvCpu *q = &cpu[i];
        uint64_t n = 5;
        go(i, n);
        /* Page 1 may change at any time: each of its 60 blocks adds 1000 more or not. */
        uint64_t x = q->x[0] - n * a;
        if (q->esr_el1 >> 26 != 0x15 || q->x[20] || x % 1000 || x > n * (b - a)) { atomic_store(&stop, 1); check(0, "the sum, or how it ended", (long long)x); }
    }
    return NULL;
}
static void *sampler(void *unused) {
    while (!atomic_load(&stop)) hv_hot_sample(&m), hv_machine_kick_all(&m), usleep(20);
    return unused;
}

/* Two CPUs run it while page 1 is mapped to its other copy and back, with TLBIs, code is written, segments go and everything is flushed. Once
   both have done the TLBI, neither may be in the copy that went. */
static void race(int anyva, int pad, int hot, double secs) {
    fresh(1, anyva, pad, hot);
    atomic_store(&stop, 0);
    pthread_t th[3];
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, runner, (void *)(intptr_t)i);
    if (hot) pthread_create(&th[2], NULL, sampler, NULL);
    uint64_t t0 = mach_absolute_time(), moves = 0, late = 0, evictions = m.stats.evictions, dead = m.stats.far_dead, own = m.stats.far_own, made = m.hot_stats.made;
    uint32_t r = 1, copy = 0;
    alarm(60);
    while (!atomic_load(&stop) && mach_absolute_time() - t0 < (uint64_t)(secs * 24e6)) {
        usleep(100 + rnd(&r) % (pad ? 6000 : 3000));
        uint32_t what = rnd(&r) % 16;
        if (what == 0) __atomic_store_n(&m.flush_pending, 1, __ATOMIC_SEQ_CST), hv_machine_kick_all(&m);
        else if (what < 3) __atomic_store_n(&m.flush_pending, HV_FLUSH_EVICT, __ATOMIC_SEQ_CST), hv_machine_kick_all(&m);
        else if (what < 9) hv_dma_written(&m, RAM + rnd(&r) % 8 * PAGE, 4);
        else {
            copy ^= 1;
            __atomic_store_n(leaf(VA + PAGE), desc(1 + 4 * copy, 3), __ATOMIC_SEQ_CST);
            uint64_t seq[2], was[2];
            for (int i = 0; i < 2; i++) seq[i] = hv_cpu_post_tlbi(&cpu[i], 0, 8, 7, 1, (VA + PAGE) >> 12);
            for (int i = 0; i < 2; i++) while (!atomic_load(&stop) && __atomic_load_n(&m.percpu[i].ack_seq, __ATOMIC_SEQ_CST) < seq[i]) usleep(10);
            if (atomic_load(&stop)) break;
            for (int i = 0; i < 2; i++) was[i] = __atomic_load_n((uint64_t *)(void *)(ram + (10 + i) * PAGE + 8 * (copy ^ 1)), __ATOMIC_SEQ_CST);
            usleep(200);
            for (int i = 0; i < 2; i++) late += __atomic_load_n((uint64_t *)(void *)(ram + (10 + i) * PAGE + 8 * (copy ^ 1)), __ATOMIC_SEQ_CST) != was[i];
            moves++;
        }
    }
    usleep(30000);
    atomic_store(&stop, 1);
    for (int i = 0; i < 2 + !!hot; i++) pthread_join(th[i], NULL);
    alarm(0);
    all_first += consistent("after the race").first;
    if (pad) all_own += m.stats.far_own - own, all_dead += m.stats.far_dead - dead;
    check(!late, "a CPU was in the page that went after its TLBI", (long long)late);
    check(moves > 10 && m.stats.evictions > evictions + 5 && (!pad || m.stats.far_own > own + 10) && (!hot || m.hot_stats.made > made + 20), "the race has all of it", (long long)moves);
    printf("  two CPUs, HV_ANYVA %d%s%s: %llu TLBIs, %llu evictions, %llu far jumps taken, %llu given back as CPUs ran, %llu second translations\n", anyva, pad ? ", far apart" : "", hot ? ", HV_HOT" : "",
           (unsigned long long)moves, (unsigned long long)(m.stats.evictions - evictions), (unsigned long long)(m.stats.far_own - own), (unsigned long long)(m.stats.far_dead - dead), (unsigned long long)(m.hot_stats.made - made));
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    signal(SIGALRM, hung);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    if (hv_machine_init(&m, 1024ull << 20)) return 1;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);
    alarm(60);
    for (int pad = 0; pad < 2; pad++) { /* what a pass costs, all of it chained */
        double each[2];
        for (int on = 0; on < 2; on++) {
            fresh(on, 0, pad * FAR, 0);
            uint64_t good = pass(0), a = 0, b = 0;
            scatter();
            for (int i = 0; i < 3; i++) check(go(0, 2) == good, "the web", i);
            a = instructions(), go(0, 1000), a = instructions() - a;
            b = instructions(), go(0, 11000), b = instructions() - b;
            each[on] = (double)(b - a) / 10000 / BLOCKS;
        }
        printf("  %s: %.2f host instructions a block with each exit's own stub, %.2f with short ones\n", pad ? "far apart" : "near", each[0], each[1]);
        if (!pad) check(each[1] < each[0] + 0.3, "no instruction more for an exit chained straight", (long long)(each[1] * 100));
    }
    dead_again();
    for (int anyva = 0; anyva < 3; anyva++) for (int pad = 0; pad < 2; pad++) fresh(1, anyva, pad * FAR, 0), alarm(60), one_cpu(anyva, pad), alarm(0);
    double secs = getenv("SECS") ? atof(getenv("SECS")) : 1;
    for (int anyva = 0; anyva < 3; anyva += 2) for (int pad = 0; pad < 2; pad++) for (int hot = 0; hot < 2; hot++) race(anyva, pad * FAR, hot, secs);
    check(all_own > 500 && all_dead > 50, "far jumps given back while CPUs ran", (long long)all_dead);
    check(all_first > 10, "second translations at the end of the races", (long long)all_first);
    printf("short exits: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
