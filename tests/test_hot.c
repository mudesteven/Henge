// HV_HOT: a block that runs a lot is translated a second time (hot.c). When, where to, what leads there, whose the entries of
// HvCpu.sites are; and all of it while the guest's page tables change, code is written, segments are taken back and everything is flushed.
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
#include "translate.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull
#define VEC 0x600000000ull
#define PAGES 24 /* 0-15 code, 16 and 17 data, 18 and 19 the CPUs' own */
#define DATA (VA + 16 * PAGE)
#define OWN (VA + 18 * PAGE)
#define FUNCS 1200u

static HvMachine m;
static HvCpu cpu[2];
static uint8_t *pt, *ram;
static int failures, checks;
static _Atomic int stop;

static void check(int ok, const char *what, long long n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL %s (%lld)\n", what, n);
}
static uint64_t *leaf(uint64_t va) { return (uint64_t *)(void *)pt + 6144 + (va >> 14 & 0x7ff); }
static uint64_t desc(uint32_t page, uint32_t ap) { return (RAM + page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | ap << 6; }

/* Function k is 10 instructions: x0 += the k'th word of the data, kept in the CPU's own page on the way. */
static uint64_t func(uint32_t k) { return VA + PAGE + k / 400 * PAGE + k % 400 * 40; }
static uint32_t *at(uint64_t va) { return (uint32_t *)(void *)(ram + (va - VA)); }
static uint32_t bl(uint64_t from, uint64_t to) { return 0x94000000u | ((uint32_t)((int64_t)(to - from) / 4) & 0x3ffffff); }

static void fresh(int hot) {
    hv_knob[HV_K_HOT] = hot, hv_knob[HV_K_SITES] = 2, hv_knob[HV_K_GSITES] = 14;
    hv_knob[HV_K_NOCOPIES] = 0; /* the counts below are of entries that groups' plain copies use too */
    memset(pt, 0, 4 * PAGE), memset(ram, 0, PAGES * PAGE);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[VA >> 47] = (PT + PAGE) | 3, t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3, t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    for (uint32_t p = 0; p < PAGES; p++) *leaf(VA + p * PAGE) = desc(p, p < 16 ? 3 : 1);
    uint32_t *c = at(VA), n = 0;
    c[n++] = 0xd2800000; /* movz x0, #0 */
    for (uint32_t k = 0; k < FUNCS; k++, n++) c[n] = bl(VA + 4 * n, func(k));
    c[n++] = 0xeb14001f; /* cmp x0, x20 */
    c[n++] = 0x54000081; /* b.ne out */
    c[n++] = 0xd10006b5; /* sub x21, x21, #1 */
    c[n] = 0xb4000055, n++; /* cbz x21, out */
    c[n] = 0x14000000u | (-n & 0x3ffffff), n++; /* b the start */
    c[n++] = 0xd4000001; /* out: svc */
    for (uint32_t k = 0; k < FUNCS; k++) {
        uint32_t *f = at(func(k)), i = 0;
        f[i++] = 0xf9400000u | (k % 1024) << 10 | 1 << 5 | 3; /* ldr x3, [x1, #k * 8] */
        f[i++] = 0x8b030000;                                    /* add x0, x0, x3 */
        f[i++] = 0xf9000000u | (k % 1024) << 10 | 2 << 5;       /* str x0, [x2, #k * 8] */
        f[i++] = 0xf9400000u | (k % 1024) << 10 | 2 << 5;       /* ldr x0, [x2, #k * 8] */
        f[i] = 0xd65f03c0;
    }
    for (uint32_t p = 16; p < 18; p++) for (uint32_t k = 0; k < 1024; k++) { uint64_t v = k + 1; memcpy(ram + p * PAGE + 8 * k, &v, 8); }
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
static uint64_t sum(void) { uint64_t s = 0; for (uint32_t k = 0; k < FUNCS; k++) s += k % 1024 + 1; return s; }
static int go(int i, uint64_t pc, uint64_t times) {
    HvCpu *q = &cpu[i];
    q->el = 0, q->daif = 0, q->spsel = 0, q->pc = pc, q->x[1] = DATA, q->x[2] = OWN + (uint64_t)i * PAGE, q->x[20] = sum(), q->x[21] = times;
    if (pc != VA) q->x[0] = 5, q->x[30] = VA + 4 * (FUNCS + 6); /* a function on its own */
    return hv_run(q) == HV_EXIT_HALT && q->esr_el1 >> 26 == 0x15;
}
static HvBlock *block(uint64_t va) {
    for (uint32_t h = 0; h < HV_BLOCK_HASH; h++) for (HvBlock *b = m.hash[h]; b; b = b->next) if (b->pa == RAM + (va - VA) && b->ram->page_gen[b->pg] == b->gen) return b;
    return NULL;
}
/* CPU 0 was found at `at`, in a block of the page of its pc. */
static void sample(const uint32_t *where, uint64_t va) { cpu[0].pc = va, hv_hot_sampled(&cpu[0], where, 0); }
static int second(const HvBlock *b) { return (size_t)(b->code - m.jit.base) % m.jit.seg_words < m.jit.arena; }

/* A stack of its own for signals, as hv_vm_prepare_cpu_thread gives a CPU's thread: only then is a look a signal (HV_HOT_SIGNAL). */
static void own_stack(void) {
    stack_t ss = {.ss_sp = malloc(1u << 16), .ss_size = 1u << 16, .ss_flags = 0};
    if (!ss.ss_sp || sigaltstack(&ss, NULL)) check(0, "a stack for signals", 0);
}
static int with_stack;
static void *runner(void *arg) {
    int i = (int)(intptr_t)arg;
    if (with_stack) own_stack();
    while (!atomic_load(&stop)) {
        int ok = go(i, VA, 20);
        if (!ok || cpu[i].x[0] != sum()) { atomic_store(&stop, 1); check(0, "the sum, or how it ended", (long long)cpu[i].x[0]); }
    }
    return NULL;
}
static void *sampler(void *unused) {
    (void)unused;
    while (!atomic_load(&stop)) hv_hot_sample(&m), hv_machine_kick_all(&m), usleep(20);
    return NULL;
}

/* The sampler by itself: a loop of three blocks, two of them only reached by branches forward, which do not look at exit_req. */
#define LOOP (VA + 10 * PAGE)
#define INNER (LOOP + 6 * 4)
static void loop_code(void) {
    static const uint32_t c[] = {
        0xf9400023, /* loop: ldr x3, [x1] */
        0x14000003, /* b 1f */
        0, 0,
        0x14000002, /* 1: b inner */
        0,
        0xf9400424, /* inner: ldr x4, [x1, #8] */
        0xd10006b5, /* sub x21, x21, #1 */
        0xb5ffff15, /* cbnz x21, loop */
        0xd4000001,
    };
    memcpy(at(LOOP), c, sizeof c);
}
static void sampler_test(int signals) {
    pthread_t th;
    uint64_t sig0 = m.hot_stats.signalled;
    hv_knob[HV_K_HOTSIGNAL] = signals != 0;
    fresh(1000000);
    loop_code();
    atomic_store(&stop, 0);
    pthread_create(&th, NULL, sampler, NULL);
    uint64_t was = m.hot_stats.samples, made = m.hot_stats.made, looks = m.hot_stats.looks;
    check(go(0, LOOP, 200000000), "the loop", 0);
    check(m.hot_stats.samples - was > 100 && m.hot_stats.looks == looks, "nothing runs a lot: no CPU is stopped", (long long)(m.hot_stats.looks - looks));
    atomic_store(&stop, 1), pthread_join(th, NULL);

    fresh(4);
    loop_code();
    atomic_store(&stop, 0);
    pthread_create(&th, NULL, sampler, NULL);
    HvBlock *b = NULL;
    for (int i = 0; i < 40 && !(b && second(b)); i++) check(go(0, LOOP, 20000000), "the loop", 1), b = block(INNER);
    check(b && second(b), "a block inside the loop is found too", (long long)(m.hot_stats.made - made));
    b = block(LOOP);
    check(b && second(b), "and the loop's first", 0);
    /* Now there is no news: nearly all turns leave the CPU alone. */
    check(go(0, LOOP, 100000000), "the loop", 2);
    was = m.hot_stats.samples, looks = m.hot_stats.looks;
    check(go(0, LOOP, 400000000), "the loop", 3);
    was = m.hot_stats.samples - was, looks = m.hot_stats.looks - looks;
    check(was > 100 && looks && looks * 8 < was, "seldom stopped once all is translated again", (long long)(looks * 1000 / (was + 1)));
    atomic_store(&stop, 1), pthread_join(th, NULL);
    /* 1: looks are signals; -1: the knob is on, but the thread has no stack for them: it is stopped as before; 0: the knob is off. */
    uint64_t sig = m.hot_stats.signalled - sig0;
    check(signals > 0 ? sig > 0 : !sig, signals > 0 ? "the looks were signals" : "no signal without a stack of its own", (long long)sig);
    hv_knob[HV_K_HOTSIGNAL] = 0;
}

/* HV_HOT_FULLSEG=1: segments as long as a B reaches back, 2^25 words. 256 MB in two (HV_JIT_SEGMENTS=2), as 1 GB in eight. */
static void fullseg_test(void) {
    hv_knob[HV_K_JITSEGS] = 2, hv_knob[HV_K_HOTFULLSEG] = 1;
    fresh(1);
    check(m.jit.nseg == 4, "not a word more than 2^25 a segment", (long long)m.jit.seg_words);
    hv_knob[HV_K_JITCAP] = 256, hv_knob[HV_K_HOTFULLSEG] = 0; /* of it, 256 MB */
    fresh(1);
    check(m.jit.seg_words == 1u << 24 && m.jit.nseg == 4, "under 30 M words a segment, as before", (long long)m.jit.seg_words);
    hv_knob[HV_K_HOTFULLSEG] = 1;
    fresh(1);
    size_t seg = m.jit.seg_words;
    check(seg == 1u << 25 && m.jit.nseg == 2 && m.jit.arena == seg / 16, "2^25 words a segment", (long long)seg);
    /* The farthest a first translation is from its second: the last word of a segment to the first of its arena. Run it. */
    uint32_t *first = m.jit.base, *last = m.jit.base + seg - 1, b = hv_chain_insn(last, first);
    check(b == (0x14000000u | (uint32_t)(-(int64_t)(seg - 1) & 0x3ffffff)), "the B from the far end", b);
    static const uint32_t ret42[2] = {0xd2800540, 0xd65f03c0}; /* movz x0, #42; ret */
    hv_jit_write(&m.jit, first, ret42, sizeof ret42), hv_jit_finish(&m.jit, first, 2);
    hv_jit_write(&m.jit, last, &b, 4), hv_jit_finish(&m.jit, last, 1);
    check(b && ((uint64_t (*)(void))(void *)last)() == 42, "runs", 0); /* not a 0 word: that would stop the test */
    check(!hv_chain_insn(last + 2, first), "a word more would not reach", 0);

    /* Real blocks at the far end: the CPU's next chunk is the segment's last 1 MB, and their second translations go to
       its arena, more than 30 M words back. */
    fresh(1);
    check(hv_jit_reserve(&m.jit, seg - m.jit.arena - 256 * 1024) == m.jit.base + m.jit.arena, "the segment, but its last chunk", 0);
    check(go(0, VA, 2) && cpu[0].x[0] == sum(), "the program at the far end", 0);
    HvBlock *bl;
    for (uint32_t k = 0; k < FUNCS; k++) if ((bl = block(func(k))) && !second(bl)) sample(bl->code, func(k));
    int64_t farthest = 0;
    int moved = 0, wrong = 0;
    for (uint32_t k = 0; k < FUNCS; k++) {
        if (!(bl = block(func(k))) || !second(bl) || bl->hot == HV_HOT_NEVER) continue;
        const uint32_t *from = m.hots[bl->hot - 1].first;
        if ((size_t)(from - m.jit.base) >= seg) continue; /* placed in the next segment */
        int64_t off = bl->code - from;
        moved++, wrong += *from != (0x14000000u | (uint32_t)(off & 0x3ffffff)) || (size_t)(bl->code - m.jit.base) >= m.jit.arena;
        if (off < farthest) farthest = off;
    }
    check(moved > 50 && !wrong, "second translations in segment 0's arena, the first leading there", moved * 1000 + wrong);
    check(farthest < -(30ll << 20), "farther back than 30 M words", farthest);
    check(go(0, VA, 3) && cpu[0].x[0] == sum(), "the program through them", 0);
    for (int i = 0; i < 3; i++) hv_evict_blocks(&m);
    check(go(0, VA, 3) && cpu[0].x[0] == sum(), "and after every segment went", 0);
    hv_knob[HV_K_JITSEGS] = 0, hv_knob[HV_K_HOTFULLSEG] = 0, hv_knob[HV_K_JITCAP] = 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    if (hv_machine_init(&m, (256 << 20) + (64 << 10))) return 1; /* two segments of 2^25 words and a little (fullseg_test) */
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0), hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);

    /* When, where to and what leads there. */
    fresh(3);
    check(go(0, VA, 2) && cpu[0].x[0] == sum(), "the program", 0);
    HvBlock *b = block(func(7));
    uint32_t *from = b->code;
    check(*from == 0xd503201f && !second(b), "a first translation begins with a NOP", *from);
    for (int i = 0; i < 2; i++) sample(from + 2, func(7));
    check(b->code == from && !m.hot_stats.made, "not yet", (long long)m.hot_stats.made);
    sample(from + 2, func(1000));
    check(b->code == from && m.hot_stats.retry == 1, "not while it is not mapped here", (long long)m.hot_stats.retry);
    sample(from + 2, func(7));
    check(second(b) && m.hot_stats.made == 1 && hv_jit_seg_of(&m, from) == hv_jit_seg_of(&m, b->code), "translated again, in its segment's arena", (long long)m.hot_stats.made);
    check((*from & 0xfc000000) == 0x14000000 && from + ((int32_t)(*from << 6) >> 6) == b->code, "the first leads to the second", *from);
    uint32_t *to = b->code;
    for (int i = 0; i < 9; i++) sample(from + 2, func(7)), sample(to + 2, func(7));
    check(b->code == to && m.hot_stats.made == 1 && m.hot_stats.hot == 9, "only once", (long long)m.hot_stats.hot);
    check(hv_block_at(&m, to + 2) == b, "whose code it is", 0);
    int used = 0, wrong = 0;
    hv_tlb_flush(&cpu[0]);
    check(go(0, VA, 2) && cpu[0].x[0] == sum(), "the program with a second translation", 1);
    for (int i = 0; i < HV_SITES; i++) used += cpu[0].sites[i].page != HV_TLB_INVALID, wrong += cpu[0].sites[i].page != HV_TLB_INVALID && m.site_owner[i] != b->hot;
    check(used && !wrong, "only its own entries are used", used);
    const uint32_t *old = block(func(8))->code; /* a block that has only its first */
    /* The code is written: neither translation runs again, and a sample of an old one does nothing. */
    at(func(7))[1] = 0x8b030063; /* add x3, x3, x3: x0 stays */
    hv_invalidate_code(&m, RAM + (func(7) - VA));
    for (int i = 0; i < 4; i++) sample(from, func(7)), sample(old, func(8));
    check(m.hot_stats.made == 1, "a block out of date is not translated again", (long long)m.hot_stats.made);
    check(go(0, func(7), 0) && cpu[0].x[0] == 5, "the new code", (long long)cpu[0].x[0]);

    /* Whose the entries are: never two blocks', until one has not run for long. Then there is room again. */
    fresh(1);
    go(0, VA, 1);
    for (int i = 0; i < 3; i++) for (uint32_t k = 0; k < FUNCS; k++) if ((b = block(func(k))) && !second(b)) sample(b->code, func(k));
    check(m.hot_stats.made > 1000 && m.hot_stats.no_site > 200 && !m.hot_stats.taken_back, "more than there are entries for", (long long)m.hot_stats.no_site);
    check(go(0, VA, 3) && cpu[0].x[0] == sum(), "the program, all of it translated again", 0);
    int none = 0, stack = 0; /* HV_SITE_STACK: the stack's part, never hot code's own */
    for (int i = 0; i < HV_SITES; i++)
        none += !m.site_owner[i], stack += m.site_stack && (i < HV_SITES_READ ? i >= HV_SITES_READ - HV_SITES_STACK_READ : i >= HV_SITES - HV_SITES_STACK_WRITE) && !m.site_owner[i];
    check(none == stack && stack == (m.site_stack ? HV_SITES_STACK_READ + HV_SITES_STACK_WRITE : 0), "entries nobody has", none);
    for (int i = 0; i < HV_HOT_MAX; i++) m.hots[i].seen -= 1000;
    at(func(3))[8] = 0;
    hv_invalidate_code(&m, RAM + (func(3) - VA));
    go(0, VA, 1);
    uint64_t short_of = m.hot_stats.no_site;
    for (int i = 0; i < 3; i++) for (uint32_t k = 0; k < 300; k++) if ((b = block(func(k))) && !second(b)) sample(b->code, func(k));
    check(m.hot_stats.taken_back > 500 && m.hot_stats.no_site == short_of, "entries taken back", (long long)m.hot_stats.taken_back);
    check(go(0, VA, 3) && cpu[0].x[0] == sum(), "the program after that", 0);
    /* A segment is taken back, and all of it. */
    for (int i = 0; i < 9; i++) hv_evict_blocks(&m);
    none = 0;
    for (int i = 0; i < HV_SITES; i++) none += !m.site_owner[i];
    for (int i = 0; i < HV_HOT_MAX; i++) none -= m.hots[i].b != NULL;
    for (size_t i = 0; i <= m.jit.capacity / 1024; i++) none -= m.hot_map[i] != 0;
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) none -= m.hot_room[i].piece != 0;
    check(none == HV_SITES && !m.nhot_slots, "nothing is left after every segment went", none);
    check(go(0, VA, 1) && cpu[0].x[0] == sum(), "the program after that too", 1);

    fullseg_test();

    sampler_test(0);
    sampler_test(-1);
    own_stack(); /* this thread's from now on */
    sampler_test(1);
    sampler_test(0); /* and the knob off: stopped, stack or not */

    /* All at once. The data page moves between two; the one left is spoiled once both CPUs have done the TLBI. */
    uint64_t made = 0, moves = 0, gone = 0;
    for (int round = 0; round < 6; round++) {
        int anyva = round % 3;
        hv_knob[HV_K_ANYVA] = anyva;
        fresh(1);
        with_stack = round >= 3, hv_knob[HV_K_HOTSIGNAL] = with_stack; /* the second three, with signals */
        uint64_t sig0 = m.hot_stats.signalled;
        uint64_t made0 = m.hot_stats.made, gone0 = m.hot_stats.gone;
        atomic_store(&stop, 0);
        pthread_t th[3];
        for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, runner, (void *)(intptr_t)i);
        pthread_create(&th[2], NULL, sampler, NULL);
        uint64_t t0 = mach_absolute_time();
        uint32_t page = 16, r = 1;
        while (!atomic_load(&stop) && mach_absolute_time() - t0 < 24000000ull) {
            r = r * 1664525u + 1013904223u;
            usleep(200 + (r >> 20 & 2047));
            int what = r >> 28;
            if (what < 1 || (what < 4 && m.jit.seg_words)) {
                __atomic_store_n(&m.flush_pending, what < 1 ? 1 : HV_FLUSH_EVICT, __ATOMIC_SEQ_CST), hv_machine_kick_all(&m);
            } else if (what < 6) {
                hv_dma_written(&m, RAM + (func(r >> 8 & 1023) - VA), 4); /* the same code again */
            } else {
                uint32_t next = page ^ 1;
                for (uint32_t k = 0; k < 1024; k++) { uint64_t v = k + 1; memcpy(ram + next * PAGE + 8 * k, &v, 8); }
                __atomic_store_n(leaf(DATA), desc(next, 1), __ATOMIC_SEQ_CST);
                uint64_t seq[2];
                for (int i = 0; i < 2; i++) seq[i] = hv_cpu_post_tlbi(&cpu[i], 0, 8, 7, 1, DATA >> 12);
                for (int i = 0; i < 2; i++) while (!atomic_load(&stop) && __atomic_load_n(&m.percpu[i].ack_seq, __ATOMIC_SEQ_CST) < seq[i]) usleep(10);
                if (atomic_load(&stop)) break;
                memset(ram + page * PAGE, 0x55, PAGE);
                page = next, moves++;
            }
        }
        atomic_store(&stop, 1);
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
        made += m.hot_stats.made - made0, gone += m.hot_stats.gone - gone0;
        if (with_stack) check(m.hot_stats.signalled > sig0, "signals in the race", anyva);
    }
    hv_knob[HV_K_HOTSIGNAL] = 0;
    check(made > 100 && moves > 50 && gone, "second translations made in the race", (long long)made);
    printf("hot code: %d checks, %d failures; in the race %llu second translations (%llu taken back with their segment), %llu TLBIs\n", checks, failures, (unsigned long long)made,
           (unsigned long long)gone, (unsigned long long)moves);
    return failures != 0;
}
