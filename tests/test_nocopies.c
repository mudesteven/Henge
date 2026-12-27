// HV_NO_COPIES: a group of accesses whose check fails refills the TLB and tries again, once, or goes on in a block without
// groups that starts at the group. Random blocks must leave what they leave without groups (HV_GROUPS=0) and with plain copies,
// and what they do to a device; a check that keeps failing must end, chained; blocks and what they were chained to go together.
#include <libproc.h>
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
#include "sysreg.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define DEV 0x20000000ull
#define PAGE 16384u
#define PAGES 16u
#define VA 0x40000000ull
#define VEC 0x600000000ull
#define SVC 0xd4000001u
#define RW_KERNEL (1ull << 54 | 1ull << 53)
#define RO_KERNEL (2ull << 6 | 1ull << 54 | 1ull << 53)
#define RW_USER (1ull << 6 | 1ull << 54 | 1ull << 53)
#define RO_USER (3ull << 6 | 1ull << 54 | 1ull << 53)
/* Pages at VA: 0 code; 2, 3, 4 data, apart in memory; 5 a device; 6 nothing; 7 data, read-only; 8 more; 10 the code, to write;
   12 data; 9, 11 and 13 nothing, so that no store across a page's end reaches the code */
enum { CODE, DATA = 2, DEVICE = 5, NONE, RO, MORE, CODE_RW = 10, LAST = 12 };

static HvMachine m;
static HvCpu cpus[1];
static uint8_t *pt, *ram;
static int failures, checks, el;
static uint32_t seed = 1;
static uint64_t dev_sum, dev_n;

static uint32_t rnd(uint32_t n) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % n; }
static uint64_t dev_read(void *o, uint64_t off, unsigned size) { (void)o; dev_n++; dev_sum = dev_sum * 31 + off * 8 + size; return dev_n * 0x0101010101010101ull; }
static void dev_write(void *o, uint64_t off, uint64_t v, unsigned size) { (void)o; dev_n++; dev_sum = dev_sum * 37 + off * 8 + size + v * 131; }
static _Atomic uint64_t *pte(uint32_t page) { return (_Atomic uint64_t *)(void *)pt + 6144 + (VA >> 14 & 0x7ff) + page; }
static uint64_t desc(uint64_t pa, uint64_t attr) { return pa | 3 | 3u << 8 | 1u << 10 | attr; }

static void check(int ok, const char *what, uint64_t n) {
    checks++;
    if (!ok && failures++ < 40) printf("  FAIL el%d %s (%llu)\n", el, what, (unsigned long long)n);
}
static void hung(int s) {
    (void)s;
    static const char msg[] = "  FAIL a check that fails for ever is tried for ever\n";
    write(1, msg, sizeof msg - 1);
    _exit(1);
}

static void setup(int groups, int nocopies, int kstack, int sites) {
    memset(pt, 0, 4 * PAGE);
    if (hv_machine_init(&m, 64 << 20)) exit(1);
    hv_knob[HV_K_GROUPS] = groups, hv_knob[HV_K_NOCOPIES] = nocopies, hv_knob[HV_K_KSTACK] = kstack, hv_knob[HV_K_REGIONS] = 0;
    hv_knob[HV_K_SITES] = sites ? 2 : 0, hv_knob[HV_K_GSITES] = sites ? 14 : 0;
    hv_machine_add_ram(&m, PT, 4 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, PAGES * PAGE, ram, 0);
    hv_machine_add_mmio(&m, DEV, PAGE, NULL, dev_read, dev_write, "test device");
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)(void *)pt;
    t[0] = (PT + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    uint64_t rw = el ? RW_KERNEL : RW_USER, ro = el ? RO_KERNEL : RO_USER;
    atomic_store(pte(CODE), desc(RAM, el ? 2ull << 6 | 1ull << 54 : 3ull << 6 | 1ull << 53));
    atomic_store(pte(DATA), desc(RAM + 2 * PAGE, rw)), atomic_store(pte(DATA + 1), desc(RAM + 5 * PAGE, rw)), atomic_store(pte(DATA + 2), desc(RAM + 3 * PAGE, rw));
    atomic_store(pte(DEVICE), desc(DEV, rw));
    atomic_store(pte(RO), desc(RAM + 7 * PAGE, ro)), atomic_store(pte(MORE), desc(RAM + 9 * PAGE, rw));
    atomic_store(pte(CODE_RW), desc(RAM, rw)), atomic_store(pte(LAST), desc(RAM + 11 * PAGE, rw));
    HvCpu *c = &cpus[0];
    hv_cpu_reset_index(c, &m, 0);
    c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
    c->tcr_el1 = 16 | 2u << 14 | 16u << 16 | 1u << 30 | 5ull << 32;
    c->ttbr0_el1 = c->ttbr1_el1 = PT;
    c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
    c->vbar_el1 = VEC;
    hv_tlb_flush(c);
    m.stop_pc = VEC + 0x200, m.stop_pc2 = VEC + 0x400;
}

static uint32_t go(uint32_t at, uint64_t sp) {
    HvCpu *c = &cpus[0];
    c->el = (uint32_t)el, c->daif = 0xf << 6, c->spsel = (uint32_t)el, c->sp = sp, c->pc = VA + 4 * at, c->pstate_extra = 0;
    int r = hv_run(c);
    check(r == HV_EXIT_HALT, "run returned", (uint64_t)r);
    return (uint32_t)(c->esr_el1 >> 26);
}

/* A block at random: accesses that make groups, with things between them that must not happen twice. */
static const uint8_t regs[] = {0, 5, 6, 7, 8, 12, 15, 16, 18, 28, 30};
static uint32_t reg(void) { return regs[rnd(sizeof regs)]; }
static uint32_t make(uint32_t *c) {
    uint32_t n = 0, len = 4 + rnd(16);
    c[n++] = 0xd1000694; /* sub x20, x20, #1 */
    while (n < len) {
        uint32_t b = (uint32_t[]){1, 2, 31}[rnd(3)], t = reg(), t2 = reg();
        if (t2 == t) t2 = t == 5 ? 6 : 5;
        switch (rnd(13)) {
        case 0: case 1: c[n++] = 0xf9400000u | rnd(24) << 10 | b << 5 | t; break;               /* ldr x, [b, #] */
        case 2: case 3: c[n++] = 0xf9000000u | rnd(24) << 10 | b << 5 | t; break;               /* str x */
        case 4: c[n++] = 0xa9400000u | rnd(16) << 15 | t2 << 10 | b << 5 | t; break;            /* ldp x */
        case 5: c[n++] = 0xa9000000u | rnd(16) << 15 | t2 << 10 | b << 5 | t; break;            /* stp x */
        case 6: c[n++] = (rnd(2) ? 0xb9400000u : 0x39000000u) | rnd(32) << 10 | b << 5 | t; break; /* ldr w, strb */
        case 7: c[n++] = (rnd(2) ? 0xf8400400u : 0xf8000c00u) | (rnd(4) * 8 & 0x1ff) << 12 | b << 5 | t; break; /* ldr x, [b], #; str x, [b, #]! */
        case 8: c[n++] = (rnd(2) ? 0x3dc00000u : 0x3d800000u) | rnd(12) << 10 | b << 5 | rnd(4); break; /* ldr q, str q */
        case 9: c[n++] = rnd(2) ? 0xf940006au : 0xf900006au | rnd(4) << 10; break;               /* ldr x10, [x3]; str x10, [x3, #]: the device */
        case 10: if (n + 3 > len) break;
            c[n++] = 0xf940008b, c[n++] = 0x9100056b, c[n++] = 0xf900008b; break;                /* a number in memory at [x4] up by one */
        case 11: c[n++] = 0xf1000400u | 14u << 5 | 14; break;                                    /* subs x14, x14, #1 */
        case 12: c[n++] = 0x9a9f07e0u | 13; c[n++] = 0x8b0d0000u | 17 << 5 | 17; break;          /* cset x13, ne; add x17, x17, x13 */
        }
    }
    c[n] = 0xb5000000u | ((0u - n) & 0x7ffff) << 5 | 20, n++; /* cbnz x20, the start */
    c[n++] = SVC;
    return n;
}

typedef struct { uint64_t x[31], sp, nzcv, esr, far, elr, dev_n, dev_sum; uint8_t v[64]; } State;
static uint8_t (*mems[3])[PAGES * PAGE];

static void random_blocks(int count, int kstack, int sites) {
    static State st[3][4];
    uint8_t *first = malloc(PAGES * PAGE);
    for (int i = 0; i < 3; i++) if (!mems[i]) mems[i] = malloc(PAGES * PAGE);
    uint64_t refilled = 0, plain = 0, plain_blocks = 0, faults = 0;
    setup(1, 1, kstack, sites);
    HvCpu *c = &cpus[0];
    for (int k = 0; k < count; k++) {
        for (uint32_t i = 0; i < PAGES * PAGE; i += 4) { uint32_t v = seed = seed * 1664525u + 1013904223u; memcpy(first + i, &v, 4); }
        uint32_t *code = (uint32_t *)(void *)first;
        make(code);
        static const uint32_t pages[] = {DATA, DATA, DATA + 1, DATA + 2, DEVICE, NONE, RO, MORE, LAST};
        uint64_t base[3];
        for (int i = 0; i < 3; i++) {
            uint32_t p = pages[rnd(9)];
            base[i] = VA + p * PAGE + (rnd(2) ? PAGE - 8 * (1 + rnd(40)) : 8 * rnd(1500));
            if (i == 2) base[i] &= ~15ull;
        }
        uint64_t loops = 1 + rnd(4), start[31];
        for (int i = 0; i < 31; i++) start[i] = (uint64_t)rnd(1u << 24) << 32 | rnd(1u << 24);
        int flush = (int)rnd(3);
        for (int way = 0; way < 3; way++) { /* no groups; plain copies; none */
            hv_knob[HV_K_GROUPS] = way > 0, hv_knob[HV_K_NOCOPIES] = way == 2;
            memcpy(ram, first, PAGES * PAGE);
            hv_flush_blocks(&m);
            hv_tlb_flush(c);
            dev_n = dev_sum = 0;
            uint64_t r0 = c->group_stat[0], p0 = c->group_stat[1] + c->group_stat[2] + c->group_skips, b0 = m.stats.plain_blocks;
            for (int run = 0; run < 4; run++) {
                memcpy(c->x, start, sizeof start);
                c->x[1] = base[0] + (run == 3 ? 16 : 0), c->x[2] = base[1], c->x[3] = VA + DEVICE * PAGE + 128, c->x[4] = VA + MORE * PAGE + 8192, c->x[20] = loops;
                for (int i = 0; i < 4; i++) memset((uint8_t *)c->v + 16 * i, 0x11 * (i + 1), 16);
                c->nzcv = 0;
                if (flush && run == 2) flush == 1 ? hv_tlb_flush(c) : hv_tlb_flush_va(c, base[0]);
                alarm(20);
                uint32_t ec = go(0, base[2]);
                alarm(0);
                State *s = &st[way][run];
                memcpy(s->x, c->x, sizeof s->x), memcpy(s->v, c->v, 64);
                s->sp = el ? c->sp : c->sp_el0, s->nzcv = c->spsr_el1 & 0xf0000000u, s->esr = c->esr_el1, s->elr = c->elr_el1, s->dev_n = dev_n, s->dev_sum = dev_sum;
                s->far = ec == 0x15 ? 0 : c->far_el1;
                if (way == 2) faults += ec != 0x15;
            }
            memcpy(mems[way], ram, PAGES * PAGE);
            if (way == 2) refilled += c->group_stat[0] - r0, plain += c->group_stat[1] + c->group_stat[2] + c->group_skips - p0, plain_blocks += m.stats.plain_blocks - b0;
        }
        for (int way = 1; way < 3; way++) {
            int bad = -1;
            for (int run = 3; run >= 0; run--) if (memcmp(&st[0][run], &st[way][run], sizeof(State))) bad = run;
            check(bad < 0, way == 1 ? "a block with plain copies left something else, run" : "a block without copies left something else, run", (uint64_t)bad);
            check(!memcmp(mems[0], mems[way], PAGES * PAGE), way == 1 ? "a block with plain copies wrote something else, block" : "a block without copies wrote something else, block", (uint64_t)k);
        }
    }
    printf("  el%d%s%s: %d random blocks: %llu checks refilled, %llu on to a block without groups (%llu made), %llu faults\n", el, kstack ? ", HV_KSTACK" : "", sites ? ", sites" : "",
           count, (unsigned long long)refilled, (unsigned long long)plain, (unsigned long long)plain_blocks, (unsigned long long)faults);
    check(refilled > 100 && plain > 100 && plain_blocks > 100 && faults > 100, "the random blocks try all of it", 0);
    hv_machine_free(&m);
    free(first);
}

static uint64_t instructions(void) {
    struct rusage_info_v4 r;
    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r);
    return r.ri_instructions;
}

/* ldr x5, [x1]; ldr x6, [x1, #8]; ldr x7, [x1, #16]; subs x20, x20, #1; b.ne the start; svc */
static const uint32_t loop[] = {0xf9400025, 0xf9400426, 0xf9400827, 0xf1000694, 0x54ffff81, SVC};
/* the same reached by br x9 each time, from another block: subs; b.eq out; br x9 */
static const uint32_t by_br[] = {0xf9400025, 0xf9400426, 0xf9400827, 0xf1000694, 0x54000040, 0xd61f0120, SVC};

static uint64_t passes(uint64_t base, uint64_t n, uint64_t *insns) { /* visits to the dispatcher for n passes */
    HvCpu *c = &cpus[0];
    c->x[1] = base, c->x[20] = n, c->x[9] = VA;
    uint64_t v = c->icount, i = instructions();
    check(go(0, VA + DATA * PAGE) == 0x15, "the loop ends", n);
    if (insns) *insns = instructions() - i;
    return c->icount - v;
}

static void loops(void) {
    static const char *const what[] = {"across pages", "on a device"};
    for (int k = 0; k < 2; k++) {
        double each[2], ok[2];
        for (int none = 0; none < 2; none++) {
            setup(1, none, 0, 0);
            memcpy(ram, loop, sizeof loop);
            uint64_t bad = k ? VA + DEVICE * PAGE : VA + (DATA + 1) * PAGE - 8, good = VA + DATA * PAGE, a, b;
            alarm(60);
            passes(bad, 3, NULL), passes(good, 3, NULL), passes(bad, 3, NULL);
            uint64_t few = passes(bad, 10, NULL), many = passes(bad, 5000, NULL);
            check(many <= few + 2, none ? "no copies: visits to the dispatcher in 5000 failed passes" : "copies: visits to the dispatcher in 5000 failed passes", many);
            if (none) check(m.stats.plain_blocks == 1, "one block without groups is made", m.stats.plain_blocks), check(cpus[0].group_skips >= 5000, "each pass fails its check, and is passed on without a call into C", cpus[0].group_skips);
            passes(bad, 100000, &a), passes(bad, 300000, &b), each[none] = (double)(b - a) / 200000;
            passes(good, 100000, &a), passes(good, 1100000, &b), ok[none] = (double)(b - a) / 1000000;
            check(cpus[0].x[5] != 0, "loaded", 0);
            alarm(0);
            hv_machine_free(&m);
        }
        printf("  el%d host instructions a pass of 5, a group of 3 loads: %.1f with copies, %.1f without; its check failing each time, %s: %.1f with copies, %.1f without\n", el, ok[0], ok[1], what[k], each[0], each[1]);
    }
    setup(1, 1, 0, 0);
    memcpy(ram, by_br, sizeof by_br);
    passes(VA + (DATA + 1) * PAGE - 8, 100, NULL); /* once: a run's start puts the block with groups in the cache */
    check(cpus[0].group_skips >= 100, "a branch goes to the block with groups, not to the one without", cpus[0].group_skips);
    hv_machine_free(&m);
}

static _Atomic int stop;
static _Atomic uint64_t drops;
static void *dropper(void *arg) { /* another CPU's TLBIs of the page, one after another */
    uint64_t va = *(uint64_t *)arg;
    while (!atomic_load(&stop)) {
        int wait = 0, r = hv_tlbi_drop_remote_va(&cpus[0], va, 0, &wait);
        if (r < 0) hv_cpu_post_tlbi(&cpus[0], 0, 8, 3, 1, va >> 12 & 0xfffffffffffull);
        hv_tlbi_drop_over(&cpus[0], wait);
        atomic_fetch_add(&drops, 1);
    }
    return NULL;
}

static void progress(void) {
    setup(1, 1, 0, 0);
    HvCpu *c = &cpus[0];
    memcpy(ram, loop, sizeof loop);
    uint64_t good = VA + DATA * PAGE;
    passes(good, 3, NULL);
    /* The rule itself: the same check again, nothing filled in between, is not for another refill. */
    uint32_t info[4] __attribute__((aligned(16))) = {PAGE - 24, 0, 0, (1u << 9 | (el ? 2u : 0u)) << 8};
    c->el = (uint32_t)el;
    for (int i = 0; i < 3; i++) {
        hv_tlb_flush(c);
        check(hv_group_refill(c, good, info) == 0, "a refill", (uint64_t)i);
        hv_tlb_flush(c);
        check(hv_group_refill(c, good, info) == 1, "a second failure in a row goes on", (uint64_t)i);
    }
    hv_tlb_flush(c);
    check(hv_group_refill(c, good, info) == 0 && hv_group_refill(c, good + PAGE, info) == 0, "another page is another matter", 0);
    /* Its page going all the time. */
    pthread_t th;
    atomic_store(&stop, 0), atomic_store(&drops, 0);
    uint64_t r0 = c->group_stat[0], a0 = c->group_stat[1];
    pthread_create(&th, NULL, dropper, &good);
    alarm(60);
    c->x[5] = 0;
    passes(good, 3000000, NULL);
    alarm(0);
    atomic_store(&stop, 1);
    pthread_join(th, NULL);
    check(c->x[5] == *(uint64_t *)(void *)(ram + 2 * PAGE) && c->x[7] == *(uint64_t *)(void *)(ram + 2 * PAGE + 16), "what was loaded under TLBIs", 0);
    printf("  el%d 3000000 passes under %llu TLBIs of the page: %llu refills, %llu failed again with no other since\n", el, (unsigned long long)drops, (unsigned long long)(c->group_stat[0] - r0), (unsigned long long)(c->group_stat[1] - a0));
    hv_machine_free(&m);
    /* Stores to a page of translated code, which has no write entry whatever is filled. */
    setup(1, 1, 0, 0);
    static const uint32_t stores[] = {0xf9000025, 0xf9000426, 0xf9000827, SVC}; /* str x5, x6, x7, [x1, #0, #8, #16] */
    memcpy(ram, stores, sizeof stores);
    c->x[1] = VA + CODE_RW * PAGE + 4096, c->x[5] = 5, c->x[6] = 6, c->x[7] = 7;
    alarm(20);
    for (int i = 0; i < 3; i++) check(go(0, good) == 0x15, "stores to a page of code", (uint64_t)i);
    alarm(0);
    check(*(uint64_t *)(void *)(ram + 4096) == 5 && *(uint64_t *)(void *)(ram + 4112) == 7, "what they stored", 0);
    hv_machine_free(&m);
}

static void segment_gone(uint32_t seg) { /* nothing may lead into it: other blocks will be there */
    const uint32_t *lo = m.jit.base + (size_t)seg * m.jit.seg_words, *hi = lo + m.jit.seg_words;
    uint32_t left = 0;
    for (uint32_t i = 0; i < m.nslots; i++) left += m.slots[i] >= (uint64_t)(uintptr_t)lo && m.slots[i] < (uint64_t)(uintptr_t)hi;
    check(!left, "chained exits to evicted blocks", left);
}

static void *go_thread(void *a) { go(0, VA + DATA * PAGE); return a; }
static void go_afresh(void) { /* with a new thread, which writes code where the ring is now, not in the rest of an older piece of it */
    pthread_t t;
    pthread_create(&t, NULL, go_thread, NULL), pthread_join(t, NULL);
}
static uint32_t segment_of(uint32_t kind) { /* of the block at VA */
    for (uint32_t h = 0; h < HV_BLOCK_HASH; h++)
        for (HvBlock *b = m.hash[h]; b; b = b->next)
            if (b->pa == RAM && (b->flags & HV_BLOCK_PLAIN) == kind && b->gen == b->ram->page_gen[b->pg]) return hv_jit_seg_of(&m, b->code);
    return ~0u;
}

static void dropped(void) {
    setup(1, 1, 0, 0);
    HvCpu *c = &cpus[0];
    static const uint32_t code[] = {0xf9400025, 0xf9400426, 0xf9400827, SVC, 0, 0, 0, 0, 0xb9000048, SVC}; /* the loads; 8: str w8, [x2] */
    memcpy(ram, code, sizeof code);
    uint64_t across = VA + (DATA + 1) * PAGE - 8;
    uint64_t v[4] = {11, 22, 33, 44};
    memcpy(ram + 3 * PAGE - 8, v, 8), memcpy(ram + 5 * PAGE, v + 1, 24);
#define LOADS(want6, what) do { c->x[1] = across, c->x[5] = c->x[6] = c->x[7] = 0; check(go(0, VA + DATA * PAGE) == 0x15 && c->x[5] == 11 && c->x[6] == (want6) && c->x[7] == 33, what, c->x[6]); } while (0)
    for (int i = 0; i < 4; i++) LOADS(22, "the loads");
    check(m.stats.plain_blocks == 1 && m.stats.chained > 0, "made once, and chained", m.stats.plain_blocks);
    /* Written: ldr x6, [x1, #24] instead. */
    c->x[2] = VA + CODE_RW * PAGE + 4, c->x[8] = 0xf9400c26;
    check(go(8, VA + DATA * PAGE) == 0x15, "the write", 0);
    for (int i = 0; i < 4; i++) LOADS(44, "after a write to the page");
    check(m.stats.plain_blocks == 2, "made again after the write", m.stats.plain_blocks);
    /* Another page mapped there, with the first code. */
    memcpy(ram + 12 * PAGE, code, sizeof code);
    uint64_t was = atomic_load(pte(CODE));
    atomic_store(pte(CODE), (was & ~0xffffffffc000ull) | (RAM + 12 * PAGE));
    hv_tlb_flush_va(c, VA);
    for (int i = 0; i < 4; i++) LOADS(22, "after another page was mapped");
    atomic_store(pte(CODE), was);
    hv_tlb_flush_va(c, VA);
    for (int i = 0; i < 4; i++) LOADS(44, "after the first was mapped again");
    /* Evicted. The block with groups is made a segment before the one without, so it goes first; the one made in its place leads
       to the one without from the start, which goes next and must not be led to any more. */
    hv_flush_blocks(&m);
    hv_evict_blocks(&m); /* only from here on is it a segment at a time */
    c->x[1] = VA + DATA * PAGE, go_afresh();
    uint32_t with = segment_of(0);
    uint64_t unchained = m.stats.evict_unchained;
    for (uint32_t i = 0; i < 3 * m.jit.nseg; i++) {
        hv_evict_blocks(&m);
        segment_gone(hv_jit_seg_of(&m, m.jit.base + m.jit.used));
        c->x[1] = across, c->x[6] = 0;
        go_afresh();
        check(c->x[6] == 44, "the loads, between evictions", c->x[6]);
        if (!i) check(with != ~0u && segment_of(HV_BLOCK_PLAIN) != with && segment_of(0) == with, "the two blocks are in different segments", with);
        for (int k = 0; k < 3; k++) LOADS(44, "between evictions");
    }
    LOADS(44, "after evictions");
    check(m.stats.evict_unchained > unchained, "an exit was unchained by an eviction", m.stats.evict_unchained);
    hv_machine_free(&m);
#undef LOADS
}

static void with_sites(void) { /* sites go; no group's check is about them */
    if (el) return;
    setup(1, 1, 0, 1);
    HvCpu *c = &cpus[0];
    memcpy(ram, loop, sizeof loop);
    passes(VA + DATA * PAGE, 100, NULL);
    uint64_t was = c->group_stat[0] + c->group_stat[1] + c->group_stat[2] + c->group_skips;
    for (int i = 0; i < 1000; i++) hv_site_drop(c), passes(VA + DATA * PAGE, 3, NULL);
    uint64_t now = c->group_stat[0] + c->group_stat[1] + c->group_stat[2] + c->group_skips;
    printf("  el0 1000 drops of every site: %llu group checks failed for them\n", (unsigned long long)(now - was));
    check(now == was, "a group's check failed after its sites were dropped", now - was);
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    signal(SIGALRM, hung);
    pt = aligned_alloc(PAGE, 4 * PAGE), ram = aligned_alloc(PAGE, PAGES * PAGE);
    int n = getenv("BLOCKS") ? atoi(getenv("BLOCKS")) : 1500;
    for (el = 0; el < 2; el++) {
        random_blocks(n, 0, 0);
        random_blocks(n, el, !el);
        for (uint32_t i = 0; i < PAGES * PAGE; i++) ram[i] = (uint8_t)(i * 7 + 1);
        loops(), progress(), dropped(), with_sites();
    }
    printf("groups without copies: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
