/* HV_HOT: code that runs a lot is translated a second time, with what does not pay for the rest: the entries of HvCpu.sites are
   too few for a whole system's code (HV_SITES, HV_GSITES), and clusters and their copies make it bigger (HV_REGIONS).

   Finding it costs translated code nothing. The kicker makes every CPU leave its code each millisecond anyway, and one of them, in
   turn, notes which block it goes on with (hot_due, hv_hot_sampled). That is always the target of a branch back or an indirect
   one, as only those look at exit_req: enough to tell that code runs again and again, not which of a loop's blocks do. So when
   it was a block seen HV_HOT times lately, the kicker looks where the CPU is, in one of its next turns (hot_look, hot_pc), and
   what it finds is translated again too. Seldom: thread_get_state stops the thread, and once a millisecond that alone cost a
   program's start, where little runs often, 7 to 12%. Ever more seldom while it only finds second translations.

   The second translation goes into the arena its segment of the code cache begins with. Then:
     - the block has it as its code from then on, so whatever is chained or cached later leads there;
     - what led to the first one still does: that starts with a NOP (translate_emit), which becomes a B to the second. A NOP and a
       B may replace each other while other CPUs run them. This CPU's branch cache and the exits of other second translations
       are put right at once, so hot code does not go round that way;
     - a CPU in the first translation finishes there, as good as before: it is of the same guest code;
     - when the page is written, both are out of date by the same generation, and lead nowhere new;
     - when the segment is taken back, both are gone.

   The entries of HvCpu.sites it uses are its own (site_owner), until it has not been seen for HV_HOT_KEEP seconds: then others
   may have them. The old code goes on using them too, which costs misses and nothing else (reads and writes stay apart).  */
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <signal.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "translate.h"

#define NOP 0xd503201fu
#define HALF_LIFE 8 /* seconds */
#define HOT_REST 15 /* turns between two looks at least, and four times as many when they find nothing new */

void hv_jit_layout(HvMachine *m) {
    size_t cap = m->jit.limit && m->jit.limit < m->jit.capacity ? m->jit.limit : m->jit.capacity;
    uint32_t n = hv_knob[HV_K_JITSEGS] ? (uint32_t)hv_knob[HV_K_JITSEGS] : 8;
    m->jit.arena = 0;
    if (m->hot && n >= 2) {
        /* A first translation leads to its second, in its segment's arena, with a B: 2^25 words back at most. A segment of
           exactly that is still in reach (the farthest B is 2^25 - 1 back), but up to HV_HOT_FULLSEG=1 HV_HOT kept them
           under 30 M words: a 1 GB cache was 16 segments, not 8, and with HV_HOT=4 the iPad evicted (every CPU stopped)
           61-64 times in 150 s, against 38-46 without (g1 apps, 2026-12-27). What else reaches across a segment is checked
           where it is made (hv_chain_insn, hv_branch_retarget); a second translation has no chunk's shared exits. */
        size_t most = hv_knob[HV_K_HOTFULLSEG] ? (size_t)1 << 25 : (size_t)30 << 20;
        while (n < HV_JIT_MAX_SEGS && cap / n > most) n *= 2;
        m->jit.arena = cap / n / 16 & ~(size_t)1;
    }
    hv_jit_ring(&m->jit, n);
}

static int in_arena(const HvMachine *m, const uint32_t *pc) {
    return m->jit.seg_words && (size_t)(pc - m->jit.base) % m->jit.seg_words < m->jit.arena;
}

/* tr_mu held. */
static void site_release(HvMachine *m, uint16_t of) {
    for (uint32_t i = 0; i < HV_SITES; i++) {
        uint16_t o = of;
        __atomic_compare_exchange_n(&m->site_owner[i], &o, 0, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
}

uint32_t hv_hot_site(HvMachine *m, uint32_t hot, int store) {
    uint32_t base = store ? HV_SITES_READ : 0, of = store ? HV_SITES - HV_SITES_READ : HV_SITES_READ;
    if (m->site_stack) of -= store ? HV_SITES_STACK_WRITE : HV_SITES_STACK_READ; /* HV_SITE_STACK: the last ones go round for the stack */
    uint32_t keep = hv_knob[HV_K_HOTKEEP] > 0 ? (uint32_t)hv_knob[HV_K_HOTKEEP] : 30;
    for (uint32_t i = 0; i < of; i++) {
        uint32_t n = base + __atomic_fetch_add(&m->site_hand[store], 1, __ATOMIC_RELAXED) % of;
        uint16_t o = __atomic_load_n(&m->site_owner[n], __ATOMIC_RELAXED);
        if (o == hot || (o && m->hot_now - __atomic_load_n(&m->hots[o - 1].seen, __ATOMIC_RELAXED) <= keep)) continue;
        if (!__atomic_compare_exchange_n(&m->site_owner[n], &o, (uint16_t)hot, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) continue;
        if (o) m->hot_stats.taken_back++;
        return n;
    }
    m->hot_stats.no_site++;
    return ~0u;
}

void hv_hot_sites_drop(HvMachine *m, uint32_t hot) { site_release(m, (uint16_t)hot); }

/* Room for a second translation in the arena of segment seg. tr_mu held. */
int hv_hot_room(HvMachine *m, uint32_t seg, uint32_t hot, uint32_t cold, uint32_t **hot_at, uint32_t **cold_at) {
    __typeof__(m->hot_room[0]) *r = &m->hot_room[seg];
    uint32_t arena = (uint32_t)m->jit.arena;
    while (r->hi - r->lo < hot + cold) {
        uint32_t at = r->piece * HV_HOT_PIECE;
        if (at >= arena) return -1;
        r->piece++;
        r->lo = at, r->hi = arena - at < HV_HOT_PIECE ? arena : at + HV_HOT_PIECE;
    }
    uint32_t *base = m->jit.base + (size_t)seg * m->jit.seg_words;
    *hot_at = base + r->lo;
    r->lo += hot;
    r->hi -= cold;
    *cold_at = base + r->hi;
    return 0;
}

void hv_hot_placed(HvMachine *m, HvBlock *b) {
    uint32_t *head = &m->hot_map[(size_t)(b->code - m->jit.base) / 1024];
    b->below = *head;
    *head = (uint32_t)(b - m->blocks) + 1;
}

/* What is at pc. tr_mu held, or for diagnostics. A block's code may begin some pages before; what is found for a pc in the cold
   parts may be wrong, as for hv_block_at. */
static HvHot *hot_at(HvMachine *m, const uint32_t *pc) {
    size_t page = (size_t)(pc - m->jit.base) / 1024;
    for (int back = 0; back < 4; back++, page--) {
        HvHot *best = NULL;
        int n = 0;
        for (uint32_t k = m->hot_map[page]; k && k <= HV_HOT_MAX && n < 1024; k = m->hots[k - 1].below, n++)
            if (m->hots[k - 1].code <= pc && (!best || m->hots[k - 1].code > best->code)) best = &m->hots[k - 1];
        if (best) return best;
        if (!page || !in_arena(m, m->jit.base + page * 1024 - 1)) break;
    }
    return NULL;
}

static HvBlock *cold_at(HvMachine *m, const uint32_t *pc) {
    size_t page = (size_t)(pc - m->jit.base) / 1024;
    for (int back = 0; back < 4; back++, page--) {
        HvBlock *best = NULL;
        const uint32_t *start = NULL;
        int n = 0;
        for (uint32_t k = m->hot_map[page]; k && k <= m->max_blocks && n < 1024; k = m->blocks[k - 1].below, n++) {
            HvBlock *b = &m->blocks[k - 1];
            const uint32_t *code = b->hot && b->hot != HV_HOT_NEVER ? m->hots[b->hot - 1].first : b->code;
            if (code <= pc && (!best || code > start)) best = b, start = code;
        }
        if (best) return best;
        if (!page || in_arena(m, m->jit.base + page * 1024 - 1)) break;
    }
    return NULL;
}

HvBlock *hv_hot_block_at(HvMachine *m, const uint32_t *pc) {
    if (pc < m->jit.base || pc >= m->jit.base + m->jit.capacity) return NULL;
    if (!in_arena(m, pc)) return cold_at(m, pc);
    HvHot *r = hot_at(m, pc);
    return r ? r->b : NULL;
}

static void counts_reset(HvMachine *m) { memset(m->hot_count, 0, sizeof m->hot_count); }

void hv_hot_reset(HvMachine *m) {
    if (!m->hot) return;
    memset(m->hot_map, 0, (m->jit.capacity / 1024 + 1) * sizeof *m->hot_map);
    memset(m->hots, 0, HV_HOT_MAX * sizeof *m->hots);
    memset(m->hot_room, 0, sizeof m->hot_room);
    memset(m->site_owner, 0, sizeof m->site_owner);
    m->nhot_slots = 0;
    for (int i = 0; i < m->ncpus; i++) m->percpu[i].hot_pc = 0, m->percpu[i].hot_due = m->percpu[i].hot_look = m->percpu[i].hot_rest = 0, m->percpu[i].hot_back = HOT_REST;
    counts_reset(m);
}

void hv_hot_evicted(HvMachine *m, uint32_t seg) {
    if (!m->hot) return;
    const uint32_t *lo = m->jit.base + (size_t)seg * m->jit.seg_words, *hi = lo + m->jit.seg_words;
    for (uint32_t i = 0; i < HV_HOT_MAX; i++)
        if (m->hots[i].b && m->hots[i].code >= lo && m->hots[i].code < hi) {
            site_release(m, (uint16_t)(i + 1));
            m->hots[i] = (HvHot){0};
            m->hot_stats.gone++;
        }
    memset(&m->hot_map[(size_t)(lo - m->jit.base) / 1024], 0, m->jit.seg_words / 1024 * sizeof *m->hot_map);
    memset(&m->hot_room[seg], 0, sizeof m->hot_room[seg]);
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->nhot_slots; i++)
        if (m->slot_site[m->hot_slots[i]]) m->hot_slots[n++] = m->hot_slots[i]; /* the segment's own have none any more */
    m->nhot_slots = n;
    counts_reset(m);
}

/* HV_HOT_SIGNAL=1: a look is a signal the CPU's own thread takes where it is, which notes its pc. thread_get_state stops the
   thread until the kicker, which may wait for a core, has its state. On the iPad (g1 apps, 2026-12-27, % of a CPU) HV_HOT=4
   with HV_NO_COPIES=1 against neither: waiting for TLBI acks 16.6 against 8.9, most of the difference in waits over 1 ms;
   for a code-cache flush's stop 8.5 against 3.4; stopped or blocked in C, which is not a lock it counts, 10.0 against 3.5.
   Only in the intervals with looks (40-50 a second); so, it seems, others waiting for a CPU held stopped. Only a thread with
   a stack of its own for signals takes one (hv_vm_prepare_cpu_thread): while a block runs, SP holds the guest's. */
#define HV_LOOK_SIGNAL SIGUSR2
static __thread HvPerCpu *look_self;
static __thread const uint32_t *look_lo, *look_hi;
static int look_ok;

static void on_look(int sig, siginfo_t *info, void *ctx) {
    (void)sig, (void)info;
    HvPerCpu *p = look_self;
    if (!p) return;
    const ucontext_t *uc = ctx;
    const uint32_t *pc = (const uint32_t *)(uintptr_t)arm_thread_state64_get_pc(uc->uc_mcontext->__ss);
    if (pc >= look_lo && pc < look_hi) __atomic_store_n(&p->hot_pc, (uint64_t)(uintptr_t)pc, __ATOMIC_RELAXED);
    __atomic_store_n(&p->hot_due, 1, __ATOMIC_RELAXED); /* after hot_pc, as hv_hot_sample has it */
}

static void look_install(void) {
    struct sigaction was, sa = {.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART};
    sa.sa_sigaction = on_look;
    sigemptyset(&sa.sa_mask);
    if (sigaction(HV_LOOK_SIGNAL, NULL, &was) != 0 || (!(was.sa_flags & SA_SIGINFO) && was.sa_handler != SIG_DFL)) return; /* someone else's */
    look_ok = sigaction(HV_LOOK_SIGNAL, &sa, NULL) == 0;
}

void hv_hot_thread(HvCpu *cpu, int on) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, HV_LOOK_SIGNAL);
    if (!on) {
        __atomic_store_n(&p->hot_sig, 0, __ATOMIC_SEQ_CST);
        if (look_self == p) pthread_sigmask(SIG_BLOCK, &set, NULL), look_self = NULL;
        return;
    }
    stack_t ss;
    if (sigaltstack(NULL, &ss) != 0 || (ss.ss_flags & SS_DISABLE) || ss.ss_size < MINSIGSTKSZ) return;
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, look_install);
    if (!look_ok) return;
    look_lo = cpu->m->jit.base, look_hi = cpu->m->jit.base + cpu->m->jit.capacity;
    look_self = p; /* the handler's first use of these is not their first */
    p->hot_thread = pthread_self();
    pthread_sigmask(SIG_UNBLOCK, &set, NULL);
    __atomic_store_n(&p->hot_sig, 1, __ATOMIC_RELEASE);
}

void hv_hot_sample(HvMachine *m) {
    static int last;
    for (int k = 1; k <= m->ncpus; k++) {
        int i = (last + k) % m->ncpus;
        HvPerCpu *p = &m->percpu[i];
        if (!m->cpus[i] || !__atomic_load_n(&p->active, __ATOMIC_RELAXED)) continue;
        last = i;
        m->hot_stats.samples++;
        if (p->hot_rest) p->hot_rest--;
        else if (__atomic_exchange_n(&p->hot_look, 0, __ATOMIC_RELAXED) && p->thread) {
            arm_thread_state64_t st;
            mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
            m->hot_stats.looks++;
            if (hv_knob[HV_K_HOTSIGNAL] && __atomic_load_n(&p->hot_sig, __ATOMIC_ACQUIRE) && pthread_kill(p->hot_thread, HV_LOOK_SIGNAL) == 0) {
                m->hot_stats.signalled++;
                uint32_t back = __atomic_load_n(&p->hot_back, __ATOMIC_RELAXED);
                __atomic_store_n(&p->hot_back, back < HOT_REST * 4 ? back * 2 + 1 : back, __ATOMIC_RELAXED);
                p->hot_rest = back;
                return; /* hot_due: on_look, once it has the pc */
            }
            __atomic_store_n(&p->hot_held, 1, __ATOMIC_RELAXED);
            kern_return_t got = thread_get_state(p->thread, ARM_THREAD_STATE64, (thread_state_t)&st, &n);
            __atomic_store_n(&p->hot_held, 0, __ATOMIC_RELAXED);
            if (got != KERN_SUCCESS) return;
            const uint32_t *pc = (const uint32_t *)(uintptr_t)arm_thread_state64_get_pc(st);
            if (pc >= m->jit.base && pc < m->jit.base + m->jit.capacity) __atomic_store_n(&p->hot_pc, (uint64_t)(uintptr_t)pc, __ATOMIC_RELAXED);
            /* Back to HOT_REST by hv_hot_sampled if it was news. */
            uint32_t back = __atomic_load_n(&p->hot_back, __ATOMIC_RELAXED);
            __atomic_store_n(&p->hot_back, back < HOT_REST * 4 ? back * 2 + 1 : back, __ATOMIC_RELAXED);
            p->hot_rest = back;
        }
        __atomic_store_n(&p->hot_due, 1, __ATOMIC_RELAXED);
        return;
    }
}

/* A sample of b: how many lately, about. */
static uint32_t count(HvMachine *m, HvBlock *b) {
    __typeof__(m->hot_count[0]) *c = &m->hot_count[(uint32_t)(b - m->blocks) * 0x9e3779b1u >> 20];
    _Static_assert(HV_HOT_COUNTS == 1 << (32 - 20), "the hash's bits");
    uint32_t at = m->hot_now / HALF_LIFE, by = at - c->at;
    c->n = by < 32 ? c->n >> by : 0;
    c->at = at;
    if (c->b == b) return ++c->n;
    if (c->n) { /* another's: it has to go down first */
        c->n--;
        return 0;
    }
    c->b = b;
    return c->n = 1;
}

/* A VA this CPU has b's code mapped at now, or ~0: the exits to other pages are made for it. */
static uint64_t mapped_at(HvCpu *cpu, const HvBlock *b) {
    HvBlock at = *b;
    if (!(b->flags & HV_BLOCK_ANYVA)) return hv_tlb_maps_block(cpu, &at) ? at.va : ~0ull;
    uint64_t pages[2] = {cpu->page_va, cpu->pc};
    for (int i = 0; i < 2; i++) {
        at.va = (pages[i] & ~HV_PAGE_OFF) | b->va;
        if (hv_anyva(cpu->m, at.va, b->flags) && hv_tlb_maps_block(cpu, &at)) return at.va;
    }
    return ~0ull;
}

/* Everything that leads to `from`, b's first translation, and can be put right cheaply. tr_mu held. */
static void redirect(HvCpu *cpu, HvBlock *b, uint32_t *from, uint32_t *to) {
    HvMachine *m = cpu->m;
    uint32_t insn = hv_chain_insn(from, to);
    hv_jit_write(&m->jit, from, &insn, 4);
    hv_jit_finish_branch(&m->jit, from);
    uint32_t entry = b->flags & HV_BLOCK_ANYVA ? HV_ANYVA_ENTRY : 0;
    uint64_t *t = cpu->pc_state->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    for (size_t i = 1; i < HV_IJC_TABLE_BYTES / 8; i += 2)
        if (t[i] == (uint64_t)(uintptr_t)(from - entry)) t[i] = (uint64_t)(uintptr_t)(to - entry);
    for (uint32_t i = 0; i < m->nhot_slots; i++) {
        uint32_t idx = m->hot_slots[i];
        if (m->slots[idx] != (uint64_t)(uintptr_t)from) continue;
        __atomic_store_n(&m->slots[idx], (uint64_t)(uintptr_t)to, __ATOMIC_RELEASE);
        uint32_t *site = hv_slot_dec(m, m->slot_site[idx]), *cond = hv_slot_dec(m, m->slot_cond[idx]);
        if (site && (insn = hv_chain_insn(site, to))) {
            hv_jit_write(&m->jit, site, &insn, 4);
            hv_jit_finish_branch(&m->jit, site);
        }
        if (cond && (m->slot_xa[idx] & 1)) { /* as chain() */
            insn = *cond;
            if (hv_branch_retarget(&insn, to - cond)) {
                hv_jit_write(&m->jit, cond, &insn, 4);
                hv_jit_finish(&m->jit, cond, 1);
            }
        }
        m->hot_stats.moved++;
    }
}

static int current(const HvBlock *b) {
    return __atomic_load_n(&b->ram->code_pages[b->pg], __ATOMIC_SEQ_CST) == 2 && __atomic_load_n(&b->ram->page_gen[b->pg], __ATOMIC_SEQ_CST) == b->gen;
}

void hv_hot_sampled(HvCpu *cpu, const uint32_t *pc, int exact) {
    HvMachine *m = cpu->m;
    if (!m->jit.arena || m->trace || pc < m->jit.base || pc >= m->jit.base + m->jit.capacity) return;
    pthread_mutex_lock(&m->tr_mu);
    m->hot_now = (uint32_t)(mach_absolute_time() / 24000000);
    if (in_arena(m, pc)) {
        HvHot *r = hot_at(m, pc);
        __atomic_store_n(&cpu->pc_state->hot_look, 1, __ATOMIC_RELAXED);
        if (r) __atomic_store_n(&r->seen, m->hot_now, __ATOMIC_RELAXED), m->hot_stats.hot++;
        goto out;
    }
    HvBlock *b = cold_at(m, pc);
    if (!b) goto out;
    m->hot_stats.cold++;
    /* Nothing here is for the kernel's code but clusters. */
    if (((b->flags & HV_BLOCK_EL1) && m->regions <= 0) || !current(b)) goto out;
    if (!b->hot) __atomic_store_n(&cpu->pc_state->hot_back, HOT_REST, __ATOMIC_RELAXED);
    if (m->hot > 0 && !exact && !b->hot && count(m, b) < (uint32_t)m->hot) goto out;
    __atomic_store_n(&cpu->pc_state->hot_look, 1, __ATOMIC_RELAXED);
    if (b->hot) goto out;
    uint64_t va = mapped_at(cpu, b);
    if (va == ~0ull) { /* another process's, or its TLB entry is gone: the next sample */
        m->hot_stats.retry++;
        goto out;
    }
    if (*b->code != NOP) { /* nothing to gain (worth_again) */
        b->hot = HV_HOT_NEVER;
        goto out;
    }
    uint32_t *from = b->code, seg = hv_jit_seg_of(m, from), k = 0;
    while (k < HV_HOT_MAX && m->hots[m->hot_next].b) m->hot_next = (m->hot_next + 1) % HV_HOT_MAX, k++;
    if (k == HV_HOT_MAX) {
        m->hot_stats.no_room++;
        b->hot = HV_HOT_NEVER;
        goto out;
    }
    HvHot *r = &m->hots[m->hot_next];
    uint32_t hot = m->hot_next + 1;
    *r = (HvHot){.b = b, .first = from, .seen = m->hot_now};
    b->hot = (uint16_t)hot; /* no other CPU does it too */
    pthread_mutex_unlock(&m->tr_mu);

    /* No flush or eviction meanwhile: this CPU is in the dispatcher. */
    HvBlock nb = *b;
    uint32_t avail = (uint32_t)(((1u << HV_TLB_PAGE_BITS) - (b->pa & HV_PAGE_OFF)) / 4), slots[256], nslots = 0;
    nb.maker = (uint16_t)(cpu->index + 1);
    int bad = hv_translate_again(m, &nb, (const uint32_t *)(const void *)(b->ram->host + (b->pa - b->ram->pa)), avail, hot, seg, va) != 0;

    pthread_mutex_lock(&m->tr_mu);
    int stale = !current(b); /* written meanwhile: what was read may be neither the old code nor the new */
    if (!bad && !stale) bad = hv_translate_place(m, &nb) != 0 || !hv_chain_insn(from, nb.code);
    if (!bad && !stale) nslots = hv_translate_slots(slots, 256), bad = hv_translate_commit_slots(m) != 0;
    if (bad || stale) {
        hv_translate_discard_slots(m);
        site_release(m, (uint16_t)hot);
        *r = (HvHot){0};
        b->hot = stale ? 0 : HV_HOT_NEVER;
        if (bad) m->hot_stats.no_room++;
        goto out;
    }
    r->code = nb.code;
    uint32_t *head = &m->hot_map[(size_t)(nb.code - m->jit.base) / 1024];
    r->below = *head;
    *head = hot;
    b->maker = nb.maker;
    b->ninsns = nb.ninsns;
    __atomic_store_n(&b->code, nb.code, __ATOMIC_RELEASE);
    redirect(cpu, b, from, nb.code);
    for (uint32_t i = 0; i < nslots && m->nhot_slots < HV_HOT_SLOTS; i++) m->hot_slots[m->nhot_slots++] = slots[i];
    m->hot_stats.made++;
out:
    pthread_mutex_unlock(&m->tr_mu);
}
