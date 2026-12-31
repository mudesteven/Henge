#include "machine.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memstat.h"
#include "mmu.h"
#include "sysreg.h"

extern void hv_exit(void);
extern void hv_helper_entry(void);
extern void hv_helper_thunk(void);
extern void hv_chain_thunk(void);
extern void hv_ijc_thunk(void);
extern void hv_xjump_thunk(void);
extern void hv_group_thunk(void);
extern void hv_short_chain(void), hv_short_xjump(void), hv_xjump_thunk_g(void), hv_short_xjump_g(void);

static int init_rest(HvMachine *m);

int hv_knob[HV_K_COUNT], hv_no_fast_resume;
static const char *const hv_knob_names[HV_K_COUNT] = {"HV_NO_RAS", "HV_SUPERBLOCKS", "HV_GROUPS", "HV_WFI_SPIN", "HV_FLUSH", "HV_K1", "HV_K2", "HV_K3", "HV_TLBT", "HV_JIT_CAP", "HV_RECHECK", "HV_SYNC_WAIT", "HV_SWITCH_FLUSH", "HV_RANGE_DROP", "HV_MOVIMM", "HV_PREDSTAT", "HV_WALK_LOG", "HV_HOIST_CHECK", "HV_IJC_PAGES", "HV_DNS_PROXY", "HV_TLB_FLUSH_ALL", "HV_JIT_SEGMENTS", "HV_FAST_EXC", "HV_REGIONS", "HV_STACK", "HV_SITES",
    "HV_WFI_EXACT", "HV_WFI_FUTEX", "HV_WFI_ADAPT", "HV_WFI_CAP", "HV_GIC_NARROW", "HV_KICK_REST", "HV_VBLANK_DUE", "HV_STASH_N", "HV_REVAL", "HV_TLBI_EXACT", "HV_ALLASID", "HV_ANYVA", "HV_TLBI_ACK", "HV_GSITES", "HV_SITE_STAT", "HV_HOT", "HV_HOT_KEEP", "HV_PAGE_IDS", "HV_MEMSTAT", "HV_PHASES", "HV_KSTACK", "HV_NO_COPIES", "HV_SHORT_EXITS", "HV_IJC_WAY1", "HV_HOT_SIGNAL", "HV_HOT_FULLSEG", "HV_KSITES", "HV_SITE_STACK", "HV_ACK_QUIET", "HV_JIT_RELEASE", "HV_MEM_MAP", "HV_IJC_GLOBAL", "HV_KLINEAR", "HV_VMALL_KEEP", "HV_TLBI_DEFER", "HV_SITE_ROT"};

/* Waiting and waking (dispatch.c, wait_for_interrupt): what the environment does not set. */
static void wait_knobs_init(void) {
    static const struct { int k, v; } def[] = {{HV_K_WFI_EXACT, 1}, {HV_K_WFI_FUTEX, 1}, {HV_K_WFI_ADAPT, 0}, {HV_K_WFI_CAP, 10},
                                               {HV_K_GIC_NARROW, 1}, {HV_K_KICK_REST, 0}, {HV_K_VBLANK_DUE, 0}};
    for (size_t i = 0; i < sizeof def / sizeof def[0]; i++) {
        const char *v = getenv(hv_knob_names[def[i].k]);
        hv_knob[def[i].k] = v ? atoi(v) : def[i].v;
    }
}

static void knobs_init(void) {
    for (int i = 0; i < HV_K_COUNT; i++)
        hv_knob[i] = getenv(hv_knob_names[i]) ? atoi(getenv(hv_knob_names[i])) : 0;
    if (getenv("HV_NO_RAS") && !*getenv("HV_NO_RAS")) hv_knob[HV_K_NO_RAS] = 1;
    /* HV_SWITCH_FLUSH (skipping the local TLBI VMALLE1 xnu issues right after a process switch) is off unless asked
       since 2026-11-09: a checked skip on the phone found a kept user entry out of date (a stack page, no mapping),
       the stale state that flush exists to retire (xnu reusing a hardware ASID, which can leave every process's kept
       entries stale, not just the incoming one's). It was worth ~3% on a process-spawn loop; not worth guest memory. */
    if (!getenv("HV_IJC_PAGES")) hv_knob[HV_K_IJCPAGES] = 1;
    if (!getenv("HV_DNS_PROXY")) hv_knob[HV_K_DNSPROXY] = 1;
    if (!getenv("HV_RANGE_DROP")) hv_knob[HV_K_RANGEDROP] = 256;
    if (!getenv("HV_TLBI_ACK")) hv_knob[HV_K_TLBIACK] = 1;
    if (!getenv("HV_SYNC_WAIT")) hv_knob[HV_K_SYNCWAIT] = 1;
    hv_no_fast_resume = getenv("HV_NO_FAST_RESUME") != NULL; /* here: hv_fast_resume may not call libc */
    if (!getenv("HV_FAST_EXC")) hv_knob[HV_K_FASTEXC] = 7;
}

int hv_knob_set(HvMachine *m, const char *name, int value) {
    for (int i = 0; i < HV_K_COUNT; i++)
        if (!strcmp(name, hv_knob_names[i])) {
            hv_knob[i] = value;
            if ((i >= HV_K_WFI_EXACT && i <= HV_K_VBLANK_DUE) || i == HV_K_PHASES || i == HV_K_HOTSIGNAL || i == HV_K_ACKQUIET || i == HV_K_JITRELEASE || i == HV_K_MEMMAP) return 1; /* waiting and waking, and sampling: nothing translated depends on these */
            __atomic_store_n(&m->flush_pending, 1, __ATOMIC_SEQ_CST);
            hv_machine_kick_all(m);
            return 1;
        }
    return 0;
}

int hv_machine_init(HvMachine *m, size_t jit_bytes) {
    knobs_init();
    memset(m, 0, sizeof *m);
    if (hv_jit_region_open(&m->jit, jit_bytes) != 0) return -1;
    return init_rest(m);
}

int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes) {
    knobs_init();
    memset(m, 0, sizeof *m);
    if (hv_jit_region_attach(&m->jit, rx, rw, jit_bytes) != 0) return -1;
    return init_rest(m);
}

static int init_rest(HvMachine *m) {
    pthread_mutex_init(&m->big_mu, NULL);
    pthread_cond_init(&m->big_cv, NULL);
    pthread_mutexattr_t ra;
    pthread_mutexattr_init(&ra);
    pthread_mutexattr_settype(&ra, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&m->dev_mu, &ra);
    pthread_mutexattr_destroy(&ra);
    pthread_mutex_init(&m->tr_mu, NULL);
    pthread_mutex_init(&m->stw_mu, NULL);
    pthread_cond_init(&m->stw_cv, NULL);
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        pthread_mutex_init(&m->percpu[i].wake_mu, NULL);
        pthread_cond_init(&m->percpu[i].wake_cv, NULL);
        pthread_mutex_init(&m->percpu[i].req_mu, NULL);
    }
    m->locks_initialized = 1;
    wait_knobs_init();
    m->stats_deep = getenv("HV_STATS_DEEP") ? atoi(getenv("HV_STATS_DEEP")) : 1;
    /* HV_MOVIMM=1: constants built in registers instead of loaded from the pool (translate.c put_lit). Off: no
       measured gain (Mac mix 24.1 s either way, 2026-11-08); the tests pass with it on (HV_MOVIMM=1 make test).
       2: the keys of exits to other pages too (put_key). */
    hv_knob[HV_K_MOVIMM] = getenv("HV_MOVIMM") ? atoi(getenv("HV_MOVIMM")) : 0;
    /* On unless asked: the Mac bench (2026-11-08) posted 130-400 raced remote drops/s with it against 710-1370
       without (most walks a drop met were of other pages), and the phone's login storm waits up to 24% of a CPU. */
    hv_knob[HV_K_WALKLOG] = getenv("HV_WALK_LOG") ? atoi(getenv("HV_WALK_LOG")) : 1;
    /* On unless asked: a loop's conditional branch back tests exit_req in the hot part instead of its exit
       doing so, which lets chaining take the guest's branch straight to the target block (one taken branch an
       iteration instead of two). Mac bench 2026-12-11, 25 rounds, median JIT/native: a two-instruction chained
       loop 2.02x -> 1.12x, a jump-table loop 1.09x -> 0.96x; nothing else moved (see the PR). HV_HOIST_CHECK=0
       turns it off, and HV_EXIT_CHECKS still overrides it either way. */
    hv_knob[HV_K_HOIST] = getenv("HV_HOIST_CHECK") ? atoi(getenv("HV_HOIST_CHECK")) : 1;
    /* On unless asked: a code change used to drop every CPU's whole branch cache (~100/s with JavaScriptCore's JIT
       on the Mac bench, 300-390K refills/s after); now only the page's targets (Mac 2026-11-09: resets 195 -> 2/s,
       a JIT check of 200 recompiled functions correct; bench times the same within noise). */
    hv_knob[HV_K_IJCPAGES] = getenv("HV_IJC_PAGES") ? atoi(getenv("HV_IJC_PAGES")) : 1;
    hv_knob[HV_K_DNSPROXY] = getenv("HV_DNS_PROXY") ? atoi(getenv("HV_DNS_PROXY")) : 1;
    /* TLB entries and cached branch targets kept across process switches and TLBIs (mmu.c). HV_STASH_N: how many processes'
       TLB entries each CPU puts aside (8 before); HV_REVAL: a TLBI of everything walks again for what is cached instead of
       dropping it; HV_TLBI_EXACT: a TLBI drops only entries of its page and address space; HV_ALLASID: one of a user page
       in every address space drops just that page's cached targets. All off: together they made spawns no faster on the Mac
       (+2.6% time, sd 6.7% of 6 comparisons, 2026-12-26), though they halve the branch-cache ids lost. HV_REVAL=2: only the
       cached branch targets are walked for, what is in the TLB goes. HV_PAGE_IDS: a page's targets are dropped for every process by
       a list of those that have any (HV_ALLASID and code changes go through every id, and HV_REVAL lets those live on). */
    /* HV_VMALL_KEEP=1: a local TLBI VMALLE1 (xnu's, at a switch between shared regions) empties the TLB but not the branch
       caches: the kernel's and the running process's targets are walked for and kept, the next process's at its switch, the
       others' dropped at theirs (hv_tlb_flush_local). 2: those others kept unchecked, trusting xnu to flush for a process at
       its own switch. Off: not measured yet. HV_REVAL, if set, comes first. */
    hv_knob[HV_K_PAGEIDS] = getenv("HV_PAGE_IDS") ? atoi(getenv("HV_PAGE_IDS")) : 0;
    hv_knob[HV_K_STASHN] = getenv("HV_STASH_N") ? atoi(getenv("HV_STASH_N")) : 8;
    hv_knob[HV_K_REVAL] = getenv("HV_REVAL") ? atoi(getenv("HV_REVAL")) : 0;
    hv_knob[HV_K_TLBIEXACT] = getenv("HV_TLBI_EXACT") ? atoi(getenv("HV_TLBI_EXACT")) : 0;
    hv_knob[HV_K_ALLASID] = getenv("HV_ALLASID") ? atoi(getenv("HV_ALLASID")) : 0;
    hv_knob[HV_K_ANYVA] = getenv("HV_ANYVA") ? atoi(getenv("HV_ANYVA")) : 2; /* see hv_anyva */
    hv_knob[HV_K_RANGEDROP] = getenv("HV_RANGE_DROP") ? atoi(getenv("HV_RANGE_DROP")) : 256;
    hv_knob[HV_K_SYNCWAIT] = getenv("HV_SYNC_WAIT") ? atoi(getenv("HV_SYNC_WAIT")) : 1;
    /* HV_TLB_FLUSH_ALL=1: a whole-TLB flush clears all four tables instead of the entries logged as filled (issue #75
       measured the logged clear ~2.4-2.9 s slower over a cold boot on a Mac; off until a device A/B says the same). */
    if (getenv("HV_TLB_FLUSH_ALL")) hv_knob[HV_K_FLUSHALL] = atoi(getenv("HV_TLB_FLUSH_ALL"));
    /* So the tests can run the translator these ways too (the iOS and --phone paths read them in knobs_init). */
    if (getenv("HV_SUPERBLOCKS")) hv_knob[HV_K_SUPERBLOCKS] = atoi(getenv("HV_SUPERBLOCKS"));
    /* HV_NO_COPIES=1: a block has no plain copies of its groups (HV_GROUPS), a fifth to a quarter of all code: a group whose
       check fails refills the TLB and tries once more, or goes to a block without groups, made when first needed. */
    if (getenv("HV_NO_COPIES")) hv_knob[HV_K_NOCOPIES] = atoi(getenv("HV_NO_COPIES"));
    /* HV_SHORT_EXITS=1: the way out of a block that is not chained, or chained out of a B's reach, is mostly shared code
       (machine.h): a tenth of all code less, a sixth with HV_NO_COPIES. */
    if (getenv("HV_SHORT_EXITS")) hv_knob[HV_K_SHORTEXITS] = atoi(getenv("HV_SHORT_EXITS"));
    /* HV_HOT_SIGNAL=1: HV_HOT's looks (hot.c) are a signal the CPU's thread takes, not thread_get_state, which stops it. */
    if (getenv("HV_HOT_SIGNAL")) hv_knob[HV_K_HOTSIGNAL] = atoi(getenv("HV_HOT_SIGNAL"));
    if (getenv("HV_KSTACK")) hv_knob[HV_K_KSTACK] = atoi(getenv("HV_KSTACK"));
    /* HV_KSITES: the kernel's loads and stores remember their page too (HvCpu.ksites), a sum of HV_KSITES_* (15: all). Off: unmeasured. */
    if (getenv("HV_KSITES")) hv_knob[HV_K_KSITES] = atoi(getenv("HV_KSITES"));
    /* HV_ACK_QUIET=1: a CPU translating a block (with the waits for the host to bring code or the JIT region back, and for
       the lock to publish it) or ticking devices is quiet: a TLBI or a page becoming code need not wait for its ack. If one
       did not, it looks the block up again (hv_cpu_quiet, hv_cpu_loud; test_ackquiet). Off: unmeasured. */
    /* HV_JIT_RELEASE, a sum: 1, the pages of an evicted code-cache segment (and of the whole cache at a flush) go back to the
       OS zeroed (MADV_ZERO through the writable view; MADV_FREE_REUSABLE+REUSE where that is refused, as macOS does for
       MAP_JIT); 2, so do the block records of that segment (and every block and exit record at a flush). The segment is
       written again right away, and iOS would otherwise bring each dead page back from its compressor or swap first.
       HV_MEM_MAP=1: with HV_PHASES, a line of where our memory is (code cache, records, caches, guest RAM: in memory and
       compressed). Both read where they are used; set live, neither needs a flush. Off: unmeasured. */
    /* HV_SITE_STACK: sites off SP (1) and x29 (2) are a part of their own (HV_SITES_STACK_READ). Off: unmeasured. */
    if (getenv("HV_SITE_STACK")) hv_knob[HV_K_SITESTACK] = atoi(getenv("HV_SITE_STACK"));
    if (getenv("HV_STACK")) hv_knob[HV_K_STACK] = atoi(getenv("HV_STACK"));
    if (getenv("HV_REGIONS")) hv_knob[HV_K_REGIONS] = atoi(getenv("HV_REGIONS"));
    if (getenv("HV_GROUPS")) hv_knob[HV_K_GROUPS] = atoi(getenv("HV_GROUPS"));
    if (getenv("HV_JIT_SEGMENTS")) hv_knob[HV_K_JITSEGS] = atoi(getenv("HV_JIT_SEGMENTS"));
    /* The exact check for an access in a page's last 15 bytes, in the access's out-of-line path (code size only):
       on the phone, Golden Gate's boot and login send 80-240K such accesses a second to the helper without it. It
       costs ~13% of the code (Mac 2026-11-09: 296-300 against 259-261 bytes a block), and the phone's code cache
       fills every 40-60 s: worth a phone A/B (HV_RECHECK 0 vs 1 over a login), not a Mac one (~7K such accesses/s). */
    hv_knob[HV_K_RECHECK] = getenv("HV_RECHECK") ? atoi(getenv("HV_RECHECK")) : 1;
    /* As many blocks as the region holds (a block is at least ~160 bytes of
       code), so the region filling, not this table, is what flushes; two
       chainable exits each at most. Untouched entries cost nothing. */
    size_t bytes = m->jit.capacity * sizeof(uint32_t);
    m->max_blocks = (uint32_t)(bytes / 160 < 4096 ? 4096 : bytes / 160);
    m->max_slots = m->max_blocks * 2;
    m->block_chunk = m->max_blocks >= (1u << 16) ? 4096u : 32u;
    m->nblock_chunks = m->max_blocks / m->block_chunk;
    m->blocks = calloc(m->max_blocks, sizeof(HvBlock));
    if (!m->blocks) return -1;
    m->chunk_len = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_len);
    m->chunk_seg = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_seg);
    m->chunk_next = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_next);
    m->hash_seen = calloc(HV_BLOCK_HASH / 32, sizeof *m->hash_seen);
    if (!m->chunk_len || !m->chunk_seg || !m->chunk_next || !m->hash_seen) return -1;
    hv_reset_block_chunks(m);
    /* Not the same as another machine's before it, at this address: a thread knows by it whether its chunk of code is still its
       own (chunk_take). */
    static uint32_t machines;
    m->jit_gen = __atomic_add_fetch(&machines, 1, __ATOMIC_RELAXED) << 20;
    m->stop_pc = ~0ull;
    m->stop_pc2 = ~0ull;
    m->chain = 1;
    m->anyva = hv_knob[HV_K_ANYVA];
    m->regions = hv_knob[HV_K_REGIONS];
    m->stack = hv_knob[HV_K_STACK];
    m->kstack = hv_knob[HV_K_KSTACK];
    m->klinear = hv_knob[HV_K_KLINEAR];
    m->short_exits = hv_knob[HV_K_SHORTEXITS] && m->max_slots <= HV_SHORT_SLOT;
    m->ksites = hv_knob[HV_K_KSITES];
    m->site_stack = hv_knob[HV_K_SITESTACK];
    m->sites = hv_knob[HV_K_SITES];
    m->gsites = hv_knob[HV_K_GSITES];
    hv_memstat_setup(m);
    m->slots = calloc(m->max_slots, sizeof *m->slots);
    m->slot_site = calloc(m->max_slots, sizeof *m->slot_site);
    m->slot_stub = calloc(m->max_slots, sizeof *m->slot_stub);
    m->slot_cond = calloc(m->max_slots, sizeof *m->slot_cond);
    m->slot_xa = calloc(m->max_slots, sizeof *m->slot_xa);
    m->slot_xpa = calloc(m->max_slots, sizeof *m->slot_xpa);
    m->slot_xnext = calloc(m->max_slots, sizeof *m->slot_xnext);
    m->slot_xprev = calloc(m->max_slots, sizeof *m->slot_xprev);
    m->slot_tseg = calloc(m->max_slots, sizeof *m->slot_tseg);
    m->slot_tprev = calloc(m->max_slots, sizeof *m->slot_tprev);
    m->slot_tnext = calloc(m->max_slots, sizeof *m->slot_tnext);
    m->slot_free = calloc(m->max_slots, sizeof *m->slot_free);
    if (!m->slot_free) return -1;
    /* HV_JIT_SEGMENTS: the code cache is a ring of this many segments (default 8; 1: no ring, a full region drops
       everything). The boot of macOS 27 on a phone fills 1.5 GB in about three minutes and kept doing so: dropping
       it all meant translating the whole working set again each time. */
    m->hot = hv_knob[HV_K_HOT];
    m->hot_map = calloc(m->jit.capacity / 1024 + 1, sizeof *m->hot_map);
    m->hots = calloc(HV_HOT_MAX, sizeof *m->hots);
    m->hot_slots = calloc(HV_HOT_SLOTS, sizeof *m->hot_slots);
    if (!m->hot_map || !m->hots || !m->hot_slots) return -1;
    hv_jit_layout(m);
    if (!m->slots || !m->slot_site || !m->slot_stub || !m->slot_cond || !m->slot_xa || !m->slot_xpa ||
        !m->slot_xnext || !m->slot_xprev || !m->slot_tseg || !m->slot_tprev || !m->slot_tnext) return -1;
    for (int i = 0; i < HV_MAX_CPUS; i++) { /* untouched pages cost nothing, so every CPU gets its tables now */
        HvPerCpu *p = &m->percpu[i];
        p->ijc = calloc(HV_IJC_TABLES * HV_IJC_TABLE_BYTES / 8, 8);
        p->ucode = calloc(1u << HV_UCODE_BITS, 8);
        p->cid_chunks = calloc(65536, sizeof *p->cid_chunks);
        p->ucode_host = calloc(1u << HV_UCODE_BITS, sizeof *p->ucode_host);
        p->ucode_next = calloc(1u << HV_UCODE_BITS, sizeof *p->ucode_next);
        p->cid_head = calloc(65536, sizeof *p->cid_head);
        p->page_head = calloc(1u << HV_PAGE_IDS_BITS, sizeof *p->page_head);
        p->page_next = calloc(1u << HV_UCODE_BITS, sizeof *p->page_next);
        p->cid_epoch = calloc(65536, sizeof *p->cid_epoch);
        p->cid_vmall = calloc(65536, sizeof *p->cid_vmall);
        p->ucode_offs = calloc(1u << HV_UCODE_BITS, sizeof *p->ucode_offs);
        p->ucode_adopt = calloc(1u << HV_UCODE_BITS, sizeof *p->ucode_adopt);
        p->cid_prev = calloc(65536, sizeof *p->cid_prev);
        p->asid_last = calloc(65536, sizeof *p->asid_last);
        if (!p->ijc || !p->ucode || !p->cid_chunks || !p->ucode_host || !p->ucode_next || !p->cid_head || !p->cid_epoch || !p->cid_vmall || !p->ucode_offs || !p->ucode_adopt || !p->cid_prev || !p->asid_last || !p->page_head || !p->page_next) return -1;
        for (int k = 0; k < HV_STASHES; k++) {
            p->stash[k].slot = calloc(HV_STASH_CAP, sizeof *p->stash[k].slot);
            p->stash[k].ent = calloc(HV_STASH_CAP, sizeof *p->stash[k].ent);
            if (!p->stash[k].slot || !p->stash[k].ent) return -1;
        }
    }
    return 0;
}

__thread HvCpu *hv_self;

void hv_dev_lock(HvMachine *m) {
    if (pthread_mutex_trylock(&m->dev_mu) == 0) return;
    uint64_t t0 = m->stats_interval ? mach_absolute_time() : 0;
    pthread_mutex_lock(&m->dev_mu);
    if (m->stats_interval) {
        m->stats.dev_waits++;
        m->stats.dev_wait_ticks += mach_absolute_time() - t0;
    }
}

void hv_dev_unlock(HvMachine *m) {
    pthread_mutex_unlock(&m->dev_mu);
}

static uint64_t post_locked_done(HvCpu *target, HvPerCpu *p) {
    uint64_t seq = __atomic_add_fetch(&p->req_seq, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&p->req_mu);
    __atomic_store_n(&target->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory"); /* a WFE waiting in place (wfe() in dispatch.c) sees it now */
    if (target->m->stats_interval) target->m->stats.kick_src[0]++;
    return seq;
}

uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (p->nreq < sizeof p->req / sizeof p->req[0]) {
        p->req[p->nreq].op1 = op1, p->req[p->nreq].crn = crn, p->req[p->nreq].crm = crm, p->req[p->nreq].op2 = op2;
        p->req[p->nreq].xt = xt;
        p->nreq++;
    } else {
        p->req_flags |= HV_REQ_TLB_ALL; /* too many queued: drop everything instead */
    }
    return post_locked_done(target, p);
}

/* Code changed in a page whose blocks were cached as branch targets at VA page v (| 2), or v = 1: only the return
   predictions. Too many queued: the whole branch cache instead. */
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (p->nijc_page < sizeof p->ijc_page / sizeof p->ijc_page[0]) p->ijc_page[p->nijc_page++] = v;
    else p->req_flags |= HV_REQ_IJC_RESET;
    return post_locked_done(target, p);
}

uint64_t hv_cpu_post(HvCpu *target, uint32_t flags) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    p->req_flags |= flags;
    return post_locked_done(target, p);
}

/* HV_SYNC_WAIT: a CPU waiting for another's acknowledgement sleeps (after a short spin) instead of
   spinning and yielding, so a host core is free for the CPU it waits on: the phone has two fast cores
   for three guest CPUs, the display and the app. The kernel's compare-and-wait on a 32-bit word. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#define HV_UL_COMPARE_AND_WAIT 1u
#define HV_ULF_WAKE_ALL 0x100u
#define HV_ULF_NO_ERRNO 0x1000000u

void hv_word_wait(void *addr, uint32_t value, uint32_t timeout_us) {
    __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, addr, value, timeout_us);
}

void hv_word_wake(void *addr) {
    __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, addr, 0);
}

/* Wake whoever sleeps on p's ack_seq (it moved, or p stopped using its TLB). */
static void ack_wake(HvPerCpu *p) {
    if (__atomic_load_n(&p->ack_waiters, __ATOMIC_SEQ_CST))
        __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_WAKE_ALL | HV_ULF_NO_ERRNO, &p->ack_seq, 0);
}

void hv_cpu_ack_wake(HvCpu *cpu) {
    if (cpu->pc_state) ack_wake(cpu->pc_state);
}

void hv_cpu_process_requests(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    uint64_t seq = __atomic_load_n(&p->req_seq, __ATOMIC_ACQUIRE);
    if (seq == __atomic_load_n(&p->ack_seq, __ATOMIC_RELAXED)) return;
    static __thread struct { uint32_t op1, crn, crm, op2; uint64_t xt; } q[64];
    static __thread uint64_t pages[16];
    pthread_mutex_lock(&p->req_mu);
    seq = p->req_seq;
    uint32_t flags = p->req_flags, n = p->nreq, npages = p->nijc_page;
    memcpy(q, p->req, n * sizeof q[0]);
    memcpy(pages, p->ijc_page, npages * sizeof pages[0]);
    p->req_flags = 0;
    p->nreq = 0;
    p->nijc_page = 0;
    pthread_mutex_unlock(&p->req_mu);
    if (flags & HV_REQ_TLB_ALL) {
        cpu->m->stats.flush_why[7]++;
        hv_tlb_flush_all(cpu);
        hv_sites_settle(cpu);
    } else {
        for (uint32_t i = 0; i < n; i++) hv_tlbi_apply(cpu, q[i].op1, q[i].crn, q[i].crm, q[i].op2, q[i].xt);
    }
    if (flags & HV_REQ_SITES) hv_usite_drop(cpu);
    if (flags & HV_REQ_KSITES) hv_ksite_drop(cpu);
    if (flags & HV_REQ_RET) hv_ijc_drop_code_page(cpu, 1);
    if (flags & HV_REQ_IJC_RESET) {
        hv_ijc_reset(cpu, 0);
        hv_ijc_reset(cpu, 1);
    } else {
        for (uint32_t i = 0; i < npages; i++) hv_ijc_drop_code_page(cpu, pages[i]);
    }
    __atomic_store_n(&p->ack_seq, seq, __ATOMIC_RELEASE);
    ack_wake(p);
}

/* For --stats: what target is doing (HvStats.sync_look). Its thread state, then where it stopped if it did. */
static int sync_look(HvMachine *m, HvPerCpu *t) {
    thread_basic_info_data_t ti;
    mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
    if (!t->thread || thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) != KERN_SUCCESS || ti.run_state == TH_STATE_RUNNING)
        return __atomic_load_n(&t->phase, __ATOMIC_RELAXED) % 6;
    arm_thread_state64_t st;
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(t->thread, ARM_THREAD_STATE64, (thread_state_t)&st, &n) != KERN_SUCCESS) return 7;
    uintptr_t pc = (uintptr_t)arm_thread_state64_get_pc(st), base = (uintptr_t)m->jit.base;
    return pc >= base && pc < base + m->jit.capacity * 4 ? 6 : 7;
}

__thread int hv_sync_src;

uint32_t hv_cpu_quiet(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    if (!hv_knob[HV_K_ACKQUIET] || !p || !__atomic_load_n(&p->tlb_live, __ATOMIC_RELAXED)) return ~0u;
    uint32_t was = __atomic_load_n(&p->quiet_skips, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->tlb_live, 0, __ATOMIC_SEQ_CST);
    ack_wake(p);
    return was;
}

/* A waiter gives up only after it has counted in quiet_skips and then still found tlb_live 0 (hv_cpu_sync): so its count
   comes before tlb_live goes back to 1 here, and is seen below. Then what came in is done now (the caller drops what it
   looked up); else not before the dispatcher's next turn: an ack here would tell a waiter that is still waiting that the
   TLBI is over for this CPU, which may yet use what it looked up before (that one ran old code in test_ackquiet). */
int hv_cpu_loud(HvCpu *cpu, uint32_t was) {
    HvPerCpu *p = cpu->pc_state;
    if (was == ~0u) return 0;
    __atomic_store_n(&p->tlb_live, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&p->quiet_skips, __ATOMIC_SEQ_CST) == was) return 0;
    hv_cpu_process_requests(cpu);
    if (cpu->m->stats_interval) cpu->m->stats.quiet_again++;
    return 1;
}

void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq) {
    HvPerCpu *t = target->pc_state, *s = self ? self->pc_state : NULL;
    HvMachine *mm = target->m;
    uint64_t t0 = mm->stats_interval ? mach_absolute_time() : 0;
    if (s) {
        __atomic_store_n(&s->tlb_live, 0, __ATOMIC_SEQ_CST); /* others need not wait for this one meanwhile */
        ack_wake(s);
    }
    int sleep = hv_knob[HV_K_SYNCWAIT], probed = !t0, probed_long = !t0;
    if (s) __atomic_store_n(&s->phase, HV_PHASE_SYNC, __ATOMIC_RELAXED);
    for (uint32_t spins = 0;; spins++) {
        uint64_t ack = __atomic_load_n(&t->ack_seq, __ATOMIC_ACQUIRE);
        if (ack >= seq) break;
        /* What is it doing at 100 us, and at 1 ms? (Asleep below, a turn is up to 100 us: looked at every turn from then.) */
        if (!probed_long && (spins >= 64 || !(spins & 15))) {
            uint64_t dt = mach_absolute_time() - t0;
            if (!probed && dt >= 2400) probed = 1, mm->stats.sync_look[0][sync_look(mm, t)]++;
            if (probed && dt >= 24000) probed_long = 1, mm->stats.sync_look[1][sync_look(mm, t)]++;
        }
        if (!__atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST)) { /* parked: it does the work before it runs again */
            if (!hv_knob[HV_K_ACKQUIET] || !__atomic_load_n(&t->active, __ATOMIC_SEQ_CST)) break;
            /* Maybe only quiet (hv_cpu_quiet): counted first, so it sees this once it is not. */
            __atomic_add_fetch(&t->quiet_skips, 1, __ATOMIC_SEQ_CST);
            if (!__atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST)) {
                if (mm->stats_interval) __atomic_add_fetch(&mm->stats.sync_quiet, 1, __ATOMIC_RELAXED);
                break;
            }
        }
        if (self) hv_cpu_process_requests(self);
        if (sleep && spins >= 64) {
            __atomic_add_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
            /* Asleep until ack_seq's low word moves or 100 us pass (a missed wake costs no more than that). */
            if (__atomic_load_n(&t->ack_seq, __ATOMIC_SEQ_CST) == ack && __atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST))
                __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, &t->ack_seq, (uint32_t)ack, 100);
            __atomic_sub_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
        } else if (spins > 200) {
            sched_yield();
        }
    }
    if (s) {
        __atomic_store_n(&s->tlb_live, 1, __ATOMIC_SEQ_CST);
        /* A CPU that posts a request reads tlb_live after, and goes on if it is 0: so the load of req_seq here may not be
           done before the store above is seen, or both miss and the TLBI is over while this one runs on in its block (a
           TLBI's helper; HV_OP_SYS leaves it only if a request was done). An acquire load (LDAPR) alone may. */
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        hv_cpu_process_requests(self); /* anything that came in while we were not live */
        __atomic_store_n(&s->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED); /* TLBIs are waited for from a helper */
    }
    if (mm->stats_interval) {
        uint64_t dt = mach_absolute_time() - t0;
        int b = dt < 240 ? 0 : dt < 2400 ? 1 : dt < 24000 ? 2 : 3; /* 24 MHz ticks */
        mm->stats.syncs++;
        mm->stats.sync_ticks += dt;
        mm->stats.sync_len[b]++;
        mm->stats.sync_len_ticks[b] += dt;
        mm->stats.sync_src[hv_sync_src & 1]++;
        mm->stats.sync_src_ticks[hv_sync_src & 1] += dt;
    }
}

void hv_big_lock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    uint64_t me = m->big_next++;
    while (m->big_serving != me) pthread_cond_wait(&m->big_cv, &m->big_mu);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_unlock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    m->big_serving++;
    pthread_cond_broadcast(&m->big_cv);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_yield(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    int waiting = m->big_next - m->big_serving > 1;
    pthread_mutex_unlock(&m->big_mu);
    if (!waiting) return;
    hv_big_unlock(m);
    hv_big_lock(m);
}

/* Make cpu leave its block at its next checked exit (and end an in-place WFE wait). */
void hv_cpu_kick(HvCpu *cpu) {
    __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

/* Return tables: nothing to return to. A tag is never 0: salts are not, and no VA has their bits. */
void hv_ret_clear(HvCpu *cpu) {
    memset(cpu->ret_tab, 0, sizeof cpu->ret_tab);
    cpu->ret_salt[0] = cpu->ret_salt[1] = 1ull << 48;
}

void hv_cpu_wake(HvCpu *cpu) {
    __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
    if (cpu->m->stats_interval) cpu->m->stats.kick_src[1]++;
    HvPerCpu *p = cpu->pc_state;
    if (cpu->m->stats_interval) {
        int waiting = !__atomic_load_n(&p->active, __ATOMIC_RELAXED);
        __atomic_add_fetch(&p->hot.wake_from[cpu == hv_self ? 0 : waiting ? 2 : 1], 1, __ATOMIC_RELAXED);
        if (waiting) __atomic_store_n(&p->wake_at, mach_absolute_time(), __ATOMIC_RELAXED);
    }
    int was = __atomic_exchange_n(&p->wake_pending, HV_WAKE_POSTED, __ATOMIC_SEQ_CST);
    if (was == HV_WAKE_ASLEEP) hv_word_wake(&p->wake_pending);
    /* A CPU going to wait on wake_cv says so before it looks at wake_pending, off and halted: seen either here or there. */
    if (__atomic_load_n(&p->cond_waiting, __ATOMIC_SEQ_CST)) {
        pthread_mutex_lock(&p->wake_mu);
        pthread_cond_signal(&p->wake_cv);
        pthread_mutex_unlock(&p->wake_mu);
    }
}

/* HV_KICK_REST: with every CPU parked the kicker has nobody to kick, only the host to keep awake. It says it rests,
   then looks once more; a CPU says it runs (active), then looks whether the kicker rests (unpark). */
void hv_kicker_rest(HvMachine *m, const _Atomic int *stop) {
    __atomic_store_n(&m->kicker_resting, 1, __ATOMIC_SEQ_CST);
    int busy = atomic_load(stop);
    for (int i = 0; i < m->ncpus; i++) busy |= __atomic_load_n(&m->percpu[i].active, __ATOMIC_SEQ_CST);
    if (!busy) hv_word_wait(&m->kicker_resting, 1, 1000000);
    __atomic_store_n(&m->kicker_resting, 0, __ATOMIC_SEQ_CST);
}

void hv_kicker_go(HvMachine *m) {
    if (__atomic_exchange_n(&m->kicker_resting, 0, __ATOMIC_SEQ_CST)) hv_word_wake(&m->kicker_resting);
}

void hv_machine_kick_all(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[2]++;
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) __atomic_store_n(&m->cpus[i]->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

void hv_machine_halt(HvMachine *m, enum HvHaltReason reason) {
    for (int i = 0; i < m->ncpus; i++) if (m->cpus[i]) {
        /* CPU_ON resets a parked CPU under this lock. It must not erase a
           terminal halt while another CPU is shutting the machine down. */
        HvPerCpu *p = m->cpus[i]->pc_state;
        pthread_mutex_lock(&p->wake_mu);
        int running = HV_HALT_NONE;
        atomic_compare_exchange_strong(&m->cpus[i]->halted, &running, reason);
        pthread_mutex_unlock(&p->wake_mu);
    }
    /* CPU_OFF sleeps on wake_cv without a timeout. exit_req/SEV alone only
       interrupts translated code and cannot release that condition wait. */
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) hv_cpu_wake(m->cpus[i]);
}

/* Device work is for CPU 0, which polls the devices. */
void hv_machine_wake(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[3]++;
    if (m->cpu) hv_cpu_wake(m->cpu);
}

void hv_machine_free(HvMachine *m) {
    hv_jit_region_close(&m->jit);
    for (int i = 0; i < m->nram; i++) {
        free(m->ram[i].code_pages);
        free(m->ram[i].page_gen);
        free(m->ram[i].whint);
        free(m->ram[i].ijc_va);
        free(m->ram[i].xhead);
    }
    free(m->blocks);
    free(m->chunk_len);
    free(m->chunk_seg);
    free(m->chunk_next);
    free(m->hash_seen);
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) free(m->seg_slots[i]);
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        /* hv_run keeps a thread send right for statistics; CPU workers have ended. */
        if (m->percpu[i].thread) mach_port_deallocate(mach_task_self(), m->percpu[i].thread);
        free(m->percpu[i].ijc);
        free(m->percpu[i].ucode);
        free(m->percpu[i].ucode_host);
        free(m->percpu[i].ucode_next);
        free(m->percpu[i].cid_head);
        free(m->percpu[i].page_head);
        free(m->percpu[i].page_next);
        free(m->percpu[i].cid_vmall);
        free(m->percpu[i].ucode_offs);
        free(m->percpu[i].ucode_adopt);
        free(m->percpu[i].cid_prev);
        free(m->percpu[i].asid_last);
        free(m->percpu[i].cid_epoch);
        free(m->percpu[i].cid_chunks);
        for (int k = 0; k < HV_STASHES; k++) {
            free(m->percpu[i].stash[k].slot);
            free(m->percpu[i].stash[k].ent);
        }
        if (m->locks_initialized) {
            pthread_mutex_destroy(&m->percpu[i].wake_mu);
            pthread_cond_destroy(&m->percpu[i].wake_cv);
            pthread_mutex_destroy(&m->percpu[i].req_mu);
        }
    }
    free(m->slots);
    free(m->slot_site);
    free(m->slot_stub);
    free(m->slot_cond);
    free(m->slot_xa);
    free(m->slot_xpa);
    free(m->slot_xnext);
    free(m->slot_xprev);
    free(m->slot_tseg);
    free(m->slot_tprev);
    free(m->slot_tnext);
    free(m->slot_free);
    free(m->hot_map);
    free(m->hots);
    free(m->hot_slots);
    if (m->locks_initialized) {
        pthread_mutex_destroy(&m->big_mu);
        pthread_cond_destroy(&m->big_cv);
        pthread_mutex_destroy(&m->dev_mu);
        pthread_mutex_destroy(&m->tr_mu);
        pthread_mutex_destroy(&m->stw_mu);
        pthread_cond_destroy(&m->stw_cv);
    }
    memset(m, 0, sizeof *m);
}

int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly) {
    if (m->nram == HV_MAX_RAM) return -1;
    HvRam *r = &m->ram[m->nram++];
    r->pa = pa;
    r->size = size;
    r->host = host;
    r->readonly = readonly;
    size_t pages = (size + (1u << HV_TLB_PAGE_BITS) - 1) >> HV_TLB_PAGE_BITS;
    r->pages_log2 = 0;
    while ((1ull << r->pages_log2) < pages) r->pages_log2++;
    /* A power of two, so translated code bounds-checks a page index with one shift (IC IVAU). */
    r->code_pages = calloc((size_t)1 << r->pages_log2, 1);
    if (!m->main_ram || size > m->main_ram->size) m->main_ram = r;
    r->page_gen = calloc(pages, sizeof *r->page_gen);
    r->npages = pages;
    r->whint = calloc(pages * HV_MAX_CPUS, sizeof *r->whint);
    r->ijc_va = calloc(pages, sizeof *r->ijc_va);
    r->xhead = calloc(pages, sizeof *r->xhead);
    return r->code_pages && r->page_gen && r->whint && r->ijc_va && r->xhead ? 0 : -1;
}

int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name) {
    if (m->nmmio == HV_MAX_MMIO) return -1;
    m->mmio[m->nmmio++] = (HvMmio){pa, size, opaque, read, write, name, 0};
    return 0;
}

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa) {
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (pa - r->pa < r->size) return r;
    }
    return NULL;
}

void hv_reset_block_chunks(HvMachine *m) {
    for (uint32_t c = 0; c < m->nblock_chunks; c++) {
        m->chunk_len[c] = 0;
        m->chunk_seg[c] = 0;
        m->chunk_next[c] = c + 1u < m->nblock_chunks ? c + 1u : ~0u;
    }
    m->free_chunk_head = m->nblock_chunks ? 0u : ~0u;
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) m->seg_chunk_head[i] = m->seg_chunk_tail[i] = ~0u;
}

HvBlock *hv_block_at(HvMachine *m, const uint32_t *pc) {
    /* Blocks are placed into fixed chunks per JIT segment: scan only the segment containing pc. */
    if (!m->nblocks || !pc || pc < m->jit.base) return NULL;
    if (m->hot) return hv_hot_block_at(m, pc); /* their code is in no order then */
    uint32_t seg = hv_jit_seg_of(m, pc);
    HvBlock *best = NULL;
    for (uint32_t c = m->seg_chunk_head[seg]; c != ~0u && c < m->nblock_chunks; c = m->chunk_next[c]) {
        uint32_t len = m->chunk_len[c];
        if (!len) continue;
        if (len > m->block_chunk) len = m->block_chunk;
        HvBlock *arr = &m->blocks[(size_t)c * m->block_chunk];
        if (arr[0].code && arr[0].code > pc && (size_t)(arr[0].code - pc) > (1u << 18)) continue;
        uint32_t lo = 0, hi = len - 1u;
        while (lo < hi) {
            uint32_t mid = (lo + hi + 1u) / 2u;
            if (arr[mid].code && arr[mid].code <= pc) lo = mid;
            else hi = mid - 1u;
        }
        if (arr[lo].code && arr[lo].code <= pc && (!best || arr[lo].code > best->code)) best = &arr[lo];
    }
    return best;
}

/* The far jumps (HV_SHORT_EXITS): see hv_exits_make in machine.h. */
#define FAR_LDR 0x5800004fu /* ldr x15, .+8 */
#define FAR_BR 0xd61f01e0u  /* br x15 */
#define SHORT_ADR 0x10000047u /* adr x7, .+8 */
static uint32_t far_maps(uint32_t n) { return (n + 31) / 32; }
static uint32_t far_first(uint32_t n) { return HV_EXITS_MAPS + ((2 * far_maps(n) + 3) & ~3u); }
static uint32_t far_count(size_t chunk) { return chunk / 128 < 8 ? 8 : chunk / 128 > 2048 ? 2048 : (uint32_t)(chunk / 128); }
uint32_t hv_exits_words(size_t chunk) { return far_first(far_count(chunk)) + 4 * far_count(chunk); }

static void far_set(HvMachine *m, uint32_t *jump, const uint32_t *to) {
    uint64_t v = (uint64_t)(uintptr_t)to;
    hv_jit_write(&m->jit, jump + 2, &v, 8);
}
static void word_set(HvMachine *m, uint32_t *at, uint32_t v) { hv_jit_write(&m->jit, at, &v, 4); }

/* No lock (hv_translate_place): the chunk is this thread's, and nothing leads there. at is even. */
void hv_exits_make(HvMachine *m, uint32_t *at, uint32_t words) {
    static __thread uint32_t w[HV_EXITS_MAPS + 2 * 64 + 4 * 2048];
    uint32_t n = 0;
    while (far_first(n + 1) + 4 * (n + 1) <= words && n < 2048) n++;
    uint32_t first = far_first(n);
    memset(w, 0, words * 4);
    w[HV_EXITS_CHAIN] = 0xf9400000u | (HV_CPU_SHORT_CHAIN / 8) << 10 | 28 << 5 | 15, w[HV_EXITS_CHAIN + 1] = FAR_BR;
    w[HV_EXITS_LOOKUP] = 0xf9400000u | (HV_CPU_SHORT_XJUMP / 8) << 10 | 28 << 5 | 15, w[HV_EXITS_LOOKUP + 1] = FAR_BR;
    w[HV_EXITS_N] = n;
    if (n & 31) w[HV_EXITS_MAPS + n / 32] = ~0u << (n & 31); /* there are none of these */
    for (uint32_t i = 0; i < n; i++) {
        uint32_t *j = &w[first + 4 * i];
        uint64_t self = (uint64_t)(uintptr_t)(at + first + 4 * i);
        j[0] = FAR_LDR, j[1] = FAR_BR;
        memcpy(j + 2, &self, 8);
    }
    hv_jit_write(&m->jit, at, w, words * 4);
    hv_jit_finish(&m->jit, at, words);
}

uint32_t *hv_exits_of(const uint32_t *stub) {
    if (!stub || stub[0] != SHORT_ADR) return NULL;
    return (uint32_t *)(uintptr_t)(stub + 1) + ((int32_t)(stub[1] << 6) >> 6) - HV_EXITS_CHAIN;
}

uint32_t *hv_far_jump(HvMachine *m, uint32_t *x, const uint32_t *code) {
    if (!x) return NULL;
    uint32_t n = x[HV_EXITS_N], maps = far_maps(n), *taken = x + HV_EXITS_MAPS, *dead = taken + maps, first = far_first(n);
    uint64_t now = m->stats.evictions, stamp;
    for (int again = 0; again < 2; again++) {
        for (uint32_t k = 0; k < maps; k++) {
            uint32_t w = (x[HV_EXITS_HAND] + k) % maps;
            if (taken[w] == ~0u) continue;
            uint32_t bit = (uint32_t)__builtin_ctz(~taken[w]);
            uint32_t *jump = x + first + 4 * (32 * w + bit);
            word_set(m, &taken[w], taken[w] | 1u << bit);
            if (w != x[HV_EXITS_HAND]) word_set(m, &x[HV_EXITS_HAND], w);
            far_set(m, jump, code); /* before the B, which the caller writes (hv_jit_write: a release) */
            m->stats.far_own++;
            return jump;
        }
        /* Once every CPU has been out of translated code since the last of the dead ones died (an eviction), nothing is on its way
           through them, and they are made to go to themselves. They are free at the next eviction: until a CPU has been out
           again, nothing orders its fetch of a new B before its load of a target older than that. */
        memcpy(&stamp, &x[HV_EXITS_STAMP], 8); /* evictions then * 2, | 1: they go to themselves */
        if (stamp >> 1 >= now) break;
        uint32_t any = 0, ready = stamp & 1;
        for (uint32_t w = 0; w < maps; w++) {
            any |= dead[w];
            if (ready) {
                if (dead[w]) word_set(m, &taken[w], taken[w] & ~dead[w]), word_set(m, &dead[w], 0);
                continue;
            }
            for (uint32_t d = dead[w]; d; d &= d - 1) {
                uint32_t *jump = x + first + 4 * (32 * w + (uint32_t)__builtin_ctz(d));
                far_set(m, jump, jump);
            }
        }
        if (!any) break;
        if (!ready) {
            stamp = now << 1 | 1;
            hv_jit_write(&m->jit, &x[HV_EXITS_STAMP], &stamp, 8);
            hv_jit_finish(&m->jit, &x[HV_EXITS_STAMP], 2);
            break;
        }
    }
    m->stats.far_shared++;
    return NULL;
}

void hv_far_free(HvMachine *m, const uint32_t *site, const uint32_t *stub, int stopped) {
    uint32_t insn = *site;
    if ((insn & 0xfc000000u) != 0x14000000u) return;
    const uint32_t *to = site + ((int32_t)(insn << 6) >> 6);
    if (to - site >= 1 << 18 || site - to >= 1 << 18) return; /* no far jump: those are in the exit's own chunk */
    uint32_t *x = hv_exits_of(stub);
    if (!x) return;
    uint32_t n = x[HV_EXITS_N], *taken = x + HV_EXITS_MAPS, *dead = taken + far_maps(n);
    uint32_t *jumps = x + far_first(n);
    if (to < jumps || to >= jumps + 4 * n) return;
    uint32_t i = (uint32_t)(to - jumps) / 4;
    if (stopped) {
        far_set(m, jumps + 4 * i, jumps + 4 * i);
        word_set(m, &taken[i / 32], taken[i / 32] & ~(1u << i % 32));
    } else { /* a CPU may be on its way through it, and go where it went, as one does that passed the B before */
        uint64_t now = m->stats.evictions << 1;
        word_set(m, &dead[i / 32], dead[i / 32] | 1u << i % 32);
        hv_jit_write(&m->jit, &x[HV_EXITS_STAMP], &now, 8);
        m->stats.far_dead++;
    }
}

uint32_t *hv_smc_counts;
uint64_t *hv_smc_last;
uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;

void hv_invalidate_code(HvMachine *m, uint64_t pa) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r) return;
    uint64_t pg = (pa - r->pa) >> HV_TLB_PAGE_BITS;
    if (!r->code_pages[pg]) return;
    /* Blocks remember the generation they were made under; a stale one is
       retranslated the next time it is looked up. The block running now may
       finish with the old code, as it would with a real instruction pipeline. */
    uint8_t settled = 2; /* one being settled stays marked: nothing is made from it yet */
    __atomic_compare_exchange_n(&r->code_pages[pg], &settled, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&r->page_gen[pg], 1, __ATOMIC_SEQ_CST);
    m->stats.flush_smc++;
    if (hv_smc_counts && pg < hv_smc_pages) {
        hv_smc_counts[pg]++;
        uint64_t caller = hv_self ? hv_self->pc : 0;
        hv_smc_last[pg] = caller;
        if (hv_self) hv_smc_cpu++;
        else hv_smc_dma++;
    }
    /* Exits from other pages chained into the stale blocks go back to their stub
       (whose next chain finds the new translation). Under the translation lock,
       as chaining them is: one that saw the old generation is done by now. */
    pthread_mutex_lock(&m->tr_mu);
    for (uint32_t k = r->xhead[pg]; k;) {
        uint32_t idx = k - 1;
        k = m->slot_xnext[idx];
        m->slot_xnext[idx] = 0;
        m->slot_xprev[idx] = 0;
        m->slot_xpa[idx] = 0;
        if (m->slot_tseg[idx]) hv_slot_tlist_unlink(m, idx);
        __atomic_store_n(&m->slots[idx], 0, __ATOMIC_RELEASE);
        uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
        if (site) {
            const uint32_t *stub = hv_slot_dec(m, m->slot_stub[idx]);
            hv_far_free(m, site, stub, 0);
            uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff); /* back to its stub */
            hv_jit_write(&m->jit, site, &insn, 4);
            hv_jit_finish(&m->jit, site, 1);
        }
        m->nxchained--;
    }
    r->xhead[pg] = 0;
    pthread_mutex_unlock(&m->tr_mu);
    /* The indirect-branch cache may lead into the stale blocks: drop those entries (or, without HV_IJC_PAGES, the
       whole cache), here at once and on the other CPUs before they next leave a block (their cache lookups and
       chained exits check exit_req first). Which entries: the page's blocks were cached under one VA page (ijc_va,
       read after the generation went up; a fill notes its page before checking the generation, see
       hv_ijc_fill_checked), so only that page's; under none, only the return predictions go; under several, all. */
    uint64_t v = __atomic_exchange_n(&r->ijc_va[pg], 0, __ATOMIC_SEQ_CST);
    if (!hv_knob[HV_K_IJCPAGES]) v = ~0ull;
    if (m->stats_interval) m->stats.code_ijc[!v ? 0 : v == ~0ull ? 2 : 1]++;
    if (!v) v = 1;
    for (int i = 0; i < m->ncpus; i++) {
        HvCpu *c = m->cpus[i];
        if (!c) continue;
        /* Only a CPU may reset its own cache; from any other thread (a device,
           or no CPU running yet) it is a request, or a running CPU could read a
           half-written entry and jump into the wrong code. */
        if (c == hv_self) {
            if (v == ~0ull) {
                hv_ijc_reset(c, 0);
                hv_ijc_reset(c, 1);
            } else {
                hv_ijc_drop_code_page(c, v);
            }
        } else if (v == ~0ull) {
            hv_cpu_post(c, HV_REQ_IJC_RESET);
        } else {
            hv_cpu_post_ijc_page(c, v);
        }
    }
    m->stats.reset_why[4]++;
    /* Make a running chain leave (chains stay patched: see chain() in dispatch.c). */
    hv_machine_kick_all(m);
}

void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || !len || pa + len - r->pa > r->size) return;
    uint64_t first = (pa - r->pa) >> HV_TLB_PAGE_BITS, last = (pa + len - 1 - r->pa) >> HV_TLB_PAGE_BITS;
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* the data, then the look at code_pages: as in hv_phys_write */
    for (uint64_t pg = first; pg <= last; pg++)
        if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) hv_invalidate_code(m, r->pa + (pg << HV_TLB_PAGE_BITS));
}

HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa) {
    for (int i = 0; i < m->nmmio; i++) {
        HvMmio *d = &m->mmio[i];
        if (pa - d->pa < d->size) return d;
    }
    return NULL;
}

void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || pa + len - r->pa > r->size) return NULL;
    return r->host + (pa - r->pa);
}

/* Guest RAM to or from a buffer. What a guest load or store moves goes in one access of its size, as other CPUs must never
   see half of one (memcpy may go byte by byte); 16 bytes (a pair or a vector) in one of 16, whole when aligned. */
static void ram_read(void *buf, const uint8_t *p, unsigned len) {
    uint64_t v = 0;
    switch (len) {
    case 1: __asm__ volatile("ldrb %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); break;
    case 2: __asm__ volatile("ldrh %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); break;
    case 4: __asm__ volatile("ldr %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); break;
    case 8: __asm__ volatile("ldr %0, [%1]" : "=r"(v) : "r"(p) : "memory"); break;
    case 16: {
        uint64_t hi;
        __asm__ volatile("ldp %0, %1, [%2]" : "=&r"(v), "=r"(hi) : "r"(p) : "memory"); /* no SIMD here: the guest's may be live */
        memcpy(buf, &v, 8), memcpy((uint8_t *)buf + 8, &hi, 8);
        return;
    }
    default: memcpy(buf, p, len); return;
    }
    memcpy(buf, &v, len);
}

static void ram_write(uint8_t *p, const void *buf, unsigned len) {
    uint64_t v[2] = {0, 0};
    if (len <= 16) memcpy(v, buf, len);
    switch (len) {
    case 1: __asm__ volatile("strb %w0, [%1]" : : "r"(v[0]), "r"(p) : "memory"); break;
    case 2: __asm__ volatile("strh %w0, [%1]" : : "r"(v[0]), "r"(p) : "memory"); break;
    case 4: __asm__ volatile("str %w0, [%1]" : : "r"(v[0]), "r"(p) : "memory"); break;
    case 8: __asm__ volatile("str %0, [%1]" : : "r"(v[0]), "r"(p) : "memory"); break;
    case 16: __asm__ volatile("stp %0, %1, [%2]" : : "r"(v[0]), "r"(v[1]), "r"(p) : "memory"); break;
    default: memcpy(p, buf, len);
    }
}

/* MMIO is accessed in naturally sized pieces of at most 8 bytes. */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len) {
    void *p = hv_phys_ptr(m, pa, len);
    if (p) {
        ram_read(buf, p, len);
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    if (!d->self_locked) hv_dev_lock(m);
    uint64_t v = d->read ? d->read(d->opaque, pa - d->pa, len) : 0;
    if (!d->self_locked) hv_dev_unlock(m);
    memcpy(buf, &v, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio read  %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    return 0;
}

int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (r && pa + len - r->pa <= r->size) {
        if (r->readonly) return 0; /* ROM: writes are ignored */
        uint64_t off = pa - r->pa;
        uint64_t first = off >> HV_TLB_PAGE_BITS, last = (off + len - 1) >> HV_TLB_PAGE_BITS;
        for (uint64_t pg = first; pg <= last; pg++)
            if (r->code_pages[pg]) hv_invalidate_code(m, r->pa + (pg << HV_TLB_PAGE_BITS)); /* a write to code */
        if (m->watch_pa && m->watch_pa - pa < len) {
            uint64_t v = 0;
            memcpy(&v, (const uint8_t *)buf + (m->watch_pa - pa), len - (m->watch_pa - pa) < 8 ? len - (m->watch_pa - pa) : 8);
            fprintf(stderr, "hengevm: watch: write to pa %llx = %llx (%u bytes at pa %llx) by pc %llx\n",
                    (unsigned long long)m->watch_pa, (unsigned long long)v, len, (unsigned long long)pa,
                    (unsigned long long)m->access_pc);
        }
        ram_write(r->host + off, buf, len);
        /* It may have become code since: then what was made from it may miss this write (the mark goes up before the code is read). */
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (uint64_t pg = first; pg <= last; pg++)
            if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_RELAXED)) hv_invalidate_code(m, r->pa + (pg << HV_TLB_PAGE_BITS));
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    uint64_t v = 0;
    memcpy(&v, buf, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio write %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    if (!d->self_locked) hv_dev_lock(m);
    if (d->write) d->write(d->opaque, pa - d->pa, v, len);
    if (!d->self_locked) hv_dev_unlock(m);
    return 0;
}

uint64_t hv_machine_blocks(const HvMachine *m) {
    uint64_t n = 0;
    for (int i = 0; i < HV_MAX_CPUS; i++) n += __atomic_load_n(&m->percpu[i].blocks, __ATOMIC_RELAXED);
    return n;
}

void hv_stats_collect(HvMachine *m) {
    HvStats *s = &m->stats;
    s->blocks = hv_machine_blocks(m);
#define HV_HOT_A(f, n)                                                                                      \
    for (int j = 0; j < (n); j++) {                                                                      \
        uint64_t t = 0;                                                                                  \
        for (int i = 0; i < HV_MAX_CPUS; i++) t += __atomic_load_n(&m->percpu[i].hot.f[j], __ATOMIC_RELAXED); \
        s->f[j] = t;                                                                                     \
    }
#define HV_HOT_S(f)                                                                                          \
    {                                                                                                        \
        uint64_t t = 0;                                                                                      \
        for (int i = 0; i < HV_MAX_CPUS; i++) t += __atomic_load_n(&m->percpu[i].hot.f, __ATOMIC_RELAXED); \
        s->f = t;                                                                                            \
    }
    HV_HOT_ARRAYS(HV_HOT_A)
    HV_HOT_SCALARS(HV_HOT_S)
#undef HV_HOT_A
#undef HV_HOT_S
}

void hv_cpu_reset(HvCpu *cpu, HvMachine *m) {
    hv_cpu_reset_index(cpu, m, 0);
}

void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index) {
    /* Everything but m and pc_state: other CPUs' TLBIs read those of a CPU
       being started (PSCI CPU_ON) at any time. */
    _Static_assert(offsetof(HvCpu, m) < offsetof(HvCpu, pc_state), "HvCpu layout");
    size_t a = offsetof(HvCpu, m), b = offsetof(HvCpu, pc_state);
    memset(cpu, 0, a);
    memset((char *)cpu + a + sizeof cpu->m, 0, b - a - sizeof cpu->m);
    memset((char *)cpu + b + sizeof cpu->pc_state, 0, sizeof *cpu - b - sizeof cpu->pc_state);
    cpu->m = m;
    cpu->index = index;
    cpu->cntvoff = m->cntvoff;
    cpu->pc_state = &m->percpu[index];
    m->cpus[index] = cpu;
    if (m->ncpus <= (int)index) m->ncpus = (int)index + 1;
    if (index == 0) m->cpu = cpu;
    HvPerCpu *p = cpu->pc_state;
    /* Ids start over, so entries tagged with the old ones must go. */
    for (int t = 0; t < HV_IJC_TABLES; t++)
        if (p->ijc_tables_used >> t & 1) memset(p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8), 0, HV_IJC_TABLE_BYTES);
    p->ijc_tables_used = 0;
    memset(p->ijc_keyed, 0, sizeof p->ijc_keyed);
    p->ijc_keyed_count = 0;
    memset(p->ijc_pages, 0, sizeof p->ijc_pages);
    memset(p->ijc_hint, 0, sizeof p->ijc_hint);
    /* And so must the (id, page) set and its lists: a page found there under a reused id would not be listed again. */
    memset(p->global_pages, 0, sizeof p->global_pages);
    memset(p->ran_user, 0, sizeof p->ran_user);
    memset(p->ran_kernel, 0, sizeof p->ran_kernel);
    p->global_lo = ~0ull, p->global_hi = 0;
    memset(p->ucode, 0, sizeof *p->ucode << HV_UCODE_BITS);
    memset(p->cid_head, 0, 65536 * sizeof *p->cid_head);
    memset(p->page_head, 0, (1u << HV_PAGE_IDS_BITS) * sizeof *p->page_head);
    p->ucode_count = 0;
    p->last_fill[0] = p->last_fill[1] = 0;
    hv_fill_seen_clear(p, 0), hv_fill_seen_clear(p, 1);
    p->ijc_low = 0;
    p->vmall_next = 0;
    p->adopt_page = 0, p->adopting = 0, p->last_slot[0] = p->last_slot[1] = -1;
    memset(p->cid_prev, 0, 65536 * sizeof *p->cid_prev);
    memset(p->asid_last, 0, 65536 * sizeof *p->asid_last);
    memset(p->jc, 0, sizeof p->jc);
    cpu->ijc = (uint64_t)(uintptr_t)p->ijc;
    cpu->lines_ptr = (uint64_t)(uintptr_t)&p->irq_line;
    for (int t = 0; t < HV_IJC_TABLES; t++) cpu->ijc_tab[t] = (uint64_t)(uintptr_t)(p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8));
    hv_ret_clear(cpu);
    cpu->next_cid = 1;
    cpu->kernel_gen = 1;
    cpu->ijc_salt[1] = 1ull << 48; /* tags of an all-zero table never match */
    hv_ijc_switch(cpu);
    hv_memstat_cpu(cpu);
    cpu->exit_routine = (uint64_t)hv_exit;
    cpu->helper_routine = (uint64_t)hv_helper_entry;
    cpu->helper_thunk = (uint64_t)hv_helper_thunk;
    cpu->chain_thunk = (uint64_t)hv_chain_thunk;
    cpu->ijc_thunk = (uint64_t)hv_ijc_thunk;
    cpu->xjump_thunk = (uint64_t)(hv_knob[HV_K_IJCGLOBAL] == 1 ? hv_xjump_thunk_g : hv_xjump_thunk); /* as ijc_salts_sync */
    cpu->group_thunk = (uint64_t)hv_group_thunk;
    cpu->short_chain = (uint64_t)hv_short_chain;
    cpu->short_xjump = (uint64_t)(hv_knob[HV_K_IJCGLOBAL] == 1 ? hv_short_xjump_g : hv_short_xjump);
    cpu->slots = (uint64_t)(uintptr_t)m->slots;
    cpu->plain_pc = ~0ull;
    cpu->el = 1;
    cpu->spsel = 1;
    cpu->daif = HV_PSTATE_DAIF;
    cpu->excl_addr = ~0ull;
    /* Architectural reset value has the MMU and caches off; RES1 bits set. */
    cpu->sctlr_el1 = 0x30d00980; /* RES1 bits, and ITD and SED, which read as 1 without AArch32 at EL0 */
    cpu->nkernel_fills = HV_KERNEL_FILLS + 1; /* nothing is logged yet: make every entry invalid */
    cpu->sites_used = cpu->ksites_used = cpu->klinear_used = 1; /* and these */
    hv_tlb_flush(cpu);
}
