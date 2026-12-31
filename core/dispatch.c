#include <TargetConditionals.h>
#include "dispatch.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sched.h>
#include <sys/sysctl.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>
#include <unistd.h>

#include "exception.h"
#include "memop.h"
#include "memstat.h"
#include "mmu.h"
#include "phases.h"
#include "sysreg.h"
#include "translate.h"

static int poison_on(void) {
    static int poison = -1;
    if (poison < 0) poison = getenv("HV_JIT_POISON") != NULL;
    return poison;
}

/* Was this code translated before? (hashed, approximate). Cleared on a full flush or eviction so the diagnostic
   counts retranslations in the current cache window rather than saturating. */
static uint64_t seen_va[1 << 18], seen_vapa[1 << 18], seen_pa[1 << 18];
static void reset_retrans(void) { memset(seen_va, 0, sizeof seen_va); memset(seen_vapa, 0, sizeof seen_vapa); memset(seen_pa, 0, sizeof seen_pa); }

/* HV_SEEN_STATS=1 (measuring, 160 MB): why each block was translated, over the whole run: unlike the counters above,
   never cleared, so blocks that were evicted and are wanted again show as such. Filters of 2^28 bits (hashed: a few in
   a hundred too many "seen" after ten million blocks). Called under the translation lock. */
enum { WHY_EVICTED, WHY_GEN, WHY_FLAGS, WHY_PA, WHY_VA, WHY_NEW, WHY_COUNT };
static uint64_t *seen_ever[5];
static int seen_ever_hit(int f, uint64_t key) {
    key ^= key >> 29;
    uint32_t h = (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 36);
    int hit = seen_ever[f][h >> 6] >> (h & 63) & 1;
    seen_ever[f][h >> 6] |= 1ull << (h & 63);
    return hit;
}
static int why_translated(const HvBlock *b, const uint32_t *code) {
    static int on = -1;
    if (on < 0) {
        on = getenv("HV_SEEN_STATS") && atoi(getenv("HV_SEEN_STATS"));
        for (int f = 0; f < 5 && on; f++)
            if (!(seen_ever[f] = calloc(1u << 22, 8))) on = 0;
    }
    if (!on) return -1;
    const uint64_t K = 0xc2b2ae3d27d4eb4full, L = 0x165667b19e3779f9ull;
    uint64_t text = b->ninsns; /* the guest instructions themselves */
    for (uint32_t i = 0; i < b->ninsns; i++) text = (text ^ code[i]) * K, text ^= text >> 31;
    uint64_t at = (b->va >> 2) * K ^ (b->pa >> 2) * L;
    int same = seen_ever_hit(0, (at ^ b->flags) * K ^ b->gen);
    int gen = seen_ever_hit(1, (at ^ b->flags) * L);
    int flags = seen_ever_hit(2, at);
    int pa = seen_ever_hit(3, (text ^ b->flags) * L ^ (b->va >> 2) * K);
    int va = seen_ever_hit(4, (text ^ b->flags) * L ^ ((b->va >> 2) & 4095) * K); /* the same place in some 16 KB page */
    return same ? WHY_EVICTED : gen ? WHY_GEN : flags ? WHY_FLAGS : pa ? WHY_PA : va ? WHY_VA : WHY_NEW;
}

/* HV_JIT_RELEASE (a sum): 1, code nothing leads to any more (an evicted segment, a flushed cache) goes back to the OS
   zeroed instead of staying dirty; 2, so do the block records (and, at a flush, the exit records) that described it.
   Their pages would otherwise sit in iOS's compressor or swap until the space is used again, and then be brought back
   only to be written over. Counted in HvStats.release_*. Every CPU is stopped. */
static int release_note(HvMachine *m, int r, size_t bytes) {
    if (r == 1) m->stats.released_mb += bytes >> 20;
    else if (r == 2) m->stats.release_reusable_mb += bytes >> 20;
    else if (r < 0) m->stats.release_refused_mb += bytes >> 20;
    return r;
}
static int release_code(HvMachine *m, uint32_t *start, size_t words) {
#if TARGET_OS_IPHONE
    /* Never on a device: madvise(MADV_ZERO) on the JIT region panicked an M2 iPad's kernel twice (2026-12-30, "Unexpected
       fault in kernel physical aperture" while zeroing a 16 KB page; .work/crash-1230-1732). */
    return 0;
#endif
    if (!(hv_knob[HV_K_JITRELEASE] & 1) || !words) return 0;
    uint64_t t0 = mach_absolute_time();
    int r = release_note(m, hv_jit_release(&m->jit, start, words), words * sizeof(uint32_t));
    m->stats.release_ticks += mach_absolute_time() - t0;
    return r;
}
static void release_mem(HvMachine *m, void *start, size_t bytes) {
    if (!(hv_knob[HV_K_JITRELEASE] & 2) || !bytes) return;
    uint64_t t0 = mach_absolute_time();
    release_note(m, hv_mem_release(start, bytes), bytes);
    m->stats.release_ticks += mach_absolute_time() - t0;
}

void hv_flush_blocks(HvMachine *m) {
    m->stats.block_flushes++;
    __atomic_add_fetch(&m->flush_count, 1, __ATOMIC_RELAXED);
    m->anyva = hv_knob[HV_K_ANYVA];
    m->regions = hv_knob[HV_K_REGIONS];
    m->stack = hv_knob[HV_K_STACK];
    m->kstack = hv_knob[HV_K_KSTACK];
    m->klinear = hv_knob[HV_K_KLINEAR];
    m->short_exits = hv_knob[HV_K_SHORTEXITS] && m->max_slots <= HV_SHORT_SLOT;
    m->tlbi_defer = hv_knob[HV_K_TLBIDEFER];
    m->ksites = hv_knob[HV_K_KSITES];
    m->site_stack = hv_knob[HV_K_SITESTACK];
    m->sites = hv_knob[HV_K_SITES];
    m->gsites = hv_knob[HV_K_GSITES];
    hv_hot_reset(m);
    m->hot = hv_knob[HV_K_HOT];
    hv_memstat_setup(m); /* may turn those off */
    __atomic_add_fetch(&m->jit_gen, 1, __ATOMIC_SEQ_CST);
    reset_retrans();
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) {
            hv_ijc_reset(m->cpus[i], 0);
            hv_ijc_reset(m->cpus[i], 1);
            hv_ret_clear(m->cpus[i]); /* they point at code that is going */
            memset(m->percpu[i].jc, 0, sizeof m->percpu[i].jc);
        }
    memset(m->hash, 0, sizeof m->hash);
    size_t held = hv_jit_extent(&m->jit); /* before the layout below empties it */
    if (m->nblocks) release_mem(m, m->blocks, (size_t)m->max_blocks * sizeof *m->blocks);
    if (m->nslots) {
        size_t n = m->nslots < m->max_slots ? m->nslots : m->max_slots;
        release_mem(m, m->slots, n * sizeof *m->slots), release_mem(m, m->slot_site, n * sizeof *m->slot_site);
        release_mem(m, m->slot_stub, n * sizeof *m->slot_stub), release_mem(m, m->slot_cond, n * sizeof *m->slot_cond);
        release_mem(m, m->slot_xa, n * sizeof *m->slot_xa), release_mem(m, m->slot_xpa, n * sizeof *m->slot_xpa);
        release_mem(m, m->slot_xnext, n * sizeof *m->slot_xnext), release_mem(m, m->slot_xprev, n * sizeof *m->slot_xprev);
        release_mem(m, m->slot_tseg, n * sizeof *m->slot_tseg), release_mem(m, m->slot_tprev, n * sizeof *m->slot_tprev);
        release_mem(m, m->slot_tnext, n * sizeof *m->slot_tnext);
    }
    m->nblocks = 0;
    hv_reset_block_chunks(m);
    m->nslots = 0;
    m->nslot_free = m->slot_take = 0;
    m->nxchained = 0;
    m->slot_trash_head = 0;
    memset(m->tseg_head, 0, sizeof m->tseg_head);
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) m->seg_slots_len[i] = 0;
    for (int i = 0; i < m->nram; i++) memset(m->ram[i].xhead, 0, m->ram[i].npages * sizeof *m->ram[i].xhead); /* slots restart from 0 */
    m->jit.limit = hv_knob[HV_K_JITCAP] > 0 ? ((size_t)hv_knob[HV_K_JITCAP] << 20) / sizeof(uint32_t) : 0; /* MB of it to use (testing) */
    /* HV_JIT_CAP lowered: what is beyond it is zeroed once, so it costs iOS nothing to keep (memory pressure A/B: the
       old code there would stay in the compressor). Every CPU is stopped; nothing leads there any more. */
    size_t cap = m->jit.limit && m->jit.limit < m->jit.capacity ? m->jit.limit : m->jit.capacity, clean = m->jit_clean ? m->jit_clean : m->jit.capacity;
    if (cap < clean && release_code(m, m->jit.base + cap, clean - cap) != 1) hv_jit_discard(&m->jit, m->jit.base + cap, clean - cap);
    m->jit_clean = cap;
    release_code(m, m->jit.base, held < cap ? held : cap);
    hv_jit_layout(m); /* after the limit: segments of what is used; empties it */
    /* HV_JIT_POISON: nothing old is left to run, so a stale pointer faults where it is used. */
    m->gen_checks = poison_on();
    if (m->gen_checks) hv_jit_poison(&m->jit, m->jit.base, m->jit.capacity);
}

/* The code cache as a ring: when it fills, only the oldest segment's blocks go, not every block. A full flush made
   the guest translate its whole working set again at once (a macOS 27 boot on a phone filled 1.5 GB in about three
   minutes, and every flush after that started the storm over); the blocks kept are mostly the hot ones, and the ones
   that went come back one by one as they are run.

   What can lead into the segment, and how it stops: the hash and the per-CPU front caches (rebuilt and emptied),
   the indirect-branch caches and return predictions (emptied, as a flush does), exits chained into its blocks from
   blocks elsewhere (sent back to their stubs, as hv_invalidate_code does for a page), and a CPU's chunk of space there
   (seg_epoch). Exits whose own code was there free their slots for new blocks. */
void hv_evict_blocks(HvMachine *m) {
    HvJitRegion *r = &m->jit;
    if (!r->seg_words || r->too_big) {
        m->stats.flush_full++;
        hv_flush_blocks(m);
        return;
    }
    uint64_t t0 = mach_absolute_time();
    uint32_t seg = hv_jit_evict_next(r);
    const uint32_t *lo = r->base + (size_t)seg * r->seg_words, *hi = lo + r->seg_words;
#define GONE(p) ((const uint32_t *)(uintptr_t)(p) >= lo && (const uint32_t *)(uintptr_t)(p) < hi)
    m->stats.evictions++;
    __atomic_add_fetch(&m->flush_count, 1, __ATOMIC_RELAXED);
    reset_retrans();
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) {
            hv_ijc_reset(m->cpus[i], 0);
            hv_ijc_reset(m->cpus[i], 1);
            hv_ret_clear(m->cpus[i]);
            memset(m->percpu[i].jc, 0, sizeof m->percpu[i].jc);
        }
    /* Phase 0: drop only the blocks in the evicted segment and unlink them from the hash table. */
    uint32_t dropped = 0;
    memset(m->hash_seen, 0, (HV_BLOCK_HASH / 32) * sizeof *m->hash_seen);
    uint32_t first_c = m->seg_chunk_head[seg], last_c = m->seg_chunk_tail[seg];
    for (uint32_t c = first_c; c != ~0u; c = m->chunk_next[c]) {
        uint32_t len = m->chunk_len[c];
        HvBlock *arr = &m->blocks[(size_t)c * m->block_chunk];
        for (uint32_t i = 0; i < len; i++) {
            HvBlock *b = &arr[i];
            if (i + 8 < len) { /* buckets are random: start the miss 8 blocks ahead */
                const HvBlock *nb = &arr[i + 8];
                __builtin_prefetch(&m->hash[hv_block_hash(nb->va, nb->pa, nb->flags)], 1);
            }
            uint32_t h = hv_block_hash(b->va, b->pa, b->flags);
            if (!((m->hash_seen[h >> 5] >> (h & 31)) & 1u)) {
                m->hash_seen[h >> 5] |= 1u << (h & 31);
                HvBlock **pp = &m->hash[h];
                while (*pp) {
                    HvBlock *cur = *pp;
                    if (GONE(cur->code)) *pp = cur->next;
                    else pp = &cur->next;
                }
            }
        }
        dropped += len;
        m->chunk_len[c] = 0;
    }
    if (first_c != ~0u && (hv_knob[HV_K_JITRELEASE] & 2))
        for (uint32_t c = first_c;; c = m->chunk_next[c]) {
            release_mem(m, &m->blocks[(size_t)c * m->block_chunk], (size_t)m->block_chunk * sizeof *m->blocks);
            if (c == last_c) break;
        }
    if (first_c != ~0u) {
        m->chunk_next[last_c] = m->free_chunk_head;
        m->free_chunk_head = first_c;
        m->seg_chunk_head[seg] = m->seg_chunk_tail[seg] = ~0u;
    }
    m->nblocks -= (int)dropped;
    m->stats.evict_blocks += dropped;
    uint64_t t1 = mach_absolute_time();
    m->stats.evict_phase[0] += t1 - t0;
    /* The words rewritten below, for one instruction-cache pass at the end. */
    static uint32_t **words;
    static size_t nwords_cap;
    size_t nwords = 0;
    /* Phase 1: keep unconsumed free slots, drain discarded slots, free all slots owned by the evicted segment,
       and unchain surviving exits elsewhere that led into the evicted segment. */
    uint32_t nfree = 0;
    if (m->slot_take < m->nslot_free) {
        nfree = m->nslot_free - m->slot_take;
        memmove(m->slot_free, m->slot_free + m->slot_take, nfree * sizeof *m->slot_free);
    }
    for (uint32_t k = m->slot_trash_head; k;) {
        uint32_t idx = k - 1u;
        k = m->slot_xnext[idx];
        m->slot_xnext[idx] = 0;
        m->slot_free[nfree++] = idx;
    }
    m->slot_trash_head = 0;
    uint32_t *ss = m->seg_slots[seg];
    uint32_t nss = m->seg_slots_len[seg];
    /* Every slot touches ~10 arrays at a random index, and unlinking touches its list neighbours: on the phone this
       loop and the next were ~70 ms of each ~96 ms eviction, all CPUs stopped (iPad Pro M2, 2026-12-26). Start the
       misses ahead: a slot's own entries 16 slots ahead, its neighbours' 8 ahead (by then its links are in cache). */
    for (uint32_t i = 0; i < nss; i++) {
        if (i + 16 < nss) {
            uint32_t j = ss[i + 16];
            __builtin_prefetch(&m->slot_tseg[j], 1);
            __builtin_prefetch(&m->slot_tprev[j], 1);
            __builtin_prefetch(&m->slot_tnext[j], 1);
            __builtin_prefetch(&m->slot_xpa[j], 1);
            __builtin_prefetch(&m->slot_xprev[j], 1);
            __builtin_prefetch(&m->slot_xnext[j], 1);
            __builtin_prefetch(&m->slots[j], 1);
            __builtin_prefetch(&m->slot_site[j], 1);
            __builtin_prefetch(&m->slot_stub[j], 1);
            __builtin_prefetch(&m->slot_cond[j], 1);
            __builtin_prefetch(&m->slot_xa[j], 1);
        }
        if (i + 8 < nss) {
            uint32_t j = ss[i + 8];
            if (m->slot_tseg[j]) {
                uint32_t pv = m->slot_tprev[j], nx = m->slot_tnext[j];
                if (pv) __builtin_prefetch(&m->slot_tnext[pv - 1], 1);
                if (nx) __builtin_prefetch(&m->slot_tprev[nx - 1], 1);
            }
            if (m->slot_xpa[j]) {
                uint32_t pv = m->slot_xprev[j], nx = m->slot_xnext[j];
                if (pv) __builtin_prefetch(&m->slot_xnext[pv - 1], 1);
                if (nx) __builtin_prefetch(&m->slot_xprev[nx - 1], 1);
            }
        }
        uint32_t idx = ss[i];
        if (m->slot_tseg[idx]) hv_slot_tlist_unlink(m, idx);
        if (m->slot_xpa[idx]) hv_slot_xlist_unlink(m, idx);
        m->slots[idx] = 0;
        m->slot_site[idx] = 0;
        m->slot_stub[idx] = 0;
        m->slot_cond[idx] = 0;
        m->slot_xa[idx] = 0;
        m->slot_free[nfree++] = idx;
    }
    m->seg_slots_len[seg] = 0;
    /* The exits elsewhere chained into the segment: the slots tagged with it, which are exactly those on its incoming
       list (only hv_slot_tlist_insert/unlink and this loop change a tag). Walking the list waited out one cache miss
       after another, ~115K of them an eviction on the phone; scanning the tags is one pass through memory, and the
       slots it finds can be fetched ahead. */
    static uint32_t *in;
    static size_t in_cap;
    size_t nin = 0;
    {
        const uint8_t want = (uint8_t)(seg + 1u);
        const uint64_t ones = 0x0101010101010101ull, want8 = ones * want;
        uint32_t top = m->nslots < m->max_slots ? m->nslots : m->max_slots;
        const uint8_t *tag = m->slot_tseg;
        uint32_t i = 0;
        for (; i + 8 <= top; i += 8) {
            uint64_t w;
            memcpy(&w, tag + i, 8);
            uint64_t x = w ^ want8; /* a byte is 0 where the tag matches */
            if (!((x - ones) & ~x & (ones << 7))) continue;
            for (uint32_t b2 = 0; b2 < 8; b2++)
                if (tag[i + b2] == want) {
                    if (nin == in_cap) {
                        size_t cap = in_cap ? in_cap * 2 : 65536;
                        uint32_t *t = realloc(in, cap * sizeof *t);
                        if (!t) abort();
                        in = t, in_cap = cap;
                    }
                    in[nin++] = i + b2;
                }
        }
        for (; i < top; i++)
            if (tag[i] == want) {
                if (nin == in_cap) {
                    size_t cap = in_cap ? in_cap * 2 : 65536;
                    uint32_t *t = realloc(in, cap * sizeof *t);
                    if (!t) abort();
                    in = t, in_cap = cap;
                }
                in[nin++] = i;
            }
    }
    for (size_t q = 0; q < nin; q++) {
        if (q + 16 < nin) {
            uint32_t j = in[q + 16];
            __builtin_prefetch(&m->slots[j], 1);
            __builtin_prefetch(&m->slot_tnext[j], 1);
            __builtin_prefetch(&m->slot_tprev[j], 1);
            __builtin_prefetch(&m->slot_xpa[j], 1);
            __builtin_prefetch(&m->slot_site[j], 0);
            __builtin_prefetch(&m->slot_stub[j], 0);
            __builtin_prefetch(&m->slot_cond[j], 0);
        }
        if (q + 8 < nin) { /* the words rewritten: their slot entries are in cache by now */
            uint32_t j = in[q + 8];
            uint32_t *site = hv_slot_dec(m, m->slot_site[j]), *cond = hv_slot_dec(m, m->slot_cond[j]);
            if (site) __builtin_prefetch((uint8_t *)site + r->rw_diff, 1);
            if (cond) __builtin_prefetch((uint8_t *)cond + r->rw_diff, 1);
        }
        uint32_t idx = in[q];
        m->slot_tnext[idx] = 0;
        m->slot_tprev[idx] = 0;
        m->slot_tseg[idx] = 0;
        m->slots[idx] = 0;
        if (m->slot_xpa[idx]) hv_slot_xlist_unlink(m, idx);
        uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
        uint32_t *stub = hv_slot_dec(m, m->slot_stub[idx]);
        if (site && stub) {
            hv_far_free(m, site, stub, 1);
            uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff); /* back to its stub */
            if (nwords + 2 > nwords_cap) {
                size_t cap = nwords_cap ? nwords_cap * 2 : 65536;
                uint32_t **w = realloc(words, cap * sizeof *w);
                if (!w) abort();
                words = w, nwords_cap = cap;
            }
            hv_jit_write(r, site, &insn, 4);
            words[nwords++] = site;
            uint32_t *cond = hv_slot_dec(m, m->slot_cond[idx]);
            if (cond) { /* the hot part's conditional branch went to the exit's B before it was chained */
                insn = *cond;
                if (hv_branch_retarget(&insn, site - cond)) {
                    hv_jit_write(r, cond, &insn, 4);
                    words[nwords++] = cond;
                }
            }
        }
        m->stats.evict_unchained++;
    }
    m->tseg_head[seg] = 0;
    hv_hot_evicted(m, seg);
    m->nslot_free = nfree;
    m->slot_take = 0;
    uint64_t t2 = mach_absolute_time();
    m->stats.evict_phase[1] += t2 - t1;
    hv_jit_finish_words(r, words, nwords);
    m->stats.evict_phase[2] += mach_absolute_time() - t2;
    if (poison_on()) { /* HV_JIT_POISON: anything still leading into the segment faults there */
        m->gen_checks = 1;
        hv_jit_poison(r, (uint32_t *)lo, r->seg_words);
    } else release_code(m, (uint32_t *)lo, r->seg_words);
#undef GONE
    m->stats.evict_ticks += mach_absolute_time() - t0;
}

/* Ask for room: an eviction, unless something wants (or the ring needs) a full flush. */
static void request_evict(HvMachine *m) {
    int none = 0;
    __atomic_compare_exchange_n(&m->flush_pending, &none, m->jit.seg_words ? HV_FLUSH_EVICT : 1, 0, __ATOMIC_SEQ_CST,
                                __ATOMIC_SEQ_CST);
}

/* Parked: not running guest code, nor using its TLB, so other CPUs need not
   wait for it (TLBIs, a flush). It catches up with requests on the way back. */
static void park(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    __atomic_store_n(&p->tlb_live, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->active, 0, __ATOMIC_SEQ_CST);
    hv_cpu_ack_wake(cpu); /* a CPU asleep waiting for this one's acknowledgement need not wait any more */
}

static void unpark(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    /* A flush rewrites every CPU's branch caches and their salts, taking "parked"
       to mean nobody is using them. So not back while one runs: hv_cpu_process_requests
       below may reach them, and a salt read before the flush and stored after it
       brings the entries of dropped translations back to life. */
    for (;;) {
        __atomic_store_n(&p->active, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST)) break;
        __atomic_store_n(&p->active, 0, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&m->stw_mu);
        while (m->stw_active) pthread_cond_wait(&m->stw_cv, &m->stw_mu);
        pthread_mutex_unlock(&m->stw_mu);
    }
    if (__atomic_load_n(&m->kicker_resting, __ATOMIC_SEQ_CST)) hv_kicker_go(m);
    __atomic_store_n(&p->tlb_live, 1, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* the store seen before req_seq is read: see hv_cpu_sync */
    hv_cpu_process_requests(cpu); /* what came in while it was parked */
}

/* Finding a block is lock-free (blocks are only ever added, with a release
   store, until a flush, which stops every CPU); making one takes the
   translation lock. Returns NULL if translations must be dropped first
   (m->flush_pending is set: the dispatcher does that, then tries again). */
#define hash_of hv_block_hash
#define find hv_block_find
/* HV_BLOCK_DUMP=file: every 64th (HV_BLOCK_DUMP_EVERY) translated block (guest and host words) for
   bench/hvdis.py, to see what the translator makes of real code. */
static void block_dump(const HvBlock *b, const uint32_t *code) {
    static FILE *f;
    static int on = -1;
    static uint32_t count, every = 64; /* HV_BLOCK_DUMP_EVERY: the sampling */
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (on < 0) {
        const char *path = getenv("HV_BLOCK_DUMP");
        on = path && (f = fopen(path, "wb")) != NULL;
        if (getenv("HV_BLOCK_DUMP_EVERY")) every = (uint32_t)atoi(getenv("HV_BLOCK_DUMP_EVERY"));
        if (!every) every = 1;
    }
    if (!on || __atomic_add_fetch(&count, 1, __ATOMIC_RELAXED) % every) return;
    uint64_t head[3] = {b->va, b->ninsns, 0};
    const uint32_t *w = b->code;
    uint32_t n = hv_translate_last_words();
    head[2] = n;
    pthread_mutex_lock(&mu);
    fwrite(head, 8, 3, f);
    fwrite(code, 4, b->ninsns, f);
    fwrite(w, 4, n, f);
    fflush(f);
    pthread_mutex_unlock(&mu);
}

/* tr_lock when another CPU has it: out of line, so that HV_PHASES can tell the wait apart. */
__attribute__((noinline)) void hv_dispatch_lock_wait(HvMachine *m) {
    uint64_t w0 = m->stats_interval ? mach_absolute_time() : 0;
    int got = 0;
    /* Brief user-space spin before falling back to syscalls when another CPU is mid-publish. */
    for (int spin = 1; spin <= 128 && !got; spin++) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
        if ((spin & 7) == 0) got = pthread_mutex_trylock(&m->tr_mu) == 0;
    }
    for (int y = 0; y < 8 && !got; y++) {
        sched_yield();
        got = pthread_mutex_trylock(&m->tr_mu) == 0;
    }
    if (!got) pthread_mutex_lock(&m->tr_mu);
    if (m->stats_interval) {
        m->stats.tr_waits++;
        m->stats.tr_wait_ticks += mach_absolute_time() - w0;
    }
}

static inline void tr_lock(HvMachine *m) {
    if (pthread_mutex_trylock(&m->tr_mu) == 0) return;
    hv_dispatch_lock_wait(m);
}

static HvBlock *alloc_block_in_seg(HvMachine *m, uint32_t seg) {
    uint32_t c = m->seg_chunk_tail[seg];
    if (c == ~0u || m->chunk_len[c] >= m->block_chunk) {
        c = m->free_chunk_head;
        if (c == ~0u) return NULL;
        m->free_chunk_head = m->chunk_next[c];
        m->chunk_len[c] = 0;
        m->chunk_seg[c] = (uint16_t)seg;
        m->chunk_next[c] = ~0u;
        if (m->seg_chunk_head[seg] == ~0u) m->seg_chunk_head[seg] = c;
        else m->chunk_next[m->seg_chunk_tail[seg]] = c;
        m->seg_chunk_tail[seg] = c;
    }
    return &m->blocks[(size_t)c * m->block_chunk + m->chunk_len[c]++];
}

/* Make a page's writes noticed before any of its code is read: 0 in code_pages -> 1 -> 2 (settled). The mark first (no CPU
   gets a write entry from then on: write_guard), then the write entries there are. A CPU that had one may be past its
   check and yet to write, for as long as its thread is off its core, or to the end of a cluster (HV_REGIONS); so each of
   those must say it has left its block (or be parked) before the page is settled, as for a TLBI. Only then is the code
   read, so a write not in it comes later and takes the slow path. From the dispatcher only: it waits, and does this
   CPU's own requests meanwhile, so what was looked up before may be out of date. */
static void settle_code_page(HvCpu *cpu, HvRam *ram, uint64_t pg) {
    HvMachine *m = cpu->m;
    uint8_t none = 0;
    if (!__atomic_compare_exchange_n(&ram->code_pages[pg], &none, 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        if (none == 1) sched_yield(); /* another CPU is at it */
        return;
    }
    m->stats.code_protects++;
    uint64_t seq[HV_MAX_CPUS] = {0};
    int n = m->ncpus;
    for (int i = 0; i < n; i++) {
        HvCpu *c = m->cpus[i];
        /* (With the big lock the others are between blocks.) */
        if (!c || !hv_tlb_protect_code_page(c, ram, pg)) continue;
        /* It has had a write entry for the page: a store may remember that yet, whatever became of the entry (HV_GSITES). */
        if (c == cpu) hv_site_drop(c);
        else if (!m->big_lock_on) seq[i] = hv_cpu_post(c, HV_REQ_SITES | HV_REQ_KSITES);
    }
    for (int i = 0; i < n; i++)
        if (seq[i]) hv_cpu_sync(cpu, m->cpus[i], seq[i]);
    __atomic_store_n(&ram->code_pages[pg], 2, __ATOMIC_SEQ_CST);
}

#define LOOKUP_AGAIN ((HvBlock *)1)

static HvBlock *lookup(HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, const uint32_t *code, uint32_t avail) {
    HvMachine *m = cpu->m;
    if (hv_anyva(m, va, flags)) flags |= HV_BLOCK_ANYVA;
    uint32_t j = (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    __typeof__(cpu->pc_state->jc[0]) *jc = cpu->pc_state->jc;
    HvBlock *c = jc[j].va == va ? jc[j].b : NULL;
    if (c && c->pa == pa && c->flags == flags && c->ram->page_gen[c->pg] == c->gen) return c;
    uint64_t key = flags & HV_BLOCK_ANYVA ? va & HV_PAGE_OFF : va; /* the block's va */
    uint32_t h = hash_of(key, pa, flags);
    HvRam *ram = hv_ram_lookup(m, pa);
    uint64_t pg = (pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint32_t gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    HvBlock *b = find(m, h, key, pa, flags, gen);
    if (b) {
        jc[j].va = va, jc[j].b = b;
        return b;
    }

    return hv_dispatch_make(cpu, va, pa, flags, code, avail, ram, pg, gen, h, key, j);
}

/* lookup's block not made yet: make it (settling its page first), place it and publish it. Out of line, so that
   HV_PHASES tells the work around translating apart from the dispatcher's own. */
__attribute__((noinline)) HvBlock *hv_dispatch_make(HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, const uint32_t *code, uint32_t avail, HvRam *ram, uint64_t pg,
                          uint32_t gen, uint32_t h, uint64_t key, uint32_t j) {
    HvMachine *m = cpu->m;
    __typeof__(cpu->pc_state->jc[0]) *jc = cpu->pc_state->jc;
    HvBlock *b;
    int failed = 0;
    uint32_t quiet = ~0u; /* HV_ACK_QUIET: from here to the end, va's mapping is not used (see hv_cpu_quiet) */
    if (m->flush_pending) goto flush_unlocked;
    if (__atomic_load_n(&ram->code_pages[pg], __ATOMIC_ACQUIRE) != 2) {
        hv_sync_src = 1;
        settle_code_page(cpu, ram, pg);
        hv_sync_src = 0;
        return LOOKUP_AGAIN;
    }
    /* Translating (and placing, and waiting for the lock to publish) may take long: the host may have to bring the page's
       code or the JIT region's back first. No CPU need wait for this one meanwhile; if one did not, va's mapping may have
       changed, and the block, made for pa, is looked up again. */
    quiet = hv_cpu_quiet(cpu);
    /* Translate without the lock, into this thread's buffer... */
    HvBlock nb = {.va = key, .pa = pa, .flags = flags, .gen = gen, .ram = ram, .pg = pg, .maker = cpu->index + 1, .jit_gen = __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)};
    uint64_t t0 = m->stats_interval ? mach_absolute_time() : 0;
    uint8_t phase0 = cpu->pc_state ? cpu->pc_state->phase : 0;
    if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_TRANSLATE, __ATOMIC_RELAXED);
    failed = hv_translate_emit(m, &nb, code, avail) != 0;
    if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, phase0, __ATOMIC_RELAXED);
    if (failed) goto flush_unlocked;
    if (m->stats_interval) {
        m->stats.translate_ticks += mach_absolute_time() - t0;
        m->stats.translated_insns += nb.ninsns;
    }
    /* ...and place it in the region (space is reserved atomically, so no lock either)... */
    size_t used0 = m->jit.used;
    if (hv_translate_place(m, &nb) != 0) { /* JIT region full: make room */
        hv_translate_discard_slots(m);
        pthread_mutex_lock(&m->tr_mu);
        if (!m->jit.seg_words) m->stats.flush_full++;
        goto evict;
    }
    if (m->gen_checks && nb.jit_gen != __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST))
        fprintf(stderr, "hengevm: cpu %u translated across a flush: gen %u to %u, placed at rx+%llx, used %llx, active %d\n", cpu->index, nb.jit_gen, m->jit_gen, (unsigned long long)(nb.code - m->jit.base) * 4, (unsigned long long)m->jit.used * 4, cpu->pc_state->active);
    block_dump(&nb, code);
    /* ...then take the lock only to publish it. */
    tr_lock(m);
    b = find(m, h, key, pa, flags, gen); /* another CPU may have just made it: ours is dropped (its space stays used until its segment is taken back) */
    if (b) {
        hv_translate_discard_slots(m);
        pthread_mutex_unlock(&m->tr_mu);
        jc[j].va = va, jc[j].b = b;
        return hv_cpu_loud(cpu, quiet) ? LOOKUP_AGAIN : b;
    }
    if (m->flush_pending) {
        hv_translate_discard_slots(m);
        goto flush;
    }
    uint32_t seg = hv_translate_placed_seg();
    uint32_t tc = m->seg_chunk_tail[seg];
    if ((tc == ~0u || m->chunk_len[tc] >= m->block_chunk) && m->free_chunk_head == ~0u) {
        if (!m->jit.seg_words) m->stats.flush_full++;
        hv_translate_discard_slots(m);
        goto evict;
    }
    if (hv_translate_commit_slots(m) != 0) {
        hv_translate_discard_slots(m);
        goto evict;
    }
    b = alloc_block_in_seg(m, seg);
    *b = nb;
    m->stats.translations++;
    if (flags & HV_BLOCK_PLAIN) m->stats.plain_blocks++;
    if (m->stats_interval) {
        m->stats.translated_words += m->jit.used - used0;
        uint32_t hv = (uint32_t)(((va >> 2) ^ flags) * 0x9e3779b97f4a7c15ull >> 40);
        uint32_t hp = (uint32_t)((((va >> 2) ^ flags) * 0x9e3779b97f4a7c15ull ^ pa * 0xc2b2ae3d27d4eb4full) >> 40);
        if (seen_va[hv >> 6] >> (hv & 63) & 1) m->stats.retrans_va++;
        if (seen_vapa[hp >> 6] >> (hp & 63) & 1) m->stats.retrans_vapa++;
        uint32_t hq = (uint32_t)(((pa >> 2) ^ (uint64_t)flags << 50 ^ (uint64_t)gen * 0xc2b2ae3d27d4eb4full) * 0x9e3779b97f4a7c15ull >> 40);
        int again_pa = seen_pa[hq >> 6] >> (hq & 63) & 1, again_va = seen_va[hv >> 6] >> (hv & 63) & 1;
        int reg = (va >> 55) & 1 ? 0 : va - 0x180000000ull < 0x180000000ull ? 1 : 2; /* kernel, shared region, elsewhere */
        if (again_pa) m->stats.retrans_pa++;
        m->stats.tr_region[reg][0]++;
        int why = why_translated(b, code);
        if (why >= 0) m->stats.tr_why[reg][why]++;
        if (again_pa && !again_va) m->stats.tr_region[reg][1]++; /* the same physical code, at another address */
        if (again_va && !again_pa) m->stats.tr_region[reg][2]++; /* the same address, other physical code */
        seen_pa[hq >> 6] |= 1ull << (hq & 63);
        seen_va[hv >> 6] |= 1ull << (hv & 63);
        seen_vapa[hp >> 6] |= 1ull << (hp & 63);
    }
    m->nblocks++;
    if (m->hot) hv_hot_placed(m, b);
    b->next = m->hash[h];
    __atomic_store_n(&m->hash[h], b, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&m->tr_mu);
    return hv_cpu_loud(cpu, quiet) ? LOOKUP_AGAIN : b;
evict:
    request_evict(m);
    goto flush;
flush_unlocked:
    pthread_mutex_lock(&m->tr_mu);
    if (failed) __atomic_store_n(&m->flush_pending, 1, __ATOMIC_SEQ_CST);
flush:
    pthread_mutex_unlock(&m->tr_mu);
    hv_machine_kick_all(m);
    hv_cpu_loud(cpu, quiet);
    return NULL;
}

/* WFE. xnu's spin loops arm the exclusive monitor on the lock word (LDAXR)
   and wait for it to change; leaving for the dispatcher every time made a
   waiting CPU spin through it (a hundred thousand times a second). Wait here
   instead: the host core sleeps in its own WFE on the host copy of the word,
   which wakes when another core writes it (or at the event stream, about every
   microsecond). A request for this CPU (an interrupt, a TLBI) ends the wait, and
   so does a short timeout, so its timer and devices are seen to. Without a
   monitor to watch it leaves at once, as before. HV_WFE_SPIN: always that. */
static uint32_t wfe(HvCpu *cpu) {
    static int spin = -1;
    if (spin < 0) spin = getenv("HV_WFE_SPIN") != NULL;
    uint64_t va = cpu->excl_addr;
    uint32_t size = cpu->excl_size;
    const HvTlbHalf *e = &cpu->tlb_r[hv_tlb_code((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, cpu->el))];
    uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    if (spin || va == ~0ull || (size != 1 && size != 2 && size != 4 && size != 8) || (va & (size - 1)) ||
        e->tag == HV_TLB_INVALID || e->tag + HV_TLB_ADJ != page) {
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED); /* let another CPU run: the dispatcher's way */
        return 0;
    }
    const void *host = (const void *)(uintptr_t)(va + (uint64_t)e->addend);
    uint64_t want = cpu->excl_val[0] & (size == 8 ? ~0ull : (1ull << (8 * size)) - 1);
    /* The host's WFE wakes at its event stream (about every microsecond on the
       Mac); if it does not come back that soon (no event stream), spin instead. */
    static int sleep_ok = -1;
    if (sleep_ok < 0) {
        __asm__ volatile("sevl; wfe" ::: "memory"); /* clear the event register */
        uint64_t t0 = mach_absolute_time();
        __asm__ volatile("wfe" ::: "memory");
        sleep_ok = mach_absolute_time() - t0 < 24 * 20;
    }
    uint64_t deadline = mach_absolute_time() + 24 * 50; /* 50 us at 24 MHz */
    if (cpu->m->stats_interval) cpu->m->stats.wfe_waits++;
    for (;;) {
        uint64_t v;
        switch (size) { /* LDAXR arms the host monitor too, so the WFE below wakes on a write */
        case 1: { uint32_t w; __asm__ volatile("ldaxrb %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        case 2: { uint32_t w; __asm__ volatile("ldaxrh %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        case 4: { uint32_t w; __asm__ volatile("ldaxr %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        default: __asm__ volatile("ldaxr %0, [%1]" : "=r"(v) : "r"(host) : "memory"); break;
        }
        if (v != want || __atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED)) break;
        if (mach_absolute_time() >= deadline) {
            __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
            break;
        }
        if (sleep_ok) __asm__ volatile("wfe" ::: "memory");
        else __asm__ volatile("yield" ::: "memory");
    }
    __asm__ volatile("clrex" ::: "memory");
    return 0;
}

/* Blocks call this through hv_helper_entry. Returns 1 to leave the block. */
uint64_t hv_reg_hist[65536]; /* --stats: MRS/MSR/SYS by op0:op1:CRn:CRm:op2; reads low, writes high 32 bits */

/* Could this TLBI (just done) change the mapping of pc's page? A page or range
   containing it, anything wider than one address space, or one address space's
   all when pc is a user address. */
static int tlbi_may_hit(HvCpu *cpu, uint32_t insn, uint64_t pc) {
    uint32_t op1 = (insn >> 16) & 7, crm = (insn >> 8) & 0xf, op2 = (insn >> 5) & 7;
    int rt = insn & 0x1f;
    uint64_t xt = rt == 31 ? 0 : cpu->x[rt];
    uint64_t page = pc & 0x00ffffffffffc000ull;
    if (op1 != 0) return 1;
    if ((crm == 1 || crm == 3 || crm == 7) && (op2 & 1)) { /* one page */
        uint64_t va = (uint64_t)((int64_t)((xt & 0xfffffffffffull) << 20) >> 8);
        return (va & 0x00ffffffffffc000ull) == page;
    }
    if ((crm == 2 || crm == 5 || crm == 6) && (op2 & 1)) { /* a range */
        uint32_t tg = (xt >> 46) & 3;
        int shift = tg == 1 ? 12 : tg == 2 ? 14 : tg == 3 ? 16 : 0;
        if (!shift) return 1;
        uint64_t pages = (((xt >> 39) & 31) + 1) << (5 * ((xt >> 44) & 3) + 1);
        uint64_t va = (uint64_t)((int64_t)((xt & 0x1fffffffffull) << (64 - 37)) >> (64 - 37 - shift)) & 0x00ffffffffffffffull;
        uint64_t len = pages << shift;
        return page + (1ull << HV_TLB_PAGE_BITS) > va && page < va + len;
    }
    if ((crm == 1 || crm == 3 || crm == 7) && op2 == 2) return !((pc >> 55) & 1); /* ASIDE1: user pages */
    return 1; /* VMALLE1 and the rest */
}

static uint32_t helper(HvCpu *cpu, const HvHelperInfo *info_in);

uint32_t hv_helper(HvCpu *cpu, const HvHelperInfo *info_in) {
    HvPerCpu *pcs = cpu->pc_state;
    if (pcs) __atomic_store_n(&pcs->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED);
    uint32_t r = helper(cpu, info_in);
    if (pcs) __atomic_store_n(&pcs->phase, HV_PHASE_RUN, __ATOMIC_RELAXED);
    /* An exception just taken (an abort, an undefined instruction, a trap): its
       vector's block, as after an SVC. */
    if (r && cpu->exit_reason == HV_EXIT_EXCEPTION) {
        void *code = hv_fast_resume(cpu);
        if (code) {
            cpu->helper_ret = (uint64_t)(uintptr_t)code;
            return 0;
        }
    }
    return r;
}

static uint32_t helper(HvCpu *cpu, const HvHelperInfo *info_in) {
    HvHelperInfo info_copy = *info_in;
    if (info_copy.op & HV_OP_ANYVA) info_copy.pc += cpu->page_va;
    info_copy.op &= HV_OP_MASK; /* the rest: hv_helper_thunk's refill flags, HV_OP_LIGHT and HV_OP_ANYVA */
    const HvHelperInfo *info = &info_copy;
    if (info->op < 12 && cpu->m->stats_interval) cpu->pc_state->hot.helper[info->op]++;
    if (cpu->m->stats_interval && (info->op == HV_OP_MRS || info->op == HV_OP_MSR || info->op == HV_OP_SYS))
        hv_reg_hist[(info->insn >> 5) & 0xffff] += info->op == HV_OP_MRS ? 1 : 1ull << 32;
    switch (info->op) {
    case HV_OP_MEM:
        cpu->m->stat_slow_mem++;
        if (cpu->m->stats_interval) { /* --stats: which kinds of access take the slow path */
            HvMemOp op;
            if (hv_mem_decode(info->insn, &op) == 0 && op.kind < 12) cpu->m->stats.slow_kind[op.kind]++;
        }
        return hv_mem_emulate(cpu, info->insn, info->pc);
    case HV_OP_MRS:
        return hv_sysreg_mrs(cpu, info->insn, info->pc);
    case HV_OP_MSR:
        return hv_sysreg_msr(cpu, info->insn, info->pc);
    case HV_OP_SYS: {
        if ((info->insn & 0xfffff0ffu) == 0xd503309fu) { /* DSB (HV_TLBI_DEFER: translated DSBs come here while a wait is due) */
            if (cpu->m->stats_interval && cpu->tlbi_pend) cpu->m->stats.tlbi_drains_dsb++;
            uint64_t acked0 = cpu->pc_state ? cpu->pc_state->ack_seq : 0;
            hv_tlbi_drain(cpu);
            /* Requests done while it waited (another CPU's TLBI, maybe of this page) were acknowledged on the understanding that
               the block is left, as after a TLBI's own wait (below). */
            if (cpu->pc_state && cpu->pc_state->ack_seq != acked0) {
                cpu->pc = info->pc + 4;
                return 1;
            }
            return 0;
        }
        uint64_t acked = cpu->pc_state ? cpu->pc_state->ack_seq : 0;
        uint32_t r = hv_sysreg_sys(cpu, info->insn, info->pc);
        /* Or another CPU's TLBI, done here while this one waited, was of this page: it took that for leaving the block. */
        if (!r && ((info->insn >> 12) & 0xf) == 8 && ((cpu->pc_state && cpu->pc_state->ack_seq != acked) || tlbi_may_hit(cpu, info->insn, info->pc))) {
            cpu->pc = info->pc + 4; /* the block carries on otherwise: leave, to fetch the rest anew */
            return 1;
        }
        return r;
    }
    case HV_OP_EXCEPTION: {
        return hv_exception_insn(cpu, info->insn, info->pc); /* SVC: see hv_helper */
    }
    case HV_OP_COMPAT:
        cpu->x[8] = (cpu->nzcv & (1u << 30)) == 0;
        if (cpu->m->compat_apply) cpu->m->compat_apply(cpu);
        return 0;
    case HV_OP_ERET: {
        hv_eret(cpu);
        void *code = hv_fast_resume(cpu);
        if (code) {
            cpu->helper_ret = (uint64_t)(uintptr_t)code;
            return 0;
        }
        return 1;
    }
    case HV_OP_FPTRAP:
        hv_raise_sync(cpu, HV_EC_FP_ACCESS, 1u << 24 | 0xeu << 20, 0, info->pc);
        return 1;
    case HV_OP_CLREX:
        cpu->excl_addr = ~0ull;
        return 0;
    case HV_OP_WFI:
        cpu->pc = info->pc + 4;
        cpu->exit_reason = HV_EXIT_WFI;
        return 1;
    case HV_OP_WFE:
        return wfe(cpu);
    case HV_OP_UNDEF:
    default:
        hv_raise_undef(cpu, info->pc);
        return 1;
    }
}

/* Debugging: EL0 is running a block translated from kernel code. Which block, and how did we get here? */
void hv_debug_el0_in_kernel(HvCpu *cpu, const char *what) {
    {
        {
            HvMachine *m = cpu->m;
            uint32_t *host = (uint32_t *)(uintptr_t)cpu->helper_ret; /* the block's blr into hv_helper_entry */
            HvBlock *b = hv_block_at(m, host);
            int lo = b ? (int)(b - m->blocks) : 0;
            fprintf(stderr, "hengevm: el0 runs kernel code: block %llx flags %u (index %d of %d), flushes %llu, last stub %llx, "
                            "miss site %llx\n  recent:", b ? (unsigned long long)b->va : 0ull, b ? b->flags : 0, lo, m->nblocks,
                    (unsigned long long)m->stats.block_flushes, (unsigned long long)cpu->last_stub,
                    (unsigned long long)cpu->miss_site);
            for (int k = 15; k >= 0; k--) fprintf(stderr, " %llx", (unsigned long long)cpu->pc_state->recent[(cpu->pc_state->nrecent - 1 - k) & 15]);
            fprintf(stderr, "\n  (%s) el changes, oldest first:\n", what);
            for (int k = 15; k >= 0; k--) {
                uint32_t i = (cpu->pc_state->hot.nelchg - 1 - k) & 15;
                if (cpu->pc_state->hot.elchg[i].kind == 9)
                    fprintf(stderr, "    eret at %llx from el%u to %llx spsr %llx\n", (unsigned long long)cpu->pc_state->hot.elchg[i].from,
                            cpu->pc_state->hot.elchg[i].el, (unsigned long long)cpu->pc_state->hot.elchg[i].to, (unsigned long long)cpu->pc_state->hot.elchg[i].spsr);
                else
                    fprintf(stderr, "    exception type %u esr %llx from el%u pc %llx (spsr %llx)\n", cpu->pc_state->hot.elchg[i].kind,
                            (unsigned long long)cpu->pc_state->hot.elchg[i].to, cpu->pc_state->hot.elchg[i].el,
                            (unsigned long long)cpu->pc_state->hot.elchg[i].from, (unsigned long long)cpu->pc_state->hot.elchg[i].spsr);
            }
        }
    }
}

/* --stats: how a WFI ended (HvStats.wfi_end), how long it waited and how soon after its wakeup or timer it went on. */
static void count_wait(HvCpu *cpu, int end, uint64_t t0, uint64_t due) {
    HvPerCpu *p = cpu->pc_state;
    if (!cpu->m->stats_interval) return;
    static const uint16_t len_us[7] = {5, 10, 20, 50, 100, 300, 1000}, lat_us[5] = {2, 5, 10, 20, 50};
    uint64_t now = mach_absolute_time();
    p->hot.wfi_end[end]++;
    if (end == 5) p->hot.timer_late_ticks += now > due ? now - due : 0;
    if (end < 2 || end > 4) return;
    int k = 0;
    while (k < 7 && now - t0 >= len_us[k] * 24ull) k++;
    p->hot.wfi_len[k]++;
    uint64_t at = __atomic_load_n(&p->wake_at, __ATOMIC_RELAXED), lat = now > at ? now - at : 0;
    if (at < t0) return; /* woken before it was seen waiting */
    for (k = 0; k < 5 && lat >= lat_us[k] * 24ull;) k++;
    p->hot.wake_lat[k]++;
    p->hot.wake_lat_ticks += lat;
}

/* The devices' and timers' turn, from the dispatcher (which checks for interrupts after it): when the CPU's timer is due. */
__attribute__((noinline)) uint64_t hv_dispatch_tick(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    p->ticking = 1;
    uint64_t due = cpu->m->tick(cpu->m, cpu);
    p->ticking = 0;
    return due;
}

/* Watch wake_pending until something is posted or `until` (host ticks); 1: something was. */
static int watch_wake(HvPerCpu *p, uint64_t until) {
    static int sleep_ok = -1; /* does the host's WFE come back soon by itself? (see wfe()) */
    if (sleep_ok < 0) {
        __asm__ volatile("sevl; wfe" ::: "memory");
        uint64_t t = mach_absolute_time();
        __asm__ volatile("wfe" ::: "memory");
        sleep_ok = mach_absolute_time() - t < 24 * 20;
    }
    uint32_t v;
    for (;;) {
        __asm__ volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(&p->wake_pending) : "memory"); /* a store to it wakes the WFE */
        if (v || mach_absolute_time() >= until) break;
        if (sleep_ok) __asm__ volatile("wfe" ::: "memory");
        else __asm__ volatile("yield" ::: "memory");
    }
    __asm__ volatile("clrex" ::: "memory");
    return v != 0;
}

/* WFI: sleep until an interrupt is pending (masked or not), a device has work
   for CPU 0, or the next timer event, at most 10 ms (HV_WFI_CAP; CPU 0 polls
   the devices, so never longer for it). WFI may complete early, so the guest
   just runs again if nothing happened.

   No wakeup is lost: whoever wakes a CPU first publishes why (irq_line, a
   device's queue, halted), then posts wake_pending. Here it is cleared first
   (HV_WFI_EXACT), then all of those are looked at, and the CPU sleeps only if
   nothing was posted since. A wakeup from before the WFI, for something the CPU
   has long dealt with while it ran, then does not end it. */
static int wait_for_interrupt(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    int exact = hv_knob[HV_K_WFI_EXACT];
    if (exact) __atomic_exchange_n(&p->wake_pending, 0, __ATOMIC_SEQ_CST);
    uint64_t deadline = m->tick ? hv_dispatch_tick(cpu) : 0;
    if (exact) cpu->timer_due = deadline;
    if (p->irq_line || p->fiq_line) {
        count_wait(cpu, 0, 0, 0);
        return 0;
    }
    if (!m->tick) return -1; /* nothing could ever wake us */
    if (cpu->halted) return 0;
    uint64_t now = mach_absolute_time(), t0 = now;
    uint64_t cap = cpu->index && hv_knob[HV_K_WFI_CAP] > 0 ? (uint64_t)hv_knob[HV_K_WFI_CAP] * 24000 : 240000; /* the counter runs at 24 MHz */
    uint64_t wait_ticks = deadline ? (deadline > now ? deadline - now : 1) : cap;
    if (!exact && deadline && deadline <= now) wait_ticks = cap;
    if (wait_ticks > cap) wait_ticks = cap;
    /* Sleep until the next timer event or until a device thread has work for us. */
    hv_big_unlock(m); /* let the other CPUs run while this one sleeps */
    park(cpu);
    /* A thread on another CPU often has something for this one microseconds later
       (a pipe, a Mach message: macOS is made of these), and waking a sleeping host
       thread takes far longer than that: watch for it a little first. HV_WFI_SPIN:
       microseconds, always. HV_WFI_ADAPT: at most that many, and only while it pays:
       a wait that ended within them doubles the next watch, a longer one ends watching
       until the next short one, and no more than half of the CPUs watch at a time. */
    uint32_t adapt = hv_knob[HV_K_WFI_ADAPT] > 0 ? (uint32_t)hv_knob[HV_K_WFI_ADAPT] * 24 : 0;
    uint64_t watch = hv_knob[HV_K_WFI_SPIN] > 0 ? (uint64_t)hv_knob[HV_K_WFI_SPIN] * 24 : 0;
    int counted = 0, seen = 0;
    if (adapt && p->watch_ticks) {
        counted = __atomic_add_fetch(&m->watchers, 1, __ATOMIC_RELAXED) <= (m->ncpus + 1) / 2;
        if (!counted) __atomic_sub_fetch(&m->watchers, 1, __ATOMIC_RELAXED);
        else if (watch < p->watch_ticks) watch = p->watch_ticks;
    }
    if (watch) seen = watch_wake(p, t0 + (watch < wait_ticks ? watch : wait_ticks));
    if (counted) __atomic_sub_fetch(&m->watchers, 1, __ATOMIC_RELAXED);
    uint64_t gone = watch ? mach_absolute_time() - t0 : 0;
    int slept = 0;
    if (!seen && gone < wait_ticks) {
        uint64_t left = wait_ticks - gone;
        if (hv_knob[HV_K_WFI_FUTEX]) {
            int none = 0;
            if (__atomic_compare_exchange_n(&p->wake_pending, &none, HV_WAKE_ASLEEP, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                slept = 1;
                hv_word_wait(&p->wake_pending, HV_WAKE_ASLEEP, (uint32_t)((left + 23) / 24));
            }
        } else {
            pthread_mutex_lock(&p->wake_mu);
            __atomic_store_n(&p->cond_waiting, 1, __ATOMIC_SEQ_CST);
            if (!__atomic_load_n(&p->wake_pending, __ATOMIC_SEQ_CST)) {
                slept = 1;
                struct timespec ts = {(time_t)(left / 24000000), (long)(left % 24000000) * 1000 / 24};
                pthread_cond_timedwait_relative_np(&p->wake_cv, &p->wake_mu, &ts);
            }
            __atomic_store_n(&p->cond_waiting, 0, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&p->wake_mu);
        }
    }
    int posted = __atomic_exchange_n(&p->wake_pending, 0, __ATOMIC_SEQ_CST) == HV_WAKE_POSTED;
    uint64_t t1 = mach_absolute_time();
    if (adapt && !posted) p->watch_ticks = 0;
    else if (adapt) p->watch_ticks = t1 - t0 > adapt ? 0 : !p->watch_ticks ? (adapt < 240 ? adapt : 240) : p->watch_ticks * 2 > adapt ? adapt : p->watch_ticks * 2;
    {
        int irq = p->irq_line || p->fiq_line;
        count_wait(cpu, !posted ? (wait_ticks == cap ? 6 : 5) : slept ? (irq ? 3 : 4) : seen ? 2 : irq ? 2 : 1, t0, now + wait_ticks);
    }
    /* What exit_req asks for is done here and at the top of the dispatcher: a kick from while it slept needs no second
       round (a tick takes the device lock on CPU 0). Whoever asks after this sets it again. */
    if (exact && !m->big_lock_on) {
        __atomic_exchange_n(&cpu->exit_req, 0, __ATOMIC_SEQ_CST);
        cpu->excl_addr = ~0ull;
    }
    unpark(cpu);
    hv_big_lock(m);
    p->hot.wfi++;
    p->hot.wfi_ticks += t1 - t0;
    deadline = hv_dispatch_tick(cpu);
    if (exact) cpu->timer_due = deadline;
    return 0;
}

/* --profile: which guest blocks the sampled host PCs were in (hv_block_at). */
static void print_profile(HvMachine *m) {
    enum { SLOTS = 4096 };
    static struct { uint64_t va; uint32_t flags, n, ninsns; } top[SLOTS];
    memset(top, 0, sizeof top);
    uint32_t total = 0, outside = 0;
    static struct { const char *name; uint32_t n; } fn[64];
    static struct { uint32_t off, n; } run_off[256];
    int nfn = 0, nrun = 0;
    uint32_t head = __atomic_load_n(&m->prof_head, __ATOMIC_ACQUIRE);
    if (head - m->prof_tail > HV_PROF_RING) m->prof_tail = head - HV_PROF_RING;
    for (; m->prof_tail != head; m->prof_tail++) {
        uint32_t *pc = (uint32_t *)(uintptr_t)m->prof[m->prof_tail & (HV_PROF_RING - 1)];
        total++;
        HvBlock *b = pc >= m->jit.base && pc < m->jit.base + hv_jit_extent(&m->jit) ? hv_block_at(m, pc) : NULL;
        if (!b) {
            outside++;
            Dl_info di;
            const char *name = dladdr(pc, &di) && di.dli_sname ? di.dli_sname : "?";
            static const char *detail;
            if (!detail) detail = getenv("HV_PROF_FN") ? getenv("HV_PROF_FN") : "run";
            if (!strcmp(name, detail)) { /* per-offset detail for one function (HV_PROF_FN, default the dispatcher loop) */
                uint32_t off = (uint32_t)((uint8_t *)pc - (uint8_t *)di.dli_saddr);
                int r = 0;
                while (r < nrun && run_off[r].off != off) r++;
                if (r == nrun && nrun < 256) { run_off[nrun].off = off; run_off[nrun++].n = 0; }
                if (r < nrun) run_off[r].n++;
            }
            int k = 0;
            while (k < nfn && strcmp(fn[k].name, name)) k++;
            if (k == nfn && nfn < 64) { fn[nfn].name = name; fn[nfn++].n = 0; }
            if (k < nfn) fn[k].n++;
            continue;
        }
        uint64_t bva = b->flags & HV_BLOCK_ANYVA ? b->pa : b->va; /* one block for many VAs: by where the code is */
        uint32_t h = (uint32_t)((bva >> 2) ^ b->flags) & (SLOTS - 1);
        int probes = 0;
        while (top[h].n && (top[h].va != bva || top[h].flags != b->flags) && ++probes < 64) h = (h + 1) & (SLOTS - 1);
        if (probes == 64) continue; /* table full: the block is too cold to make the list anyway */
        top[h].va = bva;
        top[h].flags = b->flags;
        top[h].ninsns = b->ninsns;
        top[h].n++;
    }
    if (!total) return;
    fprintf(stderr, "  profile: %u samples, %.0f%% outside translated code:", total, 100.0 * outside / total);
    for (int k = 0; k < 10; k++) {
        int best = -1;
        for (int i = 0; i < nfn; i++)
            if (fn[i].n && (best < 0 || fn[i].n > fn[best].n)) best = i;
        if (best < 0) break;
        fprintf(stderr, " %s %.1f%%", fn[best].name, 100.0 * fn[best].n / total);
        fn[best].n = 0;
    }
    fprintf(stderr, "\n  %s+:", getenv("HV_PROF_FN") ? getenv("HV_PROF_FN") : "run");
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (int i = 0; i < nrun; i++)
            if (run_off[i].n && (best < 0 || run_off[i].n > run_off[best].n)) best = i;
        if (best < 0) break;
        fprintf(stderr, " %#x:%.1f%%", run_off[best].off, 100.0 * run_off[best].n / total);
        run_off[best].n = 0;
    }
    fprintf(stderr, "\n");
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (int i = 0; i < SLOTS; i++)
            if (top[i].n && (best < 0 || top[i].n > top[best].n)) best = i;
        if (best < 0 || top[best].n * 200 < total) break;
        fprintf(stderr, "    %5.1f%%  %llx el%u (%u insns)\n", 100.0 * top[best].n / total,
                (unsigned long long)top[best].va, top[best].flags & HV_BLOCK_EL1, top[best].ninsns);
        top[best].n = 0;
    }
}

static void print_stats(HvCpu *cpu, int force) {
    static uint64_t last_t, start_t;
    /* This uses floating point, and the host FP registers hold the guest's state. */
    hv_fp_leave(cpu);
    uint64_t zero = 0;
    __asm__ volatile("msr fpcr, %0" ::"r"(zero));
    static HvStats last;
    HvMachine *m = cpu->m;
    uint64_t now = mach_absolute_time();
    if (!start_t) start_t = last_t = now;
    if (!force && now - last_t < (uint64_t)m->stats_interval * 24000000ull) {
        hv_fp_enter(cpu);
        return;
    }
    double dt = (double)(now - last_t) / 24e6;
    HvStats *s = &m->stats;
    hv_stats_collect(m); /* the counters each CPU keeps to itself (HvPerCpu.blocks, .hot) */
#define RATE(f) ((double)(s->f - last.f) / dt)
    fprintf(stderr,
            "stats %5.0fs: blocks %.2fM/s, translated %.0f/s (again: va %.0f%% va+pa %.0f%% pa %.0f%%; %.0f%% of time, %.1f insns, %.1fx), slow mem %.0fK/s, mrs %.0fK/s msr %.0fK/s sys %.0fK/s, "
            "exc %.0f/s irq %.0f/s, tlb flush %.0f/s, fetch walks %.0fK/s, wfi %.0f/s (%.0f%% idle), flushes %.0f/s (smc %.0f ic %.0f full %.0f), blocks held %d (%.0f MB, %llu full flushes, %llu evictions: %.0f ms (blocks %.0f, exits %.0f, icache %.0f), %.0fK blocks dropped, %.0fK exits unchained), chained %.0f/s (%.0f/s to the next block, %.0f/s out of reach) ijc fills %.0fK/s resets %.0f/s, el%u pc %llx\n",
            (double)(now - start_t) / 24e6, RATE(blocks) / 1e6, RATE(translations), 100.0 * RATE(retrans_va) / (RATE(translations) + 1e-9), 100.0 * RATE(retrans_vapa) / (RATE(translations) + 1e-9), 100.0 * RATE(retrans_pa) / (RATE(translations) + 1e-9), 100.0 * (double)(s->translate_ticks - last.translate_ticks) / (double)(now - last_t), RATE(translated_insns) / (RATE(translations) + 1e-9), RATE(translated_words) / (RATE(translated_insns) + 1e-9), RATE(helper[HV_OP_MEM]) / 1e3,
            RATE(helper[HV_OP_MRS]) / 1e3, RATE(helper[HV_OP_MSR]) / 1e3, RATE(helper[HV_OP_SYS]) / 1e3,
            RATE(exceptions), RATE(interrupts), RATE(tlb_flushes), RATE(fetch_walks) / 1e3, RATE(wfi),
            100.0 * (double)(s->wfi_ticks - last.wfi_ticks) / (double)(now - last_t), RATE(block_flushes), RATE(flush_smc),
            RATE(flush_ic), RATE(flush_full), m->nblocks, (double)hv_jit_extent(&m->jit) * 4 / (1 << 20), (unsigned long long)s->flush_full,
            (unsigned long long)s->evictions, (double)s->evict_ticks / 24e3, (double)s->evict_phase[0] / 24e3, (double)s->evict_phase[1] / 24e3, (double)s->evict_phase[2] / 24e3, (double)s->evict_blocks / 1e3, (double)s->evict_unchained / 1e3, RATE(chained), RATE(chained_next), RATE(chained_far), RATE(ijc_fills) / 1e3, RATE(ijc_resets), cpu->el,
            (unsigned long long)cpu->pc);
    if (hv_knob[HV_K_JITRELEASE] || s->released_mb || s->release_refused_mb)
        fprintf(stderr, "stats: HV_JIT_RELEASE=%d: dead code and records given back to the OS so far: %llu MB zeroed, %llu MB marked reusable (MADV_ZERO refused), %llu MB refused; %.1f ms in all, %.2f ms an eviction\n",
                hv_knob[HV_K_JITRELEASE], (unsigned long long)s->released_mb, (unsigned long long)s->release_reusable_mb, (unsigned long long)s->release_refused_mb, (double)s->release_ticks / 24e3,
                s->evictions ? (double)s->release_ticks / 24e3 / (double)s->evictions : 0.0);
    {
        double tot = 0;
        for (int k = 0; k < 6; k++) tot += RATE(why[k]);
        /* How much of the interval the CPU thread actually ran: below 100% means the host took it away. */
        static double last_busy;
        thread_basic_info_data_t ti;
        mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
        mach_port_t self = mach_thread_self();
        if (thread_info(self, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS) {
            double busy = ti.user_time.seconds + ti.user_time.microseconds / 1e6 + ti.system_time.seconds +
                          ti.system_time.microseconds / 1e6;
            fprintf(stderr, "  cpu thread ran %.0f%% of the interval\n", 100 * (busy - last_busy) / dt);
            if (m->ncpus > 1) {
                fprintf(stderr, "  cpus:");
                for (int i = 0; i < m->ncpus; i++)
                    if (m->cpus[i])
                        fprintf(stderr, " [%d] %s el%u pc %llx", i, m->cpus[i]->off ? "off" : "on", m->cpus[i]->el,
                                (unsigned long long)m->cpus[i]->pc);
                fprintf(stderr, "\n");
            }
            last_busy = busy;
        }
        mach_port_deallocate(mach_task_self(), self);
        fprintf(stderr, "  whole-TLB flushes/s: TLBI all here %.0f, TLBI all shared %.0f, SCTLR %.0f, TTBR1 %.0f, TCR %.0f, MAIR %.0f, range of all %.0f, requests overflowed %.0f\n",
                RATE(flush_why[0]), RATE(flush_why[1]), RATE(flush_why[2]), RATE(flush_why[3]), RATE(flush_why[4]), RATE(flush_why[5]),
                RATE(flush_why[6]), RATE(flush_why[7]));
        fprintf(stderr, "  TLBI all here/s by time since a TTBR0 change: <2us %.0f, <20us %.0f, <200us %.0f, later %.0f; left out %.0f (%.0f of them late); at",
                RATE(flush_after_switch[0]), RATE(flush_after_switch[1]), RATE(flush_after_switch[2]), RATE(flush_after_switch[3]), RATE(flush_skipped),
                RATE(flush_skipped_late));
        for (int i = 0; i < 8 && s->flush_pc[i].pc; i++) fprintf(stderr, " %llx x%llu", (unsigned long long)s->flush_pc[i].pc, (unsigned long long)s->flush_pc[i].n);
        fprintf(stderr, "\n");
        if (s->flush_checked)
            fprintf(stderr, "  switch-flush checks/s: %.0f, entries walked %.0f, found out of date %.0f (flushed), access flag only %.0f\n",
                    RATE(flush_checked), RATE(flush_check_entries), RATE(flush_check_bad), RATE(flush_check_af));
        fprintf(stderr, "  cache drops/s: full %.0f, ASID %.0f, user VA %.0f, kernel VA %.0f, code %.0f (whole user half %.0f, filter full %.0f, big user range %.0f)\n", RATE(reset_why[0]),
                RATE(reset_why[1]), RATE(reset_why[2]), RATE(reset_why[3]), RATE(reset_why[4]), RATE(reset_why[5]), RATE(reset_why[6]), RATE(reset_why[7]));
        if (m->stats_deep) { /* block hash health: chain lengths and how much of it is stale (walks every block: deep only) */
            uint64_t used = 0, stale = 0, maxlen = 0, sumsq = 0;
            uint32_t worst = 0;
            for (uint32_t h = 0; h < HV_BLOCK_HASH; h++) {
                uint64_t len = 0;
                for (HvBlock *b = m->hash[h]; b; b = b->next) {
                    len++;
                    if (b->ram->page_gen[b->pg] != b->gen) stale++;
                }
                if (len) used++;
                sumsq += len * len;
                if (len > maxlen) maxlen = len, worst = h;
            }
            fprintf(stderr, "  block hash: %llu buckets used, %llu stale blocks, max chain %llu, mean walk %.1f\n",
                    (unsigned long long)used, (unsigned long long)stale, (unsigned long long)maxlen,
                    m->nblocks ? (double)sumsq / m->nblocks : 0.0);
            int k = 0;
            for (HvBlock *b = m->hash[worst]; b && k < 6; b = b->next, k++)
                fprintf(stderr, "    worst: va %llx pa %llx flags %x gen %u/%u\n", (unsigned long long)b->va,
                        (unsigned long long)b->pa, b->flags, b->gen, b->ram->page_gen[b->pg]);
        }
        {
            double tw = RATE(words_inline) + RATE(words_ool) + RATE(words_pool) + 1e-9;
            fprintf(stderr, "  code words: inline %.0f%% out of line %.0f%% literals %.0f%%\n", 100 * RATE(words_inline) / tw,
                    100 * RATE(words_ool) / tw, 100 * RATE(words_pool) / tw);
        }
        fprintf(stderr, "  new code pages %.0f/s; waits: tlbi acks %.0f/s %.1f%%, device lock %.0f/s %.1f%%, translation lock %.0f/s %.1f%% (of one CPU)\n",
                RATE(code_protects), RATE(syncs), RATE(sync_ticks) / 240000.0, RATE(dev_waits), RATE(dev_wait_ticks) / 240000.0,
                RATE(tr_waits), RATE(tr_wait_ticks) / 240000.0);
        {
            double l = RATE(syncs) + 1e-9;
            fprintf(stderr, "  tlbi ack waits by length/s: <10us %.0f (%.1f%%), <100us %.0f (%.1f%%), <1ms %.0f (%.1f%%), longer %.0f (%.1f%%); "
                            "by why: a TLBI %.0f (%.1f%%), a page becoming code %.0f (%.1f%%); given up for a quiet CPU (HV_ACK_QUIET) %.0f, lookups again %.0f\n",
                    RATE(sync_len[0]), RATE(sync_len_ticks[0]) / 240000.0, RATE(sync_len[1]), RATE(sync_len_ticks[1]) / 240000.0,
                    RATE(sync_len[2]), RATE(sync_len_ticks[2]) / 240000.0, RATE(sync_len[3]), RATE(sync_len_ticks[3]) / 240000.0,
                    RATE(sync_src[0]), RATE(sync_src_ticks[0]) / 240000.0, RATE(sync_src[1]), RATE(sync_src_ticks[1]) / 240000.0,
                    RATE(sync_quiet), RATE(quiet_again));
            for (int k = 0; k < 2; k++)
                fprintf(stderr, "  at %s the CPU waited for was/s: running %.1f, translating %.1f, in a helper %.1f, waiting for acks %.1f, at the flush barrier %.1f, "
                                "ticking %.1f; stopped in guest code %.1f, stopped elsewhere %.1f\n", k ? "1 ms" : "100 us",
                        RATE(sync_look[k][0]), RATE(sync_look[k][1]), RATE(sync_look[k][2]), RATE(sync_look[k][3]), RATE(sync_look[k][4]),
                        RATE(sync_look[k][5]), RATE(sync_look[k][6]), RATE(sync_look[k][7]));
            (void)l;
        }
        fprintf(stderr, "  translated/s by VA (same physical code seen at another VA; same VA, other code): kernel %.0f (%.0f; %.0f), shared region %.0f (%.0f; %.0f), other user %.0f (%.0f; %.0f)\n",
                RATE(tr_region[0][0]), RATE(tr_region[0][1]), RATE(tr_region[0][2]), RATE(tr_region[1][0]), RATE(tr_region[1][1]), RATE(tr_region[1][2]),
                RATE(tr_region[2][0]), RATE(tr_region[2][1]), RATE(tr_region[2][2]));
        if (seen_ever[0])
            for (int r = 0; r < 3; r++)
                fprintf(stderr, "  why translated/s, %s: evicted before %.0f, page changed %.0f, other flags %.0f, same code at another PA %.0f, at another VA %.0f, new %.0f\n",
                        r == 0 ? "kernel" : r == 1 ? "shared region" : "other user", RATE(tr_why[r][0]), RATE(tr_why[r][1]), RATE(tr_why[r][2]), RATE(tr_why[r][3]), RATE(tr_why[r][4]), RATE(tr_why[r][5]));
        fprintf(stderr, "  light lookups failed/s: odd %.0f, filters full %.0f, no mapping %.0f, no block yet %.0f; walked %.0fK/s\n",
                RATE(light_fail[0]), RATE(light_fail[1]), RATE(light_fail[2]), RATE(light_fail[3]), RATE(light_walks) / 1e3);
        fprintf(stderr, "  big user-range TLBIs/s: %.0f TLB only in the range, %.0f with no cached targets to drop; big kernel ranges %.0f\n",
                RATE(tlb_range_flushes), RATE(range_spared), RATE(kernel_ranges));
        fprintf(stderr, "  whole branch-cache drops/s: user half %.0f, kernel half %.0f, a process's by TLBI ASID %.0f, by a range of 64 MB+ %.0f\n",
                RATE(ijc_reset_kind[0]), RATE(ijc_reset_kind[1]), RATE(ijc_reset_kind[2]), RATE(ijc_reset_kind[3]));
        fprintf(stderr, "  code changes/s: no cached target into the page %.0f, that VA page's targets dropped %.0f, all dropped %.0f\n",
                RATE(code_ijc[0]), RATE(code_ijc[1]), RATE(code_ijc[2]));
        fprintf(stderr, "  TLBIs left to other CPUs/s: raced %.0f, every address space's cached targets %.0f, big range %.0f, ASID or all %.0f\n",
                RATE(posted_kind[0]), RATE(posted_kind[3]), RATE(posted_kind[1]), RATE(posted_kind[2]));
        fprintf(stderr, "  a page's TLBI for another CPU/s: it had to leave its block first %.0f, it did not %.0f\n", RATE(tlbi_acks), RATE(tlbi_free));
        fprintf(stderr, "  remote drop races/s: walking %.0f, filling %.0f, during %.0f; walks of other pages let through %.0f\n", RATE(race_kind[0]), RATE(race_kind[1]), RATE(race_kind[2]),
                RATE(race_other_page));
        {
            static const char *kn[16] = {"copy", "pcrel", "branch", "branch-reg", "eret", "literal", "memory", "prefetch",
                                         "exception", "sysreg", "sys", "barrier", "wait", "pac", "undef", "?"};
            uint64_t ti = 0, tw = 0;
            for (int k = 0; k < 16; k++) ti += s->kind_insns[k] - last.kind_insns[k], tw += s->kind_words[k] - last.kind_words[k];
            if (ti) {
                fprintf(stderr, "  inline words per insn %.2f:", (double)tw / ti);
                for (int k = 0; k < 16; k++) {
                    uint64_t i = s->kind_insns[k] - last.kind_insns[k], w = s->kind_words[k] - last.kind_words[k];
                    if (i * 200 >= ti) fprintf(stderr, " %s %.0f%%x%.1f", kn[k], 100.0 * i / ti, (double)w / i);
                }
                fprintf(stderr, "\n");
            }
        }
        fprintf(stderr, "  user light fills: shared region %.0fK/s, elsewhere %.0fK/s\n", RATE(light_region[0]) / 1e3, RATE(light_region[1]) / 1e3);
        if (hv_knob[HV_K_SITESTAT]) {
            static uint64_t was[6];
            uint64_t n[6] = {0};
            for (int i = 0; i < m->ncpus; i++) {
                const HvCpu *c = m->cpus[i];
                if (c) n[0] += c->site_stat.misses, n[1] += c->site_stat.taken, n[2] += c->site_stat.drops, n[3] += c->site_stat.empty, n[4] += c->site_stat.switches, n[5] += c->site_checks;
            }
            double d[6];
            for (int i = 0; i < 6; i++) d[i] = (double)(n[i] - was[i]) / dt;
            fprintf(stderr, "  sites: made %u for %d entries (%u, %u of them off the stack); checks %.2fM/s, misses %.2fM/s (%.1f%%): %.2fM/s for another site having the entry, %.2fM/s dropped, %.2fM/s its own for another page; all dropped %.0f/s, %.0f/s of that at process switches\n",
                    m->hot ? (uint32_t)m->hot_stats.made : m->next_site[0] + m->next_site[1], HV_SITES, m->next_ssite[0], m->next_ssite[1], d[5] / 1e6, d[0] / 1e6, d[5] > 0 ? 100 * d[0] / d[5] : 0,
                    d[1] / 1e6, d[3] / 1e6, (d[0] - d[1] - d[3]) / 1e6, d[2], d[4]);
            memcpy(was, n, sizeof was);
        }
        if (m->hot) {
            static __typeof__(m->hot_stats) was;
            uint32_t of[2] = {0}, live = 0;
            for (uint32_t i = 0; i < HV_SITES; i++) of[i >= HV_SITES_READ] += m->site_owner[i] != 0;
            for (uint32_t i = 0; i < HV_HOT_MAX; i++) live += m->hots[i].b != NULL;
            __typeof__(m->hot_stats) h = m->hot_stats;
            double n = (double)(h.samples - was.samples) + 1e-9;
            fprintf(stderr, "  hot code: %.0f%% of %.0f samples in it, %.0f%% in other blocks, CPUs stopped for %llu (by a signal %llu); translated again %llu (%u of them now), entries in use %u for reads %u for writes; since the start: accesses left without one %llu, entries taken back %llu, no room %llu, not mapped then %llu, exits moved %llu\n",
                    100 * (double)(h.hot - was.hot) / n, n, 100 * (double)(h.cold - was.cold) / n, (unsigned long long)(h.looks - was.looks), (unsigned long long)(h.signalled - was.signalled), (unsigned long long)h.made, live, of[0], of[1], (unsigned long long)h.no_site,
                    (unsigned long long)h.taken_back, (unsigned long long)h.no_room, (unsigned long long)h.retry, (unsigned long long)h.moved);
            was = h;
        }
        fprintf(stderr, "  code-page protects/s: none %.0f, one entry %.0f, whole-TLB scans %.0f\n", RATE(protect_kind[0]),
                RATE(protect_kind[1]), RATE(protect_kind[2]));
        fprintf(stderr, "  fast resume refused/s: state %.0f, exit request %.0f, interrupt %.0f, timer %.0f, not cached %.0f\n", RATE(fr_fail[0]),
                RATE(fr_fail[1]), RATE(fr_fail[2]), RATE(fr_fail[3]), RATE(fr_fail[4]));
        fprintf(stderr, "  WFE waits in place %.0f/s; exits chained as placed %.0f/s; SVC/ERET resumed in place %.0f/s\n", RATE(wfe_waits),
                RATE(chained_early), RATE(fast_resumes));
        fprintf(stderr, "  exit requests/s: TLBI posts %.0f, wakes %.0f (of them device work %.0f), kick all %.0f, own %.0f\n",
                RATE(kick_src[0]), RATE(kick_src[1]), RATE(kick_src[3]), RATE(kick_src[2]), RATE(kick_src[4]));
        {
            double lat = RATE(wake_lat[0]) + RATE(wake_lat[1]) + RATE(wake_lat[2]) + RATE(wake_lat[3]) + RATE(wake_lat[4]) + RATE(wake_lat[5]) + 1e-9;
            fprintf(stderr, "  waits/s ended by: interrupt already up %.0f, stale wakeup %.0f, while watching %.0f, wakeup %.0f, wakeup without interrupt %.0f, "
                            "timer %.0f (%.0f us late), 10 ms cap %.0f\n", RATE(wfi_end[0]), RATE(wfi_end[1]), RATE(wfi_end[2]), RATE(wfi_end[3]),
                    RATE(wfi_end[4]), RATE(wfi_end[5]), RATE(timer_late_ticks) / 24 / (RATE(wfi_end[5]) + 1e-9), RATE(wfi_end[6]));
            fprintf(stderr, "  woken waits/s by length: <5us %.0f, <10 %.0f, <20 %.0f, <50 %.0f, <100 %.0f, <300 %.0f, <1000 %.0f, longer %.0f\n",
                    RATE(wfi_len[0]), RATE(wfi_len[1]), RATE(wfi_len[2]), RATE(wfi_len[3]), RATE(wfi_len[4]), RATE(wfi_len[5]), RATE(wfi_len[6]), RATE(wfi_len[7]));
            fprintf(stderr, "  wakeup to running: mean %.1f us; %%: <2us %.0f, <5 %.0f, <10 %.0f, <20 %.0f, <50 %.0f, longer %.0f; wakeups/s of itself %.0f, of a running CPU %.0f, of a waiting one %.0f\n",
                    RATE(wake_lat_ticks) / 24 / lat, 100 * RATE(wake_lat[0]) / lat, 100 * RATE(wake_lat[1]) / lat, 100 * RATE(wake_lat[2]) / lat,
                    100 * RATE(wake_lat[3]) / lat, 100 * RATE(wake_lat[4]) / lat, 100 * RATE(wake_lat[5]) / lat, RATE(wake_from[0]), RATE(wake_from[1]), RATE(wake_from[2]));
            fprintf(stderr, "  interrupts taken/s: IPI %.0f, virtual timer %.0f, physical timer %.0f, other PPI %.0f, devices %.0f; refreshes %.0f\n", RATE(irq_ack[0]), RATE(irq_ack[1]),
                    RATE(irq_ack[2]), RATE(irq_ack[3]), RATE(irq_ack[4]), RATE(vblanks));
        }
        {   /* host cores at the kicks: Apple numbers the efficiency cores first (hw.perflevel1 on a device with two kinds) */
            int pcores = 0, ecores = 0;
            size_t len = sizeof pcores;
            sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &len, NULL, 0);
            len = sizeof ecores;
            sysctlbyname("hw.perflevel1.logicalcpu", &ecores, &len, NULL, 0);
            double all = 0, eff = 0;
            char row[256];
            int at = 0;
            for (int c = 0; c < 16; c++) {
                double n = RATE(host_core[c]);
                all += n;
                if (c < ecores) eff += n;
            }
            for (int c = 0; c < 16 && c < ecores + pcores; c++) at += snprintf(row + at, sizeof row - (size_t)at, " %d:%.0f", c, 100 * RATE(host_core[c]) / (all + 1e-9));
            if (all > 0) fprintf(stderr, "  host cores running guest code (%%, at kicks): on efficiency cores %.0f%%, performance %.0f%%;%s\n", 100 * eff / all, 100 - 100 * eff / all, row);
        }
        fprintf(stderr, "  light refills %.0fK/s, light branch-cache fills %.0fK/s, chained to other pages %.0f/s; fills' page bookkeeping known done %.0fK/s, "
                        "done %.0fK/s; dispatcher fills already cached %.0fK/s\n", RATE(refills) / 1e3,
                RATE(ijc_light) / 1e3, RATE(xchained), RATE(fill_page[0]) / 1e3, RATE(fill_page[1]) / 1e3, RATE(fill_page[2]) / 1e3);
        if (hv_knob[HV_K_NOCOPIES]) { /* every CPU's, since the start */
            uint64_t g[4] = {0};
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i]) for (int k = 0; k < 4; k++) g[k] += k ? m->cpus[i]->group_stat[k - 1] : m->cpus[i]->group_skips;
            fprintf(stderr, "  group checks failed so far (HV_NO_COPIES): %llu refilled, %llu failed again with no other refill since, %llu could not be, %llu passed on at once; blocks without groups made %llu\n",
                    (unsigned long long)g[1], (unsigned long long)g[2], (unsigned long long)g[3], (unsigned long long)g[0], (unsigned long long)s->plain_blocks);
        }
        if (m->klinear) fprintf(stderr, "  kernel linear chunks/s (HV_KLINEAR): filled %.0f, found not linear %.0f, looked at page by page %.0f, dropped one by one %.0f\n",
                                RATE(klinear[0]), RATE(klinear[1]), RATE(klinear[2]), RATE(klinear[3]));
        if (m->short_exits) fprintf(stderr, "  exits chained out of reach so far (HV_SHORT_EXITS): %llu by a jump of their own (%llu given back as CPUs ran), %llu by the shared one\n",
                                    (unsigned long long)s->far_own, (unsigned long long)s->far_dead, (unsigned long long)s->far_shared);
        fprintf(stderr, "  process switches: %.0f/s saved, %.0f/s restored, %.0f/s dropped by a TLBI (%.0f entries each)\n", RATE(stash_saves), RATE(stash_hits), RATE(stash_stale),
                s->stash_hits - last.stash_hits ? (double)(s->stash_entries - last.stash_entries) / (s->stash_hits - last.stash_hits) : 0.0);
        fprintf(stderr, "  TLBIs of everything that checked instead (HV_REVAL): %.0f/s, %.0f entries kept each, %.1f us each; ids checked %.0f/s, %.0f pages each, %.0f pages/s dropped; pages dropped for every process (HV_PAGE_IDS) %.0f/s, %.1f ids looked at each\n",
                RATE(reval_flushes), RATE(reval_flushes) > 0 ? RATE(reval_kept) / RATE(reval_flushes) : 0.0, RATE(reval_flushes) > 0 ? RATE(reval_ticks) / RATE(reval_flushes) / 24 : 0.0,
                RATE(reval_ids), RATE(reval_ids) > 0 ? RATE(reval_pages) / RATE(reval_ids) : 0.0, RATE(reval_lost),
                RATE(page_drops), RATE(page_drops) > 0 ? RATE(page_ids) / RATE(page_drops) : 0.0);
        if (s->vmall_kept || s->vmall_dropped || s->vmall_unchecked)
            fprintf(stderr, "  TLBI VMALLE1s that kept the branch caches (HV_VMALL_KEEP): %.0f/s, %.1f us each; processes after one: walked for at the switch %.0f/s, dropped %.0f/s, kept unchecked %.0f/s\n",
                    RATE(vmall_kept), RATE(vmall_kept) > 0 ? RATE(vmall_ticks) / RATE(vmall_kept) / 24 : 0.0, RATE(vmall_reval), RATE(vmall_dropped), RATE(vmall_unchecked));
        if (s->tlbi_deferred)
            fprintf(stderr, "  broadcast TLBIs waited for later (HV_TLBI_DEFER): %.0f/s; waits %.0f/s, at a DSB %.0f/s\n",
                    RATE(tlbi_deferred), RATE(tlbi_drains), RATE(tlbi_drains_dsb));
        if (s->adopt_pages)
            fprintf(stderr, "  targets brought back a page at a time (HV_VMALL_KEEP=3, 4): pages %.0f/s, targets tried %.0fK/s, filled %.0fK/s\n",
                    RATE(adopt_pages), RATE(adopt_tries) / 1e3, RATE(adopt_fills) / 1e3);
        fprintf(stderr, "  switches that filled their stash %.0f/s, saved over a kept one %.0f/s, found none kept %.0f/s; %.0f entries saved each; fresh branch-cache ids: none yet %.0f/s, another table base %.0f/s, no ASID %.0f/s\n",
                RATE(stash_why[0]), RATE(stash_why[1]), RATE(stash_why[2]), RATE(stash_saves) > 0 ? RATE(stash_why[3]) / RATE(stash_saves) : 0.0, RATE(cid_why[0]), RATE(cid_why[1]), RATE(cid_why[2]));
        fprintf(stderr, "  tlb misses K/s: el0 empty %.0f el0 conflict %.0f el1 empty %.0f el1 conflict %.0f\n",
                RATE(tlb_miss_kind[0]) / 1e3, RATE(tlb_miss_kind[1]) / 1e3, RATE(tlb_miss_kind[2]) / 1e3, RATE(tlb_miss_kind[3]) / 1e3);
        fprintf(stderr, "  slow mem causes K/s: mmio %.0f code-page write %.0f page end %.0f tlb miss %.0f other %.0f entry-but-tag %.0f\n",
                RATE(slow_why[0]) / 1e3, RATE(slow_why[1]) / 1e3, RATE(slow_why[2]) / 1e3, RATE(slow_why[3]) / 1e3,
                RATE(slow_why[4]) / 1e3, RATE(slow_why[5]) / 1e3);
        fprintf(stderr, "  slow mem on pages mapped under 16 KB: %.0fK/s; at (MB, el)", RATE(small_pages) / 1e3);
        for (int i = 0; i < 8 && s->small_at[i].mb; i++)
            fprintf(stderr, " %llx/%d x%llu", (unsigned long long)(s->small_at[i].mb >> 1), (int)(s->small_at[i].mb & 1), (unsigned long long)s->small_at[i].n);
        fprintf(stderr, "\n");
        fprintf(stderr, "  slow mem K/s: single %.0f pair %.0f literal %.0f ldra %.0f ordered %.0f excl %.0f cas %.0f casp %.0f atomic %.0f vec %.0f/%.0f\n",
                RATE(slow_kind[0]) / 1e3, RATE(slow_kind[1]) / 1e3, RATE(slow_kind[2]) / 1e3, RATE(slow_kind[3]) / 1e3,
                RATE(slow_kind[4]) / 1e3, RATE(slow_kind[5]) / 1e3, RATE(slow_kind[6]) / 1e3, RATE(slow_kind[7]) / 1e3,
                RATE(slow_kind[8]) / 1e3, RATE(slow_kind[9]) / 1e3, RATE(slow_kind[10]) / 1e3);
        fprintf(stderr, "  ijc fills into: empty %.0fK/s, live other salt %.0fK/s, dead salt %.0fK/s, same salt %.0fK/s\n",
                RATE(fill_kind[0]) / 1e3, RATE(fill_kind[1]) / 1e3, RATE(fill_kind[3]) / 1e3, RATE(fill_kind[2]) / 1e3);
        fprintf(stderr, "  light fills into: empty %.0fK/s, live other salt %.0fK/s, dead salt %.0fK/s, same salt %.0fK/s\n",
                RATE(light_kind[0]) / 1e3, RATE(light_kind[1]) / 1e3, RATE(light_kind[3]) / 1e3, RATE(light_kind[2]) / 1e3);
        fprintf(stderr, "  light fills by branch: RET %.0fK/s, BR/BLR %.0fK/s, B/BL to another page %.0fK/s\n",
                RATE(light_site[0]) / 1e3, RATE(light_site[1]) / 1e3, RATE(light_site[2]) / 1e3);
        fprintf(stderr, "  user fills in the shared region, last filled on this CPU: not since a whole drop %.0fK/s, by another process %.0fK/s, by the same id %.0fK/s, by the same ASID under an older id %.0fK/s\n",
                RATE(gshare[0]) / 1e3, RATE(gshare[1]) / 1e3, RATE(gshare[2]) / 1e3, RATE(gshare[3]) / 1e3);
        fprintf(stderr, "  HV_IJC_GLOBAL: fills under the shared salt %.0fK/s light, %.0fK/s dispatcher; pages not global %.0f/s; walks %.0fK/s; shared drops/s whole %.0f, pages %.0f\n",
                RATE(gfill[0]) / 1e3, RATE(gfill[1]) / 1e3, RATE(gfill[2]), RATE(gfill[3]) / 1e3, RATE(gdrop[0]), RATE(gdrop[1]));
        fprintf(stderr, "  misses at: RET %.0fK/s, BR/BLR %.0fK/s, B/BL %.0fK/s, conditional %.0fK/s, MSR %.0fK/s, other %.0fK/s, unknown %.0fK/s\n",
                RATE(miss_kind[0]) / 1e3, RATE(miss_kind[1]) / 1e3, RATE(miss_kind[2]) / 1e3, RATE(miss_kind[3]) / 1e3,
                RATE(miss_kind[4]) / 1e3, RATE(miss_kind[5]) / 1e3, RATE(miss_kind[6]) / 1e3);
        fprintf(stderr, "  entries %.2fM/s: chain fill %.0f%%, kick %.0f%%, exception/sysreg %.0f%%, interrupt %.0f%%, cached target %.0f%%, cache miss %.0f%%\n",
                tot / 1e6, 100 * RATE(why[0]) / tot, 100 * RATE(why[1]) / tot, 100 * RATE(why[2]) / tot,
                100 * RATE(why[3]) / tot, 100 * RATE(why[4]) / tot, 100 * RATE(why[5]) / tot);
    }
#undef RATE
    hv_memstat_report(m, (now - last_t) / 24000);
    hv_phases_report(m, s, &last, dt);
    if (m->prof) print_profile(m);
    /* The five busiest system registers or SYS operations (reads + writes) this interval. */
    for (int k = 0; k < 14; k++) {
        uint64_t best = 0;
        uint32_t bi = 0;
        for (uint32_t r = 0; r < 65536; r++) {
            uint64_t n = (hv_reg_hist[r] & 0xffffffff) + (hv_reg_hist[r] >> 32);
            if (n > best) best = n, bi = r;
        }
        if (!best) break;
        fprintf(stderr, "   S%u_%u_C%u_C%u_%u: %.0f reads %.0f writes/sys per s\n", bi >> 14, (bi >> 11) & 7, (bi >> 7) & 15,
                (bi >> 3) & 15, bi & 7, (double)(hv_reg_hist[bi] & 0xffffffff) / dt, (double)(hv_reg_hist[bi] >> 32) / dt);
        hv_reg_hist[bi] = 0;
    }
    memset(hv_reg_hist, 0, sizeof hv_reg_hist);
    last = *s;
    last_t = now;
    hv_fp_enter(cpu);
}

/* Fill the slot of the chainable exit a block just left through, so it jumps
   straight to b next time. Chains never need undoing: both blocks are in the
   same 16 KB page, so when that page's code is invalidated the stale blocks are
   only reachable from each other, and the exit_req check before every chained
   jump gets a block that just wrote its own page back to the dispatcher. */
__attribute__((noinline)) void hv_dispatch_chain(HvMachine *m, uint64_t *slot, HvBlock *b) {
    uint32_t idx = (uint32_t)(slot - m->slots);
    uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
    if (m->gen_checks && (b->jit_gen != m->jit_gen || (site && (uint64_t)(site - m->jit.base) >= hv_jit_extent(&m->jit))))
        fprintf(stderr, "hengevm: chain slot %u site %p to rx+%llx va %llx: block gen %u now %u\n", idx, (void *)site, (unsigned long long)(b->code - m->jit.base) * 4, (unsigned long long)b->va, b->jit_gen, m->jit_gen);
    uint64_t xa = m->slot_xa[idx];
    uint64_t page_pa = b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    if (xa & 1) {
        /* Within a page: b must be in the exit's own. Its VA may have been mapped to another since the exit was left (a
           TLBI done on the way here), and nothing would ever check again. */
        if (page_pa != (xa & ~3ull)) return; /* bit 1: to a HV_BLOCK_PLAIN one */
        xa = 0;
    }
    if (xa) {
        /* From another page: only to the block in the physical page the exit's
           check names, and not a stale one (see hv_invalidate_code). */
        uint64_t host = (uint64_t)(uintptr_t)(b->ram->host + (page_pa - b->ram->pa));
        if (host - (b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1)) != xa) return;
    }
    tr_lock(m);
    if (__atomic_load_n(&b->ram->page_gen[b->pg], __ATOMIC_ACQUIRE) != b->gen || m->slot_tseg[idx] || m->slots[idx] || (xa && m->slot_xpa[idx])) {
        pthread_mutex_unlock(&m->tr_mu);
        return;
    }
    uint32_t tseg = hv_jit_seg_of(m, b->code);
    hv_slot_tlist_insert(m, tseg, idx);
    if (xa) {
        m->slot_xpa[idx] = page_pa | 1;
        hv_slot_xlist_insert(m, b->ram, b->pg, idx); /* on the target page's list (hv_invalidate_code) */
    }
    __atomic_store_n(slot, (uint64_t)(uintptr_t)b->code, __ATOMIC_RELEASE);
    /* And the stub's B, when the target is in its range: a direct branch, no load. */
    site = hv_slot_dec(m, m->slot_site[idx]);
    uint32_t insn = site ? hv_chain_insn(site, b->code) : 0;
    const uint32_t *to = b->code;
    if (insn) {
        if (m->stats_interval && insn == 0xd503201fu) m->stats.chained_next++;
        hv_jit_write(&m->jit, site, &insn, 4);
        hv_jit_finish_branch(&m->jit, site); /* B to B; the stub follows the slot meanwhile */
    } else if (site) {
        if (m->stats_interval) m->stats.chained_far++; /* out of the B's reach: the stub follows the slot */
        uint32_t *jump = hv_far_jump(m, hv_exits_of(hv_slot_dec(m, m->slot_stub[idx])), b->code); /* or a jump of the exit's own */
        if (jump) {
            to = jump;
            insn = 0x14000000u | (uint32_t)((jump - site) & 0x3ffffff);
            hv_jit_write(&m->jit, site, &insn, 4);
            hv_jit_finish_branch(&m->jit, site);
        }
    }
    uint32_t *cond = hv_slot_dec(m, m->slot_cond[idx]);
    if (!xa && cond) { /* the conditional branch to that stub, too */
        uint32_t insn = *cond;
        if (hv_branch_retarget(&insn, to - cond)) {
            hv_jit_write(&m->jit, cond, &insn, 4);
            hv_jit_finish(&m->jit, cond, 1);
        }
    }
    m->stats.chained++;
    if (xa && m->stats_interval) m->stats.xchained++;
    pthread_mutex_unlock(&m->tr_mu);
}

static int run_loop(HvCpu *cpu, int one);

static int run(HvCpu *cpu, int one) {
    int r = run_loop(cpu, one);
    park(cpu);
    hv_self = NULL;
    return r;
}

/* A powered-off CPU waits here, without the big lock, for PSCI CPU_ON. */
static void wait_while_off(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    hv_big_unlock(m);
    park(cpu);
    pthread_mutex_lock(&p->wake_mu);
    __atomic_store_n(&p->cond_waiting, 1, __ATOMIC_SEQ_CST); /* before it looks at halted: hv_cpu_wake */
    __atomic_store_n(&cpu->parked_off, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&cpu->off, __ATOMIC_ACQUIRE) && !cpu->halted) {
        p->wake_pending = 0;
        pthread_cond_wait(&p->wake_cv, &p->wake_mu);
    }
    __atomic_store_n(&cpu->parked_off, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->cond_waiting, 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&p->wake_mu);
    unpark(cpu);
    hv_big_lock(m);
}

/* Dropping every translation: the CPU that finds a flush pending waits until
   all the others have parked (at this barrier, asleep or off), flushes, and
   lets them go. Nobody holds a lock while waiting here. */
static void stop_the_world(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    pthread_mutex_lock(&m->stw_mu);
    if (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) && !m->stw_active) {
        __atomic_store_n(&m->stw_active, 1, __ATOMIC_SEQ_CST);
        int kind = __atomic_exchange_n(&m->flush_pending, 0, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&m->stw_mu);
        hv_machine_kick_all(m);
        if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_FLUSH, __ATOMIC_RELAXED);
        for (uint32_t spins = 0;; spins++) {
            int busy = 0;
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i] && m->cpus[i] != cpu && __atomic_load_n(&m->cpus[i]->pc_state->active, __ATOMIC_SEQ_CST)) busy = 1;
            if (!busy) break;
            hv_cpu_process_requests(cpu); /* one of them may be waiting on a TLBI of ours */
            if (spins > 100) sched_yield();
        }
        if (m->gen_checks) for (int i = 0; i < m->ncpus; i++) if (m->cpus[i] && m->cpus[i] != cpu && m->cpus[i]->pc_state->active) fprintf(stderr, "hengevm: flush while cpu %d is active\n", i);
        pthread_mutex_lock(&m->tr_mu);
        if (kind == HV_FLUSH_EVICT) hv_evict_blocks(m);
        else hv_flush_blocks(m);
        pthread_mutex_unlock(&m->tr_mu);
        if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_RUN, __ATOMIC_RELAXED);
        pthread_mutex_lock(&m->stw_mu);
        __atomic_store_n(&m->stw_active, 0, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&m->stw_cv);
        pthread_mutex_unlock(&m->stw_mu);
    } else if (m->stw_active) {
        park(cpu);
        while (m->stw_active) pthread_cond_wait(&m->stw_cv, &m->stw_mu);
        pthread_mutex_unlock(&m->stw_mu);
        unpark(cpu);
    } else {
        pthread_mutex_unlock(&m->stw_mu);
    }
}

int hv_run(HvCpu *cpu) {
    if (cpu->pc_state) cpu->pc_state->thread = mach_thread_self();
    hv_hot_thread(cpu, 1);
    hv_big_lock(cpu->m);
    hv_fp_enter(cpu);
    int r = run(cpu, 0);
    hv_fp_leave(cpu);
    hv_big_unlock(cpu->m);
    hv_hot_thread(cpu, 0);
    return r;
}

int hv_run_one(HvCpu *cpu) {
    hv_big_lock(cpu->m);
    hv_fp_enter(cpu);
    int r = run(cpu, 1);
    hv_fp_leave(cpu);
    hv_big_unlock(cpu->m);
    return r;
}

/* Bring-up aid (log >= 4): report the first block entered with a host address
   in a guest register, which means the translator leaked one. */
static int host_pointer_check(HvCpu *cpu, uint64_t prev_pc) {
    HvMachine *m = cpu->m;
    for (int r = 0; r < 31; r++) {
        uint64_t v = cpu->x[r];
        const char *what = NULL;
        for (int i = 0; i < m->nram && !what; i++)
            if (v - (uint64_t)(uintptr_t)m->ram[i].host < m->ram[i].size && m->ram[i].pa != (uint64_t)(uintptr_t)m->ram[i].host)
                what = "host copy of guest RAM";
        if (v - (uint64_t)(uintptr_t)m->jit.base < m->jit.capacity * 4) what = "JIT region";
        if (v - (uint64_t)(uintptr_t)cpu < sizeof *cpu) what = "HvCpu";
        if (what) {
            fprintf(stderr, "host pointer: x%d = %llx (%s) entering %llx, previous block %llx\n", r,
                    (unsigned long long)v, what, (unsigned long long)cpu->pc, (unsigned long long)prev_pc);
            return 1;
        }
    }
    return 0;
}

static int run_loop(HvCpu *cpu, int one) {
    HvMachine *m = cpu->m;
    uint32_t since_tick = 0;
    uint64_t next_due = 0; /* host time of this CPU's next timer event, from its last tick (0: none armed) */
    uint64_t last_fault = ~0ull, prev_pc = 0;
    HvBlock *prev_b = NULL;
    uint64_t *pending_chain = NULL;
    uint64_t chain_pc = 0;    /* where that exit was going, and in which state */
    uint32_t chain_flags = 0;
    uint32_t last_reason = HV_EXIT_BRANCH;
    hv_self = cpu;
    unpark(cpu);
    for (;;) {
        if (cpu->tlbi_pend) hv_tlbi_drain(cpu); /* HV_TLBI_DEFER: no wait is put off past the block that issued the TLBI */
        if (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) || __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST)) {
            stop_the_world(cpu);
            pending_chain = NULL;
            prev_b = NULL;
            continue;
        }
        hv_cpu_process_requests(cpu);
        if (cpu->halted) return HV_EXIT_HALT;
        if (cpu->off) {
            wait_while_off(cpu); /* comes back after CPU_ON, reset to its entry point */
            pending_chain = NULL;
            last_reason = HV_EXIT_EXCEPTION;
            continue;
        }
        /* Someone asked the CPU to leave (the 1 ms kicker, a device, an invalidation): service devices now. */
        int kicked = __atomic_exchange_n(&cpu->exit_req, 0, __ATOMIC_ACQ_REL) != 0;
        /* A request posted since they were looked at above has just lost its kick: do it now, not whenever the next one comes. */
        if (kicked) hv_cpu_process_requests(cpu);
        /* So has a halt or a flush: back to the top, still kicked. */
        if (kicked && (cpu->halted || __atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) || __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST))) {
            __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
            continue;
        }
        if (kicked && m->big_lock_on) {
            /* Give another CPU its turn. Whatever it does in between may touch
               what this CPU's exclusive monitor watches, so the monitor clears. */
            cpu->excl_addr = ~0ull;
            hv_big_yield(m);
        }
        /* Ticks take the device lock, so not every few blocks: on a kick (the 1 ms
           kicker, a device with work for CPU 0, an interrupt raised for this
           CPU) or once this CPU's own timer is due. */
        if (m->tick && (kicked || (++since_tick >= 64 && (since_tick = 0, (next_due = cpu->timer_due) && mach_absolute_time() >= next_due)))) {
            since_tick = 0;
            /* Between blocks: nothing looked up yet that a TLBI could make stale (HV_ACK_QUIET). */
            uint32_t quiet = hv_cpu_quiet(cpu);
            uint8_t phase0 = cpu->pc_state ? cpu->pc_state->phase : 0;
            if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_TICK, __ATOMIC_RELAXED);
            next_due = hv_dispatch_tick(cpu);
            if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, phase0, __ATOMIC_RELAXED);
            hv_cpu_loud(cpu, quiet);
            cpu->timer_due = next_due;
        }
        int why = pending_chain ? 0 : kicked ? 1 : last_reason != HV_EXIT_BRANCH ? 2 : 5;
        if (hv_check_interrupts(cpu)) {
            pending_chain = NULL;
            why = 3;
        }
        if (cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2) {
            if (!m->stop_hook) return HV_EXIT_HALT;
            m->stop_hook(cpu);
            pending_chain = NULL; /* every call must come back through here */
        }

        if ((m->log || m->gen_checks) && cpu->el && (cpu->sctlr_el1 & 1) && !((cpu->pc >> 55) & 1) && cpu->pc >= 0x100000000ull) { /* EL1 at a user address: how did we get here? */
            static int reported;
            if (reported++ < 4) {
                fprintf(stderr, "hengevm: el1 at user pc %llx: previous block %llx flags %x (%u insns), exit reason %u, why %d, "
                                "miss site %llx, elr %llx spsr %llx x30 %llx, fast resumes %llu\n  recent:",
                        (unsigned long long)cpu->pc, (unsigned long long)prev_pc, prev_b ? prev_b->flags : 0, prev_b ? prev_b->ninsns : 0,
                        last_reason, why, (unsigned long long)cpu->miss_site, (unsigned long long)cpu->elr_el1,
                        (unsigned long long)cpu->spsr_el1, (unsigned long long)cpu->x[30], (unsigned long long)cpu->pc_state->hot.fast_resumes);
                for (int k = 0; k < 16; k++)
                    fprintf(stderr, " %llx", (unsigned long long)cpu->pc_state->recent[(cpu->pc_state->nrecent + k) & 15]);
                fprintf(stderr, "\n");
            }
        }
        if (m->log && !cpu->el && ((cpu->pc >> 55) & 1)) { /* EL0 can never run kernel code: say how we got here */
            static int reported;
            if (reported++ < 4)
                fprintf(stderr, "hengevm: el0 at kernel pc %llx: previous block %llx, exit reason %u, why %d, miss site %llx, "
                                "elr %llx spsr %llx x30 %llx\n",
                        (unsigned long long)cpu->pc, (unsigned long long)prev_pc, last_reason, why,
                        (unsigned long long)cpu->miss_site, (unsigned long long)cpu->elr_el1,
                        (unsigned long long)cpu->spsr_el1, (unsigned long long)cpu->x[30]);
        }
        /* The block's slot in the front cache and the branch-cache lines the fill below writes: asked for now, so that their
           misses (the set is in a 64 MB table) overlap the fetch and the lookup instead of following them. */
        if (m->chain) hv_ijc_prefetch(cpu, cpu->pc, hv_block_flags(cpu) | (cpu->plain_pc == cpu->pc ? HV_BLOCK_PLAIN : 0));
        uint64_t pa;
        uint32_t avail;
        const uint32_t *code = hv_mmu_fetch(cpu, cpu->pc, &pa, &avail);
        if (!code) { /* the instruction abort was taken */
            /* The pc is the vector now, not the branch target: the exit that got
               here must not be chained to whatever runs next (that put EL0 code
               on a path straight into the kernel's vector code). */
            pending_chain = NULL;
            if (cpu->pc == last_fault) return HV_EXIT_FAULT_LOOP;
            last_fault = cpu->pc;
            continue;
        }
        last_fault = ~0ull;
        uint64_t flushes = __atomic_load_n(&m->flush_count, __ATOMIC_RELAXED);
        /* A group whose check fails left for the block without groups that starts at it (HV_NO_COPIES). */
        uint32_t plain = cpu->plain_pc == cpu->pc ? HV_BLOCK_PLAIN : 0;
        HvBlock *b = lookup(cpu, cpu->pc, pa, hv_block_flags(cpu) | plain, code, avail);
        /* A flush or eviction while translating may have freed the slot the last exit came
           through, and new blocks may have it now: chaining it would rewrite one of theirs. */
        if (__atomic_load_n(&m->flush_count, __ATOMIC_RELAXED) != flushes) pending_chain = NULL;
        if (b == LOOKUP_AGAIN) continue; /* the chain may stay: following it checks the page again */
        if (!b) {
            /* Everything is about to be dropped, or just was (another CPU may have
               done the flush this lookup asked for): try again after. */
            if (m->flush_pending || __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST) || __atomic_load_n(&m->flush_count, __ATOMIC_RELAXED) != flushes) continue;
            fprintf(stderr, "hengevm: cannot translate block at %llx\n", (unsigned long long)cpu->pc);
            park(cpu);
            return HV_EXIT_UNSUPPORTED;
        }
        cpu->plain_pc = ~0ull;
        if (kicked && m->stats_interval) { /* which host core runs guest code: an efficiency core does it at a third of the speed */
            size_t core;
            if (pthread_cpu_number_np(&core) == 0) m->stats.host_core[core & 15]++;
        }
        if (m->hot && (m->hot < 0 || (kicked && __atomic_load_n(&cpu->pc_state->hot_due, __ATOMIC_RELAXED)))) {
            __atomic_store_n(&cpu->pc_state->hot_due, 0, __ATOMIC_RELAXED);
            const uint32_t *in = (const uint32_t *)(uintptr_t)__atomic_exchange_n(&cpu->pc_state->hot_pc, 0, __ATOMIC_RELAXED);
            if (in) hv_hot_sampled(cpu, in, 1);
            hv_hot_sampled(cpu, b->code, 0);
        }
        /* Remember it for indirect branches (not the tests' stop PC: that must reach us). */
        /* EL0 tables only hold user VAs and EL1 tables kernel VAs, so each half has its own salt. */
        int kernel = b->flags & HV_BLOCK_EL1;
        uint64_t at = cpu->pc; /* b->va, but for a block good at any */
        if (m->chain && !plain && at != m->stop_pc && at != m->stop_pc2 && (int)((at >> 55) & 1) == kernel) { /* branches go to the block with groups */
            HvPerCpu *pcs = cpu->pc_state;
            uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
            uint64_t tag = at ^ hv_ijc_salt_of(cpu, at, kernel);
            uint64_t *ent = t + (size_t)hv_ijc_index(tag) * 2;
            if (why == 5 && (ent[0] == tag || ent[2] == tag)) {
                why = 4; /* it was cached: not a miss */
                static int dbg = -1, shown;
                if (dbg < 0) dbg = getenv("HV_IJC_DEBUG") != NULL;
                if (dbg) { /* what instruction came just before the target (put_exit leaves with pc + 4) */
                    static uint64_t hist[4], total;
                    uint32_t before = 0;
                    uint64_t off = b->pa - b->ram->pa;
                    if (off & 0x3fff) memcpy(&before, b->ram->host + off - 4, 4);
                    int k = cpu->miss_site ? 0 : before == 0xd5033fdf ? 1 : (before & 0xfff00000u) == 0xd5100000u ? 2 : 3;
                    hist[k]++;
                    if (++total % 200000 == 0)
                        fprintf(stderr, "ijc cached-miss kinds: ijc site %llu, after ISB %llu, after MSR %llu, other %llu\n",
                                (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2],
                                (unsigned long long)hist[3]);
                    static uint64_t msrs;
                    if (k == 2 && ++msrs % 20000 == 0)
                        fprintf(stderr, "ijc cached-miss msr: S%u_%u_C%u_C%u_%u\n", 2 + ((before >> 19) & 1), (before >> 16) & 7,
                                (before >> 12) & 15, (before >> 8) & 15, (before >> 5) & 7);
                    static uint64_t others;
                    if (k == 3 && ++others % 50000 == 0 && shown < 60) {
                        shown++;
                        fprintf(stderr, "ijc cached-miss other: target %llx el%u reason %u, insn before %08x\n", (unsigned long long)b->va, cpu->el, last_reason, before);
                    }
                }
                if (0) {
                    shown++;
                    uint32_t last = 0;
                    if (prev_b && prev_b->ninsns)
                        memcpy(&last, prev_b->ram->host + (prev_b->pa - prev_b->ram->pa) + 4 * (prev_b->ninsns - 1), 4);
                    fprintf(stderr, "ijc cached-miss: target %llx flags %x from site %llx (prev block %llx flags %x, %u insns, last %08x, reason %u)\n",
                            (unsigned long long)b->va, b->flags, (unsigned long long)cpu->miss_site,
                            (unsigned long long)prev_pc, prev_b ? prev_b->flags : 0, prev_b ? prev_b->ninsns : 0, last, last_reason);
                }
            }
            if (m->stats_interval) { /* what the fill replaces: nothing (cold), another salt's entry, or another target */
                uint64_t old = ent[0];
                int kind = !old ? 0 : (old >> 48) != (tag >> 48) ? 1 : 2;
                if (kind == 1) { /* another salt: is it still in use, or dead (dropped address space, reset)? */
                    uint32_t c = (uint32_t)(old >> 48);
                    int alive = kernel ? (c ^ 0xffff) == cpu->kernel_gen : c == cpu->ijc_gcid || cpu->asid_cid[cpu->cid_asid[c]] == c;
                    if (!alive) kind = 3;
                }
                cpu->pc_state->hot.fill_kind[kind]++;
            }
            if (hv_ijc_fill_entered(cpu, b, at) && m->stats_interval) cpu->pc_state->hot.ijc_fills++;
        }
        /* The block before left through a chainable direct branch to this one: link them. */
        /* Only if nothing in between (an abort, an interrupt) sent the CPU elsewhere. */
        if (pending_chain && !m->trace && at == chain_pc && (b->flags & ~HV_BLOCK_ANYVA) == chain_flags) hv_dispatch_chain(m, pending_chain, b);
        pending_chain = NULL;
        if (m->trace) fprintf(stderr, "block %llx el%u\n", (unsigned long long)cpu->pc, cpu->el);
        if (m->log >= 4 && host_pointer_check(cpu, prev_pc)) return HV_EXIT_UNSUPPORTED;
        prev_pc = cpu->pc;
        prev_b = b;
        if (m->stats_interval) cpu->pc_state->hot.why[why]++;
        {
            HvPerCpu *own = cpu->pc_state;
            own->recent[own->nrecent++ & 15] = cpu->pc | cpu->el;
        }
        if (why == 5 && m->stats_interval && m->stats_deep) {
            int kind = 6;
            /* A plain walk: fetching could raise an abort in the guest. */
            HvWalk w;
            uint32_t i = 0;
            if (cpu->miss_site) hv_mmu_walk(cpu, cpu->miss_site, HV_ACC_EXEC, cpu->el, &w);
            if (cpu->miss_site && !w.fsc && hv_phys_read(m, w.pa, &i, 4) == 0) {
                if ((i & 0xfffffc1fu) == 0xd65f0000u || (i & 0xfffffbffu) == 0xd65f0bffu) kind = 0;         /* RET, RETAA/AB */
                else if ((i & 0xfe9f0000u) == 0xd61f0000u) kind = 1; /* BR, BLR and their PAC forms (bit 24) */
                else if ((i & 0x7c000000u) == 0x14000000u) kind = 2;                                         /* B, BL */
                else if ((i & 0xff000010u) == 0x54000000u || (i & 0x7e000000u) == 0x34000000u ||
                         (i & 0x7e000000u) == 0x36000000u) kind = 3;                                        /* B.cond, CB(N)Z, TB(N)Z */
                else if ((i & 0xfff8f01fu) == 0xd500401fu) kind = 4;                                         /* MSR (immediate) */
                else kind = 5;
            }
            m->stats.miss_kind[kind]++;
        }
        cpu->miss_site = 0; /* only the next lookup miss sets it again */
        cpu->exit_reason = HV_EXIT_BRANCH;
        cpu->last_stub = 0;
        cpu->icount++;
        uint64_t entered = __atomic_load_n(&cpu->pc_state->blocks, __ATOMIC_RELAXED) + 1;
        __atomic_store_n(&cpu->pc_state->blocks, entered, __ATOMIC_RELAXED); /* only this CPU writes it */
        if (m->stats_interval && cpu->index == 0 && (entered & 0xffff) == 0) print_stats(cpu, 0);
        if (m->gen_checks && ((uint64_t)(b->code - m->jit.base) >= hv_jit_extent(&m->jit) || b->jit_gen != __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)))
            fprintf(stderr, "hengevm: cpu %u entering %p (rx+%llx, used %llx) for va %llx: block gen %u, now %u, maker %u\n", cpu->index, (void *)b->code, (unsigned long long)(b->code - m->jit.base) * 4, (unsigned long long)m->jit.used * 4, (unsigned long long)b->va, b->jit_gen, m->jit_gen, b->maker);
        cpu->page_va = at & ~HV_PAGE_OFF;
        hv_enter(cpu, b->code);

        if (cpu->exit_reason == HV_EXIT_BRANCH && cpu->last_stub && m->chain) {
            pending_chain = (uint64_t *)cpu->last_stub;
            chain_pc = cpu->pc;
            if ((m->slot_xa[pending_chain - m->slots] & 3) == 3) cpu->plain_pc = cpu->pc;
            chain_flags = hv_block_flags(cpu) | (cpu->plain_pc == cpu->pc ? HV_BLOCK_PLAIN : 0); /* the exiting block's state (a block ends where its state changes) */
        }
        last_reason = cpu->exit_reason;
        switch (cpu->exit_reason) {
        case HV_EXIT_BRANCH:
        case HV_EXIT_EXCEPTION:
        case HV_EXIT_SYSREG:
        case HV_EXIT_FLUSH:
            break;
        case HV_EXIT_WFI:
            if (wait_for_interrupt(cpu) != 0) return HV_EXIT_WFI;
            break;
        default:
            return (int)cpu->exit_reason;
        }
        if (one) return HV_EXIT_BRANCH;
    }
}
