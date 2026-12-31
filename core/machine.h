#ifndef HENGEVM_MACHINE_H
#define HENGEVM_MACHINE_H

#include <pthread.h>
#include <stdint.h>

#include "cpu.h"
#include "jit_region.h"

/* Guest physical memory: RAM regions backed by host memory, and MMIO regions
   handled by device callbacks. The fast path only ever sees RAM. */
typedef struct HvRam {
    uint64_t pa, size;
    uint8_t *host;
    int readonly;
    uint8_t *code_pages; /* one byte per 16 KB page: not 0 if a translated block came from here (1: about to, see settle_code_page) (2^pages_log2 of them) */
    uint32_t pages_log2;
    uint32_t *page_gen;  /* per page: bumped to invalidate the blocks translated from it */
    /* Per page and CPU: up to three TLB entries (slot << 2 | table, plus 1;
       16 bits each) that mapped the page writable, or HV_WHINT_MANY when there
       were more. When the page becomes code only those are dropped, not a whole
       TLB scanned. */
    uint64_t *whint;     /* CPU-major: whint[cpu * npages + page], so CPUs filling the same pages write their own lines */
    /* Per page: the VA page (| 2) its blocks have been cached as branch targets under since its code last changed;
       0 none, ~0 more than one. So a code change drops just those cached targets (hv_invalidate_code). */
    uint64_t *ijc_va;
    /* Per page: the exits from other pages chained into it (a slot + 1, 0 none), listed through HvMachine.slot_xnext,
       so its code changing unchains just those (it scanned every such exit, under the translation lock: 2.3% of the
       phone's busy time at a login, and the other CPUs waited for the lock). */
    uint32_t *xhead;
    size_t npages;
} HvRam;

typedef struct HvMmio {
    uint64_t pa, size;
    void *opaque;
    uint64_t (*read)(void *opaque, uint64_t off, unsigned size);
    void (*write)(void *opaque, uint64_t off, uint64_t val, unsigned size);
    const char *name;
    int self_locked;     /* the device takes its own lock (the GIC): no device lock around it */
} HvMmio;

typedef struct HvBlock {
    uint64_t va, pa;
    uint16_t flags;      /* HV_BLOCK_* state the translation depends on */
    uint16_t maker;      /* the CPU that translated it (index + 1; 0: not a CPU, as in tests) */
    uint32_t gen;        /* page_gen of its page when translated */
    uint16_t ninsns;
    uint16_t hot;        /* HV_HOT: 0, its HvHot + 1 once it was translated again, or HV_HOT_NEVER */
    uint32_t jit_gen;    /* full flushes when it was made */
    struct HvRam *ram;   /* where its page lives, for a quick staleness check */
    uint32_t pg;
    uint32_t below;      /* HV_HOT: the block whose code starts before its own in the same 4 KB (index + 1; see HvMachine.hot_map) */
    uint32_t *code;      /* HV_HOT: its second translation's, from then on */
    struct HvBlock *next;
} HvBlock;

#define HV_BLOCK_EL1   1u        /* translated for EL1 (selects tlb[1]) */
#define HV_BLOCK_FPOFF 2u        /* CPACR_EL1.FPEN traps FP/SIMD at this EL */
#define HV_BLOCK_SPX   4u        /* EL1 with SPSel = 1 (SP_EL1 in use, SP_EL0 banked) */
#define HV_BLOCK_PAN   8u        /* EL1 with PSTATE.PAN set (selects TLB table 2) */
#define HV_BLOCK_PLAIN 32u       /* without groups: where one goes whose check fails (HV_NO_COPIES); reached only by its exit */
#define HV_BLOCK_ANYVA 16u       /* good wherever its page is mapped (hv_anyva); past the branch-cache table index */

_Static_assert((HV_BLOCK_EL1 | HV_BLOCK_FPOFF | HV_BLOCK_SPX | HV_BLOCK_PAN | HV_BLOCK_ANYVA | HV_BLOCK_PLAIN) <= UINT16_MAX, "HvBlock.flags width");

#define HV_MAX_RAM 8
#define HV_MAX_MMIO 48
/* In the flags word an indirect-branch cache miss passes to hv_ijc_resolve: which kind of branch it was (--stats). */
#define HV_IJC_SITE_RET (1u << 28)
#define HV_IJC_SITE_BR (2u << 28)
#define HV_IJC_SITE_B (3u << 28)
#define HV_IJC_SITE_MASK (3u << 28)
#define HV_BLOCK_HASH (1 << 21) /* one bucket per block: chains are walked on every front-cache miss */
#define HV_JC_BITS 16
#define HV_FILL_SEEN 64 /* pages per half whose fill bookkeeping is known done (HvPerCpu.fill_seen) */
#define HV_MAX_BLOCKS (3 << 20) /* a macOS boot runs well over a million distinct blocks; a full flush retranslates them all */
#define HV_PROF_RING (1 << 16)
#define HV_MAX_SLOTS (6 << 20)  /* chainable exits: about two per block */
#define HV_FLUSH_EVICT 2        /* flush_pending: the code cache is full; taking back its oldest segment will do */

/* Counters for --stats: where the time goes. */
typedef struct HvStats {
    uint64_t blocks, translations, block_flushes;
    uint64_t evictions, evict_ticks, evict_blocks, evict_unchained; /* code-cache segments taken back, host ticks it took, blocks dropped, chained exits undone */
    uint64_t evict_phase[3];  /* of those ticks: caches, blocks and hash; the slots; the instruction-cache lines */
    uint64_t flush_smc, flush_ic, flush_full;  /* why translations were dropped */
    uint64_t chained, ijc_fills, ijc_resets;
    uint64_t xchained;
    uint64_t kick_src[5];     /* exit_req set by: a request (TLBI), hv_cpu_wake, kick_all, hv_machine_wake, the CPU itself */        /* of them, exits to another page (TLB-checked) */
    uint64_t syncs, sync_ticks;        /* TLBI acks waited for, and host ticks spent waiting */
    uint64_t sync_len[4], sync_len_ticks[4]; /* those waits by length: under 10 us, 100 us, 1 ms, longer */
    /* The same waits by why (a TLBI; a page becoming code, settle_code_page), and what the CPU waited for was doing once the
       wait was 100 us long, and 1 ms ([0], [1]): running (guest code or the dispatcher), translating, in a helper, waiting
       for acks itself, at the flush barrier, ticking devices; its thread stopped in guest code (a fault on guest memory:
       the host bringing a page back), stopped anywhere else (a lock, a fault in C). Its thread "running" may be off its
       core all the same, waiting for one. */
    uint64_t sync_src[2], sync_src_ticks[2];
    uint64_t sync_look[2][8];
    uint64_t sync_quiet;               /* waits HV_ACK_QUIET ended: the CPU waited for was translating or ticking */
    uint64_t quiet_again;              /* lookups made again after one (a TLBI may have changed the page's mapping) */
    uint64_t dev_waits, dev_wait_ticks; /* device lock taken while another CPU held it */
    uint64_t tr_waits, tr_wait_ticks;   /* translation lock likewise */
    uint64_t words_inline, words_ool, words_pool; /* translated code size by part */
    uint64_t refills;
    uint64_t far_own, far_shared, far_dead; /* HV_SHORT_EXITS: far exits chained through a jump of their own; with none left, by the shared way; jumps given back while CPUs ran */
    uint64_t plain_blocks;    /* HV_NO_COPIES: blocks without groups translated */
    uint64_t ijc_light;       /* branch-cache misses resolved without the dispatcher (hv_ijc_resolve) */         /* TLB misses filled by the light path (hv_tlb_refill) */
    uint64_t stash_saves, stash_hits, stash_entries; /* user TLB entries kept across process switches */
    uint64_t cid_why[3];      /* fresh branch-cache ids given at a process switch: the ASID had none (new, dropped or reset), its table base changed, no ASIDs */
    uint64_t reval_flushes, reval_kept, reval_ticks, reval_ids, reval_pages, reval_lost, page_drops, page_ids; /* HV_REVAL: whole-TLB TLBIs, entries kept, time; ids whose targets were checked, their pages, pages dropped; pages dropped for every process by HV_PAGE_IDS, ids looked at for that */
    /* HV_VMALL_KEEP: local TLBI VMALLE1s that kept the branch caches, their time; processes revalidated at the switch after one,
       dropped at their first switch after one, kept unchecked (HV_VMALL_KEEP=2) */
    uint64_t vmall_kept, vmall_ticks, vmall_reval, vmall_dropped, vmall_unchecked;
    uint64_t tlbi_deferred, tlbi_drains, tlbi_drains_dsb; /* HV_TLBI_DEFER */
    uint64_t adopt_pages, adopt_tries, adopt_fills; /* HV_VMALL_KEEP=3, 4: pages whose targets of before were filled again, targets tried, filled */
    uint64_t stash_why[4];    /* switches that filled their stash, saved over a kept one, found none kept; user entries saved */
    uint64_t code_protects;   /* pages that became code (every CPU's TLB scanned for writable entries) */
    uint64_t tlb_miss_kind[4]; /* TLB misses: EL0 empty, EL0 other page there, EL1 empty, EL1 other page there */
    uint64_t stash_stale;     /* process switches that found the stash dropped by a TLBI meanwhile */
    uint64_t slow_why[6];
    uint64_t small_pages;     /* of the TLB misses above: the guest maps the page with a granule under 16 KB (4 KB), which the TLB cannot hold */
    struct { uint64_t mb, n; } small_at[8]; /* where (VA >> 20, bit 0 = EL1) the first 8 such regions were */     /* slow accesses by cause: MMIO, code-page write, page end, TLB miss, other, TLB entry there but mismatched */
    uint64_t slow_kind[12];   /* hv_mem_emulate calls by HV_MEM_* kind */
    uint64_t light_kind[4];
    uint64_t light_fail[4];
    uint64_t light_walks;
    uint64_t fast_resumes;
    uint64_t fr_fail[5];    /* SVCs and ERETs that went to their block without the dispatcher */
    uint64_t protect_kind[3]; /* a page becoming code, per CPU: not mapped writable, one entry, scan */
    uint64_t light_region[2]; /* user light fills: in the shared region (0x18..0x28 << 28), elsewhere */
    uint64_t light_site[3];   /* light fills by the kind of branch that missed: RET, BR/BLR, the rest (B/BL to another page, mostly) */
    uint64_t gfill[4];        /* HV_IJC_GLOBAL: fills under the shared salt from hv_ijc_resolve, from the dispatcher; targets turned away
                                 (page not global); walks to find out */
    uint64_t gshare[4];       /* user fills in the shared region, by what this CPU last filled at the VA (gshadow_note in mmu.c) */
    uint64_t gdrop[2];        /* HV_IJC_GLOBAL: shared salt started over; pages of it dropped */
    uint64_t chained_early;   /* exits chained as their block was placed */
    uint64_t chained_far;     /* exits chained out of their B's reach: the stub follows the slot */
    uint64_t chained_next;    /* exits chained to the block placed right after theirs: a NOP, no branch (hv_chain_insn) */
    uint64_t wfe_waits;       /* WFEs that waited on the monitored word in place */
    uint64_t kind_insns[16], kind_words[16]; /* --stats: inline words by instruction kind (HvInsnKind), as translated */
    uint64_t posted_kind[4];
    uint64_t race_kind[3];    /* remote drops that raced: walk under way, cache fill under way, either during the drop */
    uint64_t tlbi_acks, tlbi_free; /* a page or small range dropped from outside: CPUs that had to leave their block first, and CPUs that did not */
    uint64_t race_other_page; /* HV_WALK_LOG: drops not counted as raced, the walks meanwhile being of other pages */  /* TLBIs other CPUs had to do themselves: a page or small range that raced, a big range, the rest (ASID, all) */
    uint64_t range_spared;    /* big user-range TLBIs that needed no cached targets dropped */
    uint64_t code_ijc[3];     /* code changes: no cached target into the page, its VA page's targets dropped, all dropped (HV_IJC_PAGES) */
    uint64_t ijc_reset_kind[4]; /* whole branch-cache drops: user half, kernel half, one process's by TLBI ASID, one process's by a range of 64 MB or more */
    uint64_t kernel_ranges;   /* big kernel-range TLBIs, dropped by range rather than with everything */
    uint64_t klinear[4];      /* HV_KLINEAR: chunks filled; found not linear; looked at page by page (filled or not); dropped one by one (all at once not counted) */
    uint64_t tlb_range_flushes; /* and that dropped only the TLB entries in the range */     /* of hv_ijc_resolve's lookups, ones that walked for the target page */   /* hv_ijc_resolve could not: chaining off/odd target, filters full, no TLB entry, block not made yet */   /* the same for hv_ijc_resolve's fills */
    uint64_t fill_kind[4];    /* ijc fills into an empty slot, over another live salt, over the same salt, over a dead salt */
    uint64_t fill_page[3];    /* fills whose page bookkeeping was known done (HvPerCpu.fill_seen), done; dispatcher fills already in way 0 */
    uint64_t flush_why[8];
    uint64_t flush_after_switch[4];
    uint64_t flush_checked, flush_check_entries, flush_check_bad, flush_check_af; /* HV_SWITCH_FLUSH=2: flushes checked, entries walked, out of date (the flush was done), only the access flag */
    uint64_t flush_skipped;   /* TLBI all here right after a process switch, left out (HV_SWITCH_FLUSH=1) */
    uint64_t flush_skipped_late; /* of them, 20-200 us after the switch at a PC seen within 20 us of one (HV_SWITCH_FLUSH=3) */ /* TLBI all here, by time since this CPU's last TTBR0 change: <2 us, <20 us, <200 us, later */
    struct { uint64_t pc, n; } flush_pc[8]; /* where TLBI all here comes from (first 8 PCs seen) */    /* whole-TLB flushes: TLBI all (local), TLBI all (shared), SCTLR, TTBR1, TCR, MAIR, range of everything, requests overflowed */
    uint64_t reset_why[8];    /* cache drops: full flush, TLBI by ASID, TLBI user VA, TLBI kernel VA, code change, user VA in every ASID (whole user half), keyed filter full, big user range */
    uint64_t why[6];          /* dispatcher entries by cause: chain fill, kick, exception/sysreg, interrupt, cached target, cache miss */
    uint64_t miss_kind[7];    /* cache misses by the branch that missed: RET, BR/BLR, B/BL, conditional, MSR, other, unknown */
    uint64_t translate_ticks, translated_insns, translated_words; /* time spent translating, guest and host code size */
    uint64_t retrans_va, retrans_vapa, retrans_pa, tr_region[3][3]; /* translations of a VA (and VA+PA) translated before: diagnostics */
    uint64_t tr_why[3][6];   /* HV_SEEN_STATS: by the same regions, why (WHY_ in dispatch.c) */
    uint64_t helper[12];      /* by HV_OP_* */
    uint64_t tlb_flushes, fetch_walks, exceptions, interrupts;
    uint64_t wfi, wfi_ticks;  /* WFI exits, host ticks spent asleep */
    /* How each WFI ended: an interrupt was up already, a wakeup left over from while it ran (no interrupt), while
       watching (HV_WFI_SPIN), woken with an interrupt, woken without one, its timer was due, the 10 ms cap. */
    uint64_t wfi_end[7];
    uint64_t wfi_len[8];      /* waits something else ended, by length: under 5 us, 10, 20, 50, 100, 300, 1000, longer */
    uint64_t wake_lat[6];     /* from hv_cpu_wake to a waiting CPU going on: under 2 us, 5, 10, 20, 50, longer */
    uint64_t wake_lat_ticks;
    uint64_t timer_late_ticks; /* how long after its timer was due a waiting CPU went on (wfi_end[5] of them) */
    uint64_t wake_from[3];    /* hv_cpu_wake: by the CPU itself, of a running CPU, of a waiting one (counted by the caller's CPU, or the target's) */
    uint64_t vblanks;         /* refresh events sent to the guest */
    uint64_t host_core[16];   /* a running CPU's host core at its millisecond kicks (pthread_cpu_number_np) */
    uint64_t irq_ack[5];      /* interrupts the guest took: IPIs, virtual timer, physical timer, other PPIs, devices */
    /* HV_JIT_RELEASE: host ticks spent handing an evicted segment's pages (and its block records') back; MB of them the
       kernel zeroed (MADV_ZERO), MB it took the second way (MADV_FREE_REUSABLE, then REUSE), MB it refused both ways */
    uint64_t release_ticks, released_mb, release_reusable_mb, release_refused_mb;
} HvStats;

#define HV_MAX_CPUS 8
_Static_assert(HV_MAX_CPUS <= UINT16_MAX, "HvBlock.maker width");
#define HV_WHINT_MANY (1ull << 63) /* whint: more than three; else up to three TLB codes + 1, 16 bits each */

/* What each CPU has to itself and keeps across hv_cpu_reset (tests copy HvCpu
   structs around, so it lives here, by CPU index): its indirect-branch cache and
   the filters for dropping entries from it, the front cache of blocks, its
   interrupt lines and its wakeup. */
/* A process's user TLB entries, put aside when it is switched out (TTBR0 now
   names another address space) and put back when it comes back, as a TLB
   tagged by ASID keeps them. Any TLBI that could touch the address space
   (here or from another CPU) bumps gen; a stash whose gen moved is dropped. */
#define HV_STASHES 64 /* at most (HV_STASH_N uses fewer); untouched ones cost nothing */
#define HV_STASH_CAP 1024
typedef struct HvTlbStash {
    uint64_t ttbr0;      /* the address space (0: empty); read by other CPUs */
    uint32_t gen;        /* bumped by TLBIs (atomic) */
    uint32_t saved_gen;  /* gen when the entries were saved */
    uint32_t saved_all_gen; /* and HvPerCpu.stash_all_gen */
    uint32_t n;
    uint64_t used;       /* for replacing the least recently saved */
    uint16_t *slot;      /* slot << 2 | table, as user_fills */
    HvTlbEntry *ent;
} HvTlbStash;

/* The counters CPUs bump at every dispatcher entry, helper call, exception, light refill and branch-cache fill, kept
   per CPU in HvPerCpu.hot (one shared HvStats line pulled across cores at each of those): hv_stats_collect adds them
   into HvMachine.stats, under the same names, for the --stats line and the tests. */
#define HV_HOT_ARRAYS(X) X(why, 6) X(helper, 12) X(fr_fail, 5) X(fill_kind, 4) X(light_kind, 4) X(light_region, 2) X(light_fail, 4) X(slow_why, 6) X(tlb_miss_kind, 4) \
    X(wfi_end, 7) X(wfi_len, 8) X(wake_lat, 6) X(wake_from, 3) X(irq_ack, 5) \
    X(light_site, 3) X(gfill, 4) X(gshare, 4) X(gdrop, 2) X(fill_page, 3)
#define HV_HOT_SCALARS(X) X(fast_resumes) X(ijc_fills) X(ijc_light) X(light_walks) X(refills) X(exceptions) X(interrupts) X(fetch_walks) X(wfi) X(wfi_ticks) X(wake_lat_ticks) X(timer_late_ticks)
typedef struct HvHotStats {
#define HV_HOT_A(f, n) uint64_t f[n];
#define HV_HOT_S(f) uint64_t f;
    HV_HOT_ARRAYS(HV_HOT_A)
    HV_HOT_SCALARS(HV_HOT_S)
#undef HV_HOT_A
#undef HV_HOT_S
    struct { uint64_t from, to, spsr; uint32_t kind, el; } elchg[16]; /* debugging: this CPU's last exception entries (kind = type) and ERETs (kind 9) */
    uint32_t nelchg;
} HvHotStats;

/* The generic timer's interrupts, as vmapple wires them (devices/timer.h). */
#define HV_PPI_VTIMER 27
#define HV_PPI_PTIMER 30

typedef struct HvPerCpu {
    /* Interrupt lines into this CPU, driven by the GIC. First and together:
       translated code reads both with one load (HvCpu.lines_ptr). */
    int irq_line, fiq_line;
    const uint8_t *ppi_level; /* the GIC's levels of this CPU's INTIDs 0-31, or NULL */
    uint64_t *ijc;           /* indirect-branch cache tables (cpu->ijc points here) */
    uint64_t ijc_pages[2][1024]; /* hashed bitmap of the user pages any process cached targets in (for all-ASID TLBIs) */
    /* Hashed bitmap of (page, salt) pairs with cached targets: a TLBI for one
       address space drops its entries only if that address space cached
       something in the page. A new salt makes old bits meaningless, so this is
       only cleared (with the whole cache) when it gets an eighth full. */
    uint64_t ijc_keyed[1 << 14];
    uint32_t ijc_keyed_count;
    uint32_t ijc_tables_used; /* bit per flags value whose table was ever filled */
    /* Exactly which (user id, user page) pairs have cached targets: a hash set,
       so unmapping a big range of one address space drops only its code pages'
       entries instead of the whole address space's. Emptied with the user half. */
    uint64_t *ucode;
    uint32_t ucode_count;
    /* Beside each of its entries: the host page the targets were cached from (0: dropped since), and the next entry + 1 of
       the same id; and each id's first entry + 1. Id 0 is the kernel. So one id's pages can be checked against the page
       tables after a TLBI of everything (ijc_reval): cid_epoch is ijc_epoch when the id was last found good. */
    uint64_t *ucode_host;
    uint32_t *ucode_next, *cid_head, *cid_epoch, ijc_epoch;
    /* HV_VMALL_KEEP: a local TLBI VMALLE1 leaves the user ids alone but makes vmall_epoch new; an id whose cid_vmall is not that is
       walked for (the first switch after the TLBI, vmall_next) or dropped at its next switch, before its targets are used again. */
    uint32_t *cid_vmall, vmall_epoch;
    int vmall_next;
    /* HV_VMALL_KEEP=3, 4: beside each (id, page) of the set, up to HV_ADOPT_N of the targets cached there (instruction index
       << 3 | table >> 1, + 1), and the id or kernel generation they were last brought into (ucode_adopt). A process's
       new id after a reset or a TLBI of everything has the id its ASID had under the same table (cid_prev, by asid_last):
       the first fill in a page under the new id, or under a new kernel generation, fills those again the ordinary way,
       through the TLB and the block hash, so a page costs one miss and not one per target (ijc_adopt). */
    uint16_t (*ucode_offs)[8];
    uint32_t *ucode_adopt;
    uint16_t *cid_prev, *asid_last;
    int32_t last_slot[2];
    uint64_t adopt_page;         /* the page just entered by a fill, + 1 (+ 2 for the kernel's), to fill again after it */
    int adopting;
    /* The set's user pages again, by page: chains (slot + 1) of the ids that have targets in it, so that dropping a page for every
       process looks at those and not at every id (HV_PAGE_IDS). Only this CPU follows or changes them. */
    uint32_t *page_head, *page_next;
    uint64_t last_host[2];       /* the host page of last_fill */
    int ijc_low;                 /* EL1 targets at user VAs are cached (early boot): no list has them, so no checking */
    /* Per user id: which 32 MB chunks of its VA (hashed into 256) have cached
       targets, so a TLBI for a big range elsewhere (data, nearly always) drops nothing. */
    uint64_t (*cid_chunks)[4];
    uint64_t last_fill[2];
    /* Per half, the (page ^ salt ^ 1, host page) pairs whose per-page bookkeeping a fill has done since the filters were
       last emptied: the (id, page) set, the keyed filter, ijc_pages and cid_chunks. A fill into one of them skips that
       work, which is the same every time (it touched four tables of 128 KB to 2 MB, three loads that missed the cache).
       Emptied (hv_fill_seen_clear) wherever last_fill is: those are what make the work needed again. Only this CPU. */
    struct { uint64_t key, host; } fill_seen[2][HV_FILL_SEEN];
    /* Per half, hashed by (page ^ salt): which 256-byte pieces of the page have
       cached targets, so dropping a page clears 64 entries per piece instead of
       all 4096. A slot two keys wanted is spoiled (key ~0: scan it all); only
       this CPU empties one again, after clearing its page. */
    struct { uint64_t key, bits; } ijc_hint[2][4096];   /* page ^ salt of the last fill in each half: its filter bits are set already */
    /* Direct-mapped cache in front of the hash, with the VA beside the block so
       a slot holding another block is passed over without reading it. */
    struct { uint64_t va; struct HvBlock *b; } jc[1 << HV_JC_BITS];
    /* WFI sleeps on this; device threads, the GIC and other CPUs signal it. */
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    int wake_pending;            /* 0, HV_WAKE_POSTED, or HV_WAKE_ASLEEP while the CPU sleeps on this word itself (HV_WFI_FUTEX) */
    int cond_waiting;            /* it is about to wait, or waits, on wake_cv */
    int ticking;                 /* its own thread is in m->tick from the dispatcher, which looks at irq_line next */
    uint32_t watch_ticks;        /* how long it watches wake_pending before sleeping now (HV_WFI_ADAPT) */
    uint64_t wake_at;            /* for --stats: when hv_cpu_wake last found it waiting */
    /* Work other CPUs ask of this one (only the owner may touch its TLB and
       branch cache while it runs). Posting bumps req_seq; the owner does the
       work at its next dispatcher entry and publishes ack_seq. */
    pthread_mutex_t req_mu;
    uint32_t req_flags;          /* HV_REQ_* */
    uint32_t nreq;
    struct { uint32_t op1, crn, crm, op2; uint64_t xt; } req[64]; /* TLBIs to apply */
    uint32_t nijc_page;
    uint64_t ijc_page[16];       /* code changed: cached targets to forget (hv_ijc_drop_code_page), queued as req */
    uint64_t req_seq, ack_seq;
    /* active: inside the dispatcher loop (0 while parked: WFI, powered off, at a
       flush barrier). tlb_live: active and not itself waiting for acks, i.e. it
       may be using TLB entries right now. */
    int active, tlb_live;
    /* The global user pages (nG clear: macOS's shared region) it ever mapped, by the low 18 bits of the page number, and
       the lowest and highest. A TLBI that names an ASID drops them for every one (page_global). */
    uint64_t global_pages[1 << 12], global_lo, global_hi;
    /* --stats: the last user fill of each (hashed) VA of the shared region, by which process (user id, ASID), and gshadow_gen
       then, which goes up wherever HV_IJC_GLOBAL's shared salt would start over: so a fill says whether that salt would
       have had the target already (hot.gshare). Touched only while stats are on. */
    struct { uint64_t va; uint32_t cid, asid, gen, pad; } gshadow[1 << 14];
    uint32_t gshadow_gen;
    uint32_t gfill_light;        /* a fill from hv_ijc_resolve (for hot.gfill) */
    uint64_t gwalk_va, gwalk_pa; /* HV_IJC_GLOBAL: the page hv_ijc_resolve just walked for (| 1), and its PA (| 1) if global, else 0 */
    /* The pages it may be running code from, hashed: the executable ones it mapped, of the process that runs (since it was
       switched to) and of the kernel (ever). See may_run. */
    uint64_t ran_user[1 << 10], ran_kernel[1 << 12];
    uint32_t drops_open;         /* CPUs that dropped entries of its TLB from outside and have not seen it leave its block since (hv_tlbi_drop_remote_va) */
    uint32_t ack_waiters;        /* CPUs asleep in hv_cpu_sync waiting for ack_seq to move (HV_SYNC_WAIT) */
    uint32_t quiet_skips;        /* HV_ACK_QUIET: waits for it others gave up because it was quiet (hv_cpu_quiet) */
    uint32_t walk_seq;           /* odd while it walks page tables and fills its TLB (see hv_tlbi_drop_remote_va) */
    uint64_t walk_page[8];       /* the page walk k (walk_seq 2k -> 2k+1) fills, at [k % 8]; HV_WALK_ANY: a process switch */
    uint32_t ijc_seq;            /* odd while it checks a block's mapping in its TLB and caches it (hv_ijc_fill_checked) */
    uint64_t hot_pc;             /* HV_HOT (hv_hot_sample): where the kicker last found it, for the dispatcher to look at; 0: nothing */
    uint32_t hot_due;            /* its turn to be sampled: the block it goes on with after the kick */
    uint32_t hot_look;           /* the last sample was of code that runs a lot: worth finding out where exactly */
    uint32_t hot_rest, hot_back; /* the kicker's: turns until it may look again, and how many after the last look */
    uint32_t hot_held;           /* HV_HOT's kicker has it stopped for a look (thread_get_state), for HV_PHASES */
    uint32_t hot_sig;            /* HV_HOT_SIGNAL: its thread takes HV_LOOK_SIGNAL on a stack of its own (hv_hot_thread), hot_thread */
    pthread_t hot_thread;
    uint32_t thread;             /* its host thread (mach_port_t), for --stats: is a CPU waited for running at all */
    uint8_t phase;               /* for --stats, what a CPU others wait on is doing: HV_PHASE_* */
    HvTlbStash stash[HV_STASHES];
    uint64_t stash_clock;
    uint32_t stash_all_gen;      /* bumped by TLBIs of every address space (atomic) */
    /* Written by this CPU at every dispatcher entry, so on cache lines of their own: when every CPU bumped one
       shared counter (HvStats.blocks, .recent), each entry pulled that line across cores. hv_machine_blocks sums them. */
    uint8_t own_pad0[128];
    uint64_t blocks;             /* dispatcher entries (survives hv_cpu_reset, unlike HvCpu.icount) */
    uint64_t recent[16];         /* the last blocks' pc | el, for crash reports */
    uint32_t nrecent;
    HvHotStats hot;
    /* HV_TLBI_DEFER: what this CPU's broadcast TLBIs still wait for: each CPU's request sequence number to see acknowledged,
       and how many times this CPU counts in that CPU's drops_open (hv_tlbi_drop_over after the wait). Only this CPU's thread. */
    uint64_t pend_seq[HV_MAX_CPUS];
    uint32_t pend_open[HV_MAX_CPUS];
    uint8_t own_pad1[128];
} HvPerCpu;

/* Forget which pages' fill bookkeeping is done, for one half (0 user, 1 kernel): with last_fill = 0 of that half. */
static inline void hv_fill_seen_clear(HvPerCpu *p, int half) {
    for (int i = 0; i < HV_FILL_SEEN; i++) p->fill_seen[half][i].key = 0, p->fill_seen[half][i].host = 0;
}

/* HV_HOT=N: a block found running in N samples of about the last ten seconds is translated again, with what only pays for code that
   runs a lot: HV_SITES, HV_GSITES, HV_REGIONS and HV_STACK are for those alone then (and HV_GROUPS and HV_SUPERBLOCKS when 2).
   Below 0 (testing): every block, the first time it is entered from the dispatcher. See hot.c. */
typedef struct HvHot {
    HvBlock *b;              /* NULL: free */
    uint32_t *code, *first;  /* the second translation, and the one before it */
    uint32_t below;          /* as HvBlock.below, among these (index + 1) */
    uint32_t seen;           /* when it was last found running (seconds, HvMachine.hot_now) */
} HvHot;
#define HV_HOT_MAX 8192
#define HV_HOT_NEVER 0xffffu
#define HV_HOT_COUNTS 4096
#define HV_HOT_SLOTS 16384
#define HV_HOT_PIECE (256u * 1024) /* words: the parts of a block reach each other within it */

enum { HV_WAKE_POSTED = 1, HV_WAKE_ASLEEP = 2 };
enum { HV_PHASE_RUN, HV_PHASE_TRANSLATE, HV_PHASE_HELPER, HV_PHASE_SYNC, HV_PHASE_FLUSH, HV_PHASE_TICK };
#define HV_REQ_TLB_ALL 1u   /* drop the whole TLB and branch cache */
#define HV_REQ_IJC_RESET 2u /* drop the branch cache (code changed) */
#define HV_REQ_SITES 4u     /* drop its sites (HvCpu.sites) */
#define HV_REQ_KSITES 16u   /* drop its kernel sites (HvCpu.ksites, HV_KSITES) */
#define HV_REQ_RET 8u       /* forget its return predictions */

typedef struct HvMachine {
    int locks_initialized;
    HvRam ram[HV_MAX_RAM];
    int nram;
    HvRam *main_ram;     /* the largest region: guest RAM */
    HvMmio mmio[HV_MAX_MMIO];
    int nmmio;

    /* Read on every block entered, branch-cache fill, exception and refill, by every CPU, and written only while they are
       stopped (a flush) or before they start: on lines of their own. Beside counters or anything else CPUs write as they
       run, each of those reads was a cache miss whenever another CPU had written since (on the iPad: every slow access
       wrote stat_slow_mem and access_pc, every translation nblocks and the stats line the dispatcher read). */
    int chain __attribute__((aligned(128))); /* block chaining and the indirect-branch cache are enabled */
    int flush_pending;   /* set by helpers; the dispatcher flushes once the block has left. HV_FLUSH_EVICT: only room is needed */
    int stw_active;
    uint64_t flush_count; /* full flushes and evictions so far (the dispatcher's lookup looks for one meanwhile) */
    int stats_interval;  /* seconds between --stats lines, 0 = off */
    /* --stats diagnostics that cost real work as the guest runs (an extra page walk per slow access that missed the
       TLB and per lookup miss, a walk of the whole block hash at every stats line): 1 unless HV_STATS_DEEP=0. */
    int stats_deep;
    int big_lock_on;
    int hot;                 /* HV_HOT as of the last full flush */
    int anyva;               /* HV_ANYVA as of the last full flush: a knob set live must not change the kind of blocks still in use */
    int regions;             /* HV_REGIONS, likewise */
    int stack;               /* HV_STACK, likewise */
    int kstack;              /* HV_KSTACK, likewise */
    int klinear;             /* HV_KLINEAR, likewise: EL1 loads look in HvCpu.klinear first (and refills fill it) */
    int short_exits;         /* HV_SHORT_EXITS, likewise */
    int tlbi_defer;          /* HV_TLBI_DEFER, likewise: a broadcast TLBI is waited for at the next DSB (sysreg.c, hv_tlbi_drain) */
    int ksites;              /* HV_KSITES, likewise: a sum of HV_KSITES_* */
    int sites;               /* HV_SITES, likewise */
    int gsites;              /* HV_GSITES, likewise; only with sites */
    int memstat;             /* HV_MEMSTAT, likewise (memstat.h): then the three above and regions are 0 */
    int site_stack;          /* HV_SITE_STACK, a sum of HV_SITE_STACK_*; only with sites */
    uint64_t stop_pc;    /* tests: leave the dispatcher when pc reaches this */
    void (*stop_hook)(HvCpu *cpu); /* debugging: call this there instead of leaving */
    uint64_t stop_pc2;   /* debugging: a second such place */
    uint32_t jit_gen;    /* full flushes so far, as blocks see them (HV_JIT_POISON checks) */
    int gen_checks;
    int trace;           /* print every block entered */
    int log;             /* 1: unknown sysregs, undefined instructions, unmapped accesses; 2: also every exception */
    int slow_mem;        /* tests: send every load and store through hv_mem_emulate */
    uint64_t watch_va;   /* debugging: log every write that touches this guest VA (0: off) */
    uint64_t watch_pa;   /* debugging: the same by physical address */

    HvJitRegion jit __attribute__((aligned(128))); /* from here on, jit.used and nblocks first, written as the CPUs run */
    size_t jit_clean;            /* words from here to the region's end hold no code (zeros); 0: all of it, never used */
    HvBlock *hash[HV_BLOCK_HASH];
    HvBlock *blocks;
    int nblocks;
    uint32_t max_blocks, max_slots; /* sized from the JIT region (machine.c) */

    void *gic;
    /* Devices: called between blocks every so often and while the CPU waits.
       Returns the host time (mach_absolute_time units) of the next timer event, or 0. */
    uint64_t (*tick)(struct HvMachine *m, HvCpu *cpu);
    /* Timer-only tick (no device lock or device polling): called immediately on timer MSR writes. */
    uint64_t (*timer_tick)(struct HvMachine *m, HvCpu *cpu);
    void *tick_opaque;
    /* GIC CPU interface system registers (ICC_*_EL1), reg = op0:op1:CRn:CRm:op2. */
    uint64_t (*icc_read)(struct HvMachine *m, HvCpu *cpu, uint32_t reg);
    void (*icc_write)(struct HvMachine *m, HvCpu *cpu, uint32_t reg, uint64_t v);

    /* Account compatibility (host/legacy_vmm.c): the one instruction in XNU's
       vmm-present sysctl handler whose answer account/activation/cloud processes
       receive. Set before CPUs start and never changed while they run. */
    int (*compat_match)(HvCpu *cpu, uint64_t pc);
    void (*compat_apply)(HvCpu *cpu);
    uint64_t compat_pc;          /* verified handler site, 0 until seen */
    uint32_t compat_proc_comm;   /* kernel profile's proc command offset */

    /* Written as the CPUs run (every slow access, every translation, counters): on lines of their own, apart from what
       is only read then. */
    uint64_t stat_slow_mem __attribute__((aligned(128))); /* hv_mem_emulate calls */
    uint64_t access_pc;  /* guest PC of the load/store being emulated, for logs */
    uint64_t switch_flush_pc[4]; /* HV_SWITCH_FLUSH=3: PCs of the TLBI VMALLE1s seen within 20 us of a TTBR0 change (xnu's pmap switch) */
    HvStats stats;
    uint32_t next_site[2];   /* the next entry in HvCpu.sites for a read, for a write: they go round, each in its part */
    uint32_t next_ksite[2][2]; /* the same for HvCpu.ksites, by TLB table (1, 2) */
    uint32_t next_ssite[2];  /* HV_SITE_STACK: the same for the stack's part of each */
    /* HV_HOT (hot.c), all under tr_mu. Every segment of the code cache begins with an arena for the second translations of its own
       blocks, so that both go at once when it is taken back, and each is in reach of the other's branches. */
    uint32_t *hot_map;       /* per 4 KB of the code cache: the last block placed there, + 1 (in an arena: the last HvHot) */
    HvHot *hots;
    uint32_t hot_next;       /* where to look for a free one */
    struct { uint32_t lo, hi, piece; } hot_room[HV_JIT_MAX_SEGS]; /* what is free in each arena's current piece */
    struct { HvBlock *b; uint32_t n, at; } hot_count[HV_HOT_COUNTS]; /* samples lately, halved every 8 seconds */
    uint32_t *hot_slots, nhot_slots; /* the exits of second translations: these follow when their target gets one too */
    uint16_t site_owner[HV_SITES]; /* the HvHot (+ 1) that has the entry; 0: free (atomic) */
    uint32_t site_hand[2];
    uint32_t hot_now;        /* seconds */
    struct { uint64_t samples, hot, cold, made, no_room, no_site, taken_back, gone, moved, retry, looks, signalled; } hot_stats;
    uint64_t *slots;         /* chainable exits' targets (0: not chained) */
    uint32_t *slot_site;     /* JIT word offset + 1 (0: NULL) of the B chaining rewrites */
    uint32_t *slot_stub;     /* JIT word offset + 1 (0: NULL) of that B's stub while unchained */
    uint32_t *slot_cond;     /* JIT word offset + 1 (0: NULL) of conditional branch retargeted by chaining */
    /* Exits to another page (see put_branch_exit): the host addend the target
       page's TLB entry must hold for the exit to go straight to the chained
       block (a same-page exit: its own physical page | 1, once it is placed), and once chained, the target's physical page
       (| 1) so that invalidating its code can unchain it. Doubly linked on HvRam.xhead
       through slot_xnext/slot_xprev (slot + 1, 0 at the ends) for O(1) removal on eviction. */
    uint64_t *slot_xa, *slot_xpa;
    uint32_t *slot_xnext, *slot_xprev, nxchained;
    /* Incoming chain list per target JIT segment (slot_tseg = seg + 1 when chained, 0 otherwise)
       and per-source-segment owned slot lists, so evicting one segment is O(segment). */
    uint8_t *slot_tseg;
    uint32_t *slot_tprev, *slot_tnext;
    uint32_t tseg_head[HV_JIT_MAX_SEGS];
    uint32_t *seg_slots[HV_JIT_MAX_SEGS];
    uint32_t seg_slots_len[HV_JIT_MAX_SEGS], seg_slots_cap[HV_JIT_MAX_SEGS];
    uint32_t slot_trash_head; /* lock-free singly linked list through slot_xnext for aborted/discarded translations */
    uint32_t nslots;         /* slots ever handed out since the last full flush (may run past max_slots) */
    /* Slots freed when a code-cache segment was taken back (their exits went with it), handed out again before new
       ones: slot_free[slot_take++] while slot_take < nslot_free. Only changed with every CPU stopped. */
    uint32_t *slot_free, nslot_free, slot_take;
    /* Fixed-size chunks inside m->blocks assigned per JIT segment so eviction only drops one segment's chunks. */
    uint32_t block_chunk, nblock_chunks, free_chunk_head;
    uint16_t *chunk_len, *chunk_seg;
    uint32_t *chunk_next;
    uint32_t seg_chunk_head[HV_JIT_MAX_SEGS], seg_chunk_tail[HV_JIT_MAX_SEGS];
    uint32_t *hash_seen;     /* HV_BLOCK_HASH / 32 bitmap used during eviction to unlink each bucket once */
    HvCpu *cpu;              /* CPU 0: the one that polls devices */
    HvCpu *cpus[HV_MAX_CPUS]; /* every CPU, so device and invalidation code can ask them to leave */
    int ncpus;
    int watchers;            /* CPUs watching for a wakeup instead of sleeping (HV_WFI_ADAPT) */
    int kicker_resting;      /* the 1 ms kicker sleeps until a CPU runs again (HV_KICK_REST) */
    HvPerCpu percpu[HV_MAX_CPUS];
    /* With more than one CPU, only the holder of this runs guest code (a fair
       ticket lock, handed over at every kick and while a CPU sleeps). */
    /* Devices, the GIC and the ICC registers: one CPU at a time (recursive). */
    pthread_mutex_t dev_mu;
    /* Translating and inserting blocks, the JIT region and the slots. */
    pthread_mutex_t tr_mu;
    /* Stopping every CPU to flush all translations. */
    pthread_mutex_t stw_mu;
    pthread_cond_t stw_cv;
    pthread_mutex_t big_mu;
    pthread_cond_t big_cv;
    uint64_t big_next, big_serving;
    /* --profile: host PCs of the CPU thread sampled every millisecond, drained by the stats line. */
    uint64_t *prof;
    uint32_t prof_head, prof_tail;
    /* The host counter when the machine started: every CPU's CNTVOFF, so the guest's virtual counter (its
       mach_absolute_time) starts near 0 as on a Mac or under Virtualization.framework. With the host's own
       count (days of uptime) macOS 12 took the user as idle for that long and put itself to sleep while
       still starting up: its window server never drew. */
    uint64_t cntvoff;
} HvMachine;

static inline uint32_t hv_block_hash(uint64_t va, uint64_t pa, uint32_t flags) {
    uint64_t h = (va >> 2) ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ flags;
    return (uint32_t)(h ^ (h >> 29)) & (HV_BLOCK_HASH - 1);
}

/* Lock-free: blocks are only added (release store) until a flush or an eviction, which stop every CPU. */
static inline HvBlock *hv_block_find(HvMachine *m, uint32_t h, uint64_t va, uint64_t pa, uint32_t flags, uint32_t gen) {
    for (HvBlock *b = __atomic_load_n(&m->hash[h], __ATOMIC_ACQUIRE); b; b = __atomic_load_n(&b->next, __ATOMIC_ACQUIRE))
        if (b->va == va && b->pa == pa && b->flags == flags && b->gen == gen) return b;
    return NULL;
}

/* The code cache's ring as the knobs have it; only while it is empty. */
void hv_jit_layout(HvMachine *m);
/* HV_HOT. The kicker, before it kicks: one running CPU is to be sampled, a different one each time. */
void hv_hot_sample(HvMachine *m);
/* That CPU, in the dispatcher: a sample found it at host address pc, the block it goes on with; or (exact) in
   the middle of code that runs a lot, which is enough. May translate the block again. */
void hv_hot_sampled(HvCpu *cpu, const uint32_t *pc, int exact);
/* The CPU's own thread, as it starts running guest code (on) and stops: whether a look may be a signal (HV_HOT_SIGNAL). */
void hv_hot_thread(HvCpu *cpu, int on);
/* tr_mu held: a block was placed; and with every CPU stopped: a segment's code goes, or all of it. */
void hv_hot_placed(HvMachine *m, HvBlock *b);
void hv_hot_evicted(HvMachine *m, uint32_t seg);
void hv_hot_reset(HvMachine *m);
HvBlock *hv_hot_block_at(HvMachine *m, const uint32_t *pc);
int hv_machine_init(HvMachine *m, size_t jit_bytes);
/* The same with JIT memory the host provides (iOS: the region a debugger granted and its writable alias). */
int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes);
void hv_machine_free(HvMachine *m);
int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly);
uint64_t hv_machine_blocks(const HvMachine *m); /* dispatcher entries so far, every CPU */
void hv_stats_collect(HvMachine *m); /* every CPU's HvPerCpu.hot and block count into m->stats */
int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name);

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa);
/* Diagnostics: the block whose code starts at or before host address pc (nearest), or NULL. */
HvBlock *hv_block_at(HvMachine *m, const uint32_t *pc);
void hv_reset_block_chunks(HvMachine *m);

static inline uint32_t hv_jit_seg_of(const HvMachine *m, const uint32_t *p) {
    if (!m->jit.seg_words || !p || p < m->jit.base) return 0u;
    size_t seg = (size_t)(p - m->jit.base) / m->jit.seg_words;
    return seg < HV_JIT_MAX_SEGS ? (uint32_t)seg : 0u;
}

static inline uint32_t hv_slot_enc(const HvMachine *m, const uint32_t *p) {
    return p ? (uint32_t)(p - m->jit.base) + 1u : 0u;
}

static inline uint32_t *hv_slot_dec(const HvMachine *m, uint32_t enc) {
    return enc ? m->jit.base + (enc - 1u) : NULL;
}

/* HV_SHORT_EXITS. An exit's stub is then `adr x7, data; b shared; data: slot | HV_SHORT_* flags, the target's VA (two words)`,
   and after it, for one to another page, `adr x7, data; b lookup`: where to when the page is not mapped as it was. The two
   shared ways (HV_EXITS_CHAIN, HV_EXITS_LOOKUP, a load and a BR each) are in every chunk of code, before a number of far
   jumps, `ldr x15, to; br x15; to`: a chained exit whose target is out of a B's reach gets one, so that the CPU can tell them
   apart. All are written with the chunk, before anything leads there: chaining changes `to`, which is data, and then the
   exit's B. One no exit has goes to itself, so a CPU that sees the new B but not yet the new `to` looks again. */
#define HV_SHORT_SLOT 0xffffffu
#define HV_SHORT_TABLE 24          /* bits 27..24: the block's flags, for the lookup */
#define HV_SHORT_ANYVA (1u << 31)  /* the target is relative to cpu->page_va */
enum { HV_EXITS_CHAIN = 0, HV_EXITS_LOOKUP = 2, HV_EXITS_N = 4 /* far jumps here */, HV_EXITS_HAND, HV_EXITS_STAMP, HV_EXITS_STAMP2, HV_EXITS_MAPS /* two bitmaps: taken, dead */ };
uint32_t hv_exits_words(size_t chunk);                                /* room for them in a chunk of so many words */
void hv_exits_make(HvMachine *m, uint32_t *at, uint32_t words);
uint32_t *hv_exits_of(const uint32_t *stub);                          /* those of the chunk an exit is in, by its stub; or NULL: another kind of stub */
/* An exit in the chunk with these is chained to code out of its reach: where its B goes, a far jump of its own, or NULL (tr_mu held). */
uint32_t *hv_far_jump(HvMachine *m, uint32_t *exits, const uint32_t *code);
/* That exit is unchained, its B about to be rewritten: the far jump is free, at once if no CPU runs translated code. */
void hv_far_free(HvMachine *m, const uint32_t *site, const uint32_t *stub, int stopped);

static inline void hv_slot_tlist_insert(HvMachine *m, uint32_t tseg, uint32_t idx) {
    uint32_t old_head = m->tseg_head[tseg];
    m->slot_tnext[idx] = old_head;
    m->slot_tprev[idx] = 0;
    if (old_head) m->slot_tprev[old_head - 1] = idx + 1u;
    m->tseg_head[tseg] = idx + 1u;
    m->slot_tseg[idx] = (uint8_t)(tseg + 1u);
}

static inline void hv_slot_tlist_unlink(HvMachine *m, uint32_t idx) {
    uint8_t ts = m->slot_tseg[idx];
    if (!ts) return;
    uint32_t tseg = (uint32_t)(ts - 1u);
    uint32_t prev = m->slot_tprev[idx], next = m->slot_tnext[idx];
    if (prev) m->slot_tnext[prev - 1] = next;
    else if (m->tseg_head[tseg] == idx + 1u) m->tseg_head[tseg] = next;
    if (next) m->slot_tprev[next - 1] = prev;
    m->slot_tseg[idx] = 0;
    m->slot_tprev[idx] = 0;
    m->slot_tnext[idx] = 0;
}

static inline void hv_slot_xlist_insert(HvMachine *m, HvRam *ram, uint64_t pg, uint32_t idx) {
    uint32_t old_head = ram->xhead[pg];
    m->slot_xnext[idx] = old_head;
    m->slot_xprev[idx] = 0;
    if (old_head) m->slot_xprev[old_head - 1] = idx + 1u;
    ram->xhead[pg] = idx + 1u;
    m->nxchained++;
}

static inline void hv_slot_xlist_unlink(HvMachine *m, uint32_t idx) {
    uint64_t xpa = m->slot_xpa[idx];
    if (!xpa) return;
    HvRam *ram = hv_ram_lookup(m, xpa & ~1ull);
    if (ram) {
        uint64_t pg = (xpa - ram->pa) >> HV_TLB_PAGE_BITS;
        uint32_t prev = m->slot_xprev[idx], next = m->slot_xnext[idx];
        if (prev) m->slot_xnext[prev - 1] = next;
        else if (pg < ram->npages && ram->xhead[pg] == idx + 1u) ram->xhead[pg] = next;
        if (next) m->slot_xprev[next - 1] = prev;
        m->nxchained--;
    }
    m->slot_xpa[idx] = 0;
    m->slot_xnext[idx] = 0;
    m->slot_xprev[idx] = 0;
}

static inline void hv_slot_trash_push(HvMachine *m, uint32_t idx) {
    uint32_t h = __atomic_load_n(&m->slot_trash_head, __ATOMIC_RELAXED);
    do {
        m->slot_xnext[idx] = h;
    } while (!__atomic_compare_exchange_n(&m->slot_trash_head, &h, idx + 1u, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
}

/* Drop the translations made from the RAM page holding pa (it was written, or the guest invalidated it). */
void hv_invalidate_code(HvMachine *m, uint64_t pa);
void hv_ret_clear(HvCpu *cpu);
int hv_ic_ivau_drops(void);
/* Settings that say how to translate or wait, to compare ways of doing it in one running guest
   ("knob NAME VALUE" in HV_INPUT_FILE; a new way starts from an empty code cache). Each starts
   from the environment variable named in hv_knob_names. */
enum { HV_K_NO_RAS, HV_K_SUPERBLOCKS, HV_K_GROUPS, HV_K_WFI_SPIN, HV_K_FLUSH, HV_K_TEST1, HV_K_TEST2, HV_K_TEST3, HV_K_TLBT, HV_K_JITCAP, HV_K_RECHECK, HV_K_SYNCWAIT, HV_K_SWITCHFLUSH, HV_K_RANGEDROP, HV_K_MOVIMM, HV_K_PREDSTAT, HV_K_WALKLOG, HV_K_HOIST, HV_K_IJCPAGES, HV_K_DNSPROXY, HV_K_FLUSHALL, HV_K_JITSEGS, HV_K_FASTEXC, HV_K_REGIONS, HV_K_STACK, HV_K_SITES,
    HV_K_WFI_EXACT, HV_K_WFI_FUTEX, HV_K_WFI_ADAPT, HV_K_WFI_CAP, HV_K_GIC_NARROW, HV_K_KICK_REST, HV_K_VBLANK_DUE, HV_K_STASHN, HV_K_REVAL, HV_K_TLBIEXACT, HV_K_ALLASID, HV_K_ANYVA, HV_K_TLBIACK, HV_K_GSITES, HV_K_SITESTAT, HV_K_HOT, HV_K_HOTKEEP, HV_K_PAGEIDS, HV_K_MEMSTAT, HV_K_PHASES, HV_K_KSTACK, HV_K_NOCOPIES, HV_K_SHORTEXITS, HV_K_IJCWAY1, HV_K_HOTSIGNAL, HV_K_HOTFULLSEG, HV_K_KSITES, HV_K_SITESTACK, HV_K_ACKQUIET, HV_K_JITRELEASE, HV_K_MEMMAP, HV_K_IJCGLOBAL, HV_K_KLINEAR, HV_K_VMALLKEEP, HV_K_TLBIDEFER, HV_K_SITEROT, HV_K_COUNT };
/* HV_GSITES, a sum of: what has a site (HvCpu.sites) as single loads do with HV_SITES. */
/* PLAIN: groups (those of the two above) have one outside HV_REGIONS too, with HV_GROUPS alone. */
enum { HV_GSITES_LOAD_GROUPS = 1, HV_GSITES_STORE_GROUPS = 2, HV_GSITES_STORES = 4, HV_GSITES_PAIRS = 8, HV_GSITES_PLAIN = 16 };
/* HV_KSITES, a sum of: what of the kernel's code has a site (HvCpu.ksites). Loads and stores off SP take HV_KSTACK's way first. */
enum { HV_KSITES_LOADS = 1, HV_KSITES_STORES = 2, HV_KSITES_PAIRS = 4, HV_KSITES_GROUPS = 8 };
/* HV_SITE_STACK: whose sites come from the stack's part (HV_SITES_STACK_READ) */
enum { HV_SITE_STACK_SP = 1, HV_SITE_STACK_FP = 2, HV_SITE_STACK_ONLY = 4, HV_SITE_STACK_REGS = 8 }; /* ONLY: in code HV_HOT has not translated
   again (all code without it), those alone have sites. With HV_HOT and either of the others, code translated once has them for those
   anyway. REGS: with ONLY, loads and stores at a register offset ([xN, xM]) have them too, in the others' part */
/* HV_FAST_EXC, a sum of: SVC and ERET through the light helper; the virtual timer's registers too; a timer found due
   at an exception or return raised at once. */
enum { HV_FASTEXC_EXC = 1, HV_FASTEXC_TIMER = 2, HV_FASTEXC_DUE = 4 };
extern int hv_knob[HV_K_COUNT];
extern int hv_no_fast_resume; /* HV_NO_FAST_RESUME: every exception and return goes through the dispatcher */

/* HV_ANYVA: one translation for every address a page of user code is mapped at. ASLR slides dyld and the program itself
   anew in each process, and with blocks keyed by VA every process translated the same physical code again (half of all
   translations while a shell spawns commands). Such a block's va is its offset in its 16 KB page and every address in it
   is relative to that page; cpu->page_va says where the page is mapped, and is set on each way into one:
     - the dispatcher, and C that names the next block (hv_ijc_resolve, fast_resume): in C;
     - a hit in the indirect-branch cache: the entry leads to HV_ANYVA_ENTRY words before the block, which take the
       page from x15, the tag (VA ^ salt; user salts are bits 63..48 only);
     - a predicted return: the code after the call takes it from x30 (put_call);
     - another block of the same page: it is right already;
     - a direct branch to another page: the exit sets it once the check that the page is mapped there passes
       (put_branch_exit; HV_ANYVA=1: none of these are chained, they go through the branch cache).
   Whether a page's code is translated so depends on the VA page alone, so blocks chained in a page are of one kind.
   Not the shared region (one address in every process) nor the kernel. */
#define HV_ANYVA_ENTRY 2
#define HV_PAGE_OFF ((1ull << HV_TLB_PAGE_BITS) - 1)
static inline int hv_anyva(const HvMachine *m, uint64_t va, uint32_t flags) {
    if ((flags & HV_BLOCK_EL1) || va >> 48 || va - 0x180000000ull < 0x180000000ull || !m->anyva || !m->chain || m->trace) return 0;
    return ((va ^ m->stop_pc) & ~HV_PAGE_OFF) && ((va ^ m->stop_pc2) & ~HV_PAGE_OFF); /* a stop is at a VA */
}

int hv_knob_set(HvMachine *m, const char *name, int value);
/* Debugging (HV_WATCH): which pages keep losing their translations. */
extern uint32_t *hv_smc_counts;
extern uint64_t *hv_smc_last;
extern uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;
/* A device wrote guest memory directly: translations made from it are out of date. Any thread. */
void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len);
HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa);
/* Host pointer for `len` bytes of guest RAM at pa, or NULL. */
void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len);

/* Physical accesses from C (page-table walks, devices doing DMA, slow paths). */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len);
int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len);

void hv_cpu_reset(HvCpu *cpu, HvMachine *m); /* CPU 0 */
void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index);
/* The CPU this thread runs (NULL outside the dispatcher: tests, devices). */
extern __thread HvCpu *hv_self;
void hv_dev_lock(HvMachine *m);
void hv_dev_unlock(HvMachine *m);
/* Ask another CPU to apply a TLBI (or HV_REQ_* work); returns the sequence to wait for. */
uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt);
uint64_t hv_cpu_post(HvCpu *target, uint32_t flags);
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v);
/* On cpu's own thread: code changed in a page cached as branch targets at VA page v (| 2), or v = 1 (none):
   forget the return predictions and those targets (mmu.c). */
void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v);
/* Wait until target has done everything up to seq (or is parked, and will before it runs). */
void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq);
extern __thread int hv_sync_src; /* why this thread's hv_cpu_sync waits, for --stats: 0 a TLBI, 1 a page becoming code */
/* HV_ACK_QUIET: around work in the dispatcher that holds no translation another CPU's TLBI could make stale (translating
   a block, ticking devices), a CPU is quiet: others need not wait for its ack. hv_cpu_quiet returns what to pass to
   hv_cpu_loud, which returns whether a wait was given up meanwhile (then what was looked up before must be again). */
uint32_t hv_cpu_quiet(HvCpu *cpu);
int hv_cpu_loud(HvCpu *cpu, uint32_t was);
/* The owner: do what other CPUs asked. */
void hv_cpu_process_requests(HvCpu *cpu);
void hv_cpu_ack_wake(HvCpu *cpu);
void hv_big_lock(HvMachine *m);
void hv_big_unlock(HvMachine *m);
/* Let a waiting CPU run (the lock is held again on return). */
void hv_big_yield(HvMachine *m);
/* Make every CPU leave its block at the next exit. */
void hv_machine_kick_all(HvMachine *m);
/* Publish a terminal reason, then wake all CPUs, including CPU_OFF waits.
   A later host stop must not overwrite the guest's shutdown/panic reason. */
void hv_machine_halt(HvMachine *m, enum HvHaltReason reason);
/* Wake one CPU out of WFI (and make it leave its block). */
void hv_cpu_wake(HvCpu *cpu);
/* The kernel's compare-and-wait on a 32-bit word: sleep while *addr == value, at most timeout_us (0: no limit). */
void hv_word_wait(void *addr, uint32_t value, uint32_t timeout_us);
void hv_word_wake(void *addr);
/* The 1 ms kicker: sleep until a CPU runs, if none does. */
void hv_kicker_rest(HvMachine *m, const _Atomic int *stop);
void hv_kicker_go(HvMachine *m);
/* Make it leave its block at the next checked exit, without waking it from WFI. */
void hv_cpu_kick(HvCpu *cpu);

/* From any thread: device work is waiting for the CPU thread's tick. Makes a
   running block leave and ends a WFI sleep. */
void hv_machine_wake(HvMachine *m);

#endif
