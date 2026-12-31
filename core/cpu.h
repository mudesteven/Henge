#ifndef HENGEVM_CPU_H
#define HENGEVM_CPU_H

#include <stddef.h>
#include <stdint.h>

struct HvMachine;

enum HvHaltReason {
    HV_HALT_NONE, HV_HALT_SHUTDOWN, HV_HALT_RESET, HV_HALT_HOST, HV_HALT_PANIC,
    HV_HALT_SAVE /* stopped to be saved (instant resume): it can run on, or be saved and resumed later */
};

/* One software TLB entry, as C sees it (the stashes keep these). host = guest VA + addend. The exec tag
   is the guest VA of the 16 KB page (hv_exec_key). The read and write tags are that minus HV_TLB_ADJ, so
   translated code checks "same page, and the access ends in it" for any access
   of up to 16 bytes with one subtract and shift: VA - tag = offset + 15 must
   be below 16 KB. (An access in a page's last 15 bytes takes the slow path.)
   Invalid tags are HV_TLB_INVALID here; what is in the arrays instead, so that no address passes, is hv_tlb_empty's.
   In the HvCpu an entry is kept in three pieces, by what translated code reads together (see tlb_r). */
typedef struct HvTlbEntry {
    uint64_t read_tag;
    uint64_t write_tag;
    uint64_t exec_tag;
    int64_t addend;
} HvTlbEntry;

/* What a load (tlb_r) or a store (tlb_w) looks at: its tag and the addend, 16 bytes, so a 128-byte
   cache line holds eight neighbouring pages'. */
typedef struct HvTlbHalf {
    uint64_t tag;
    int64_t addend;
} HvTlbHalf;

/* HV_SITES: the page a user load last found its address in, for one check with no TLB lookup before the access; with HV_GSITES
   a group's first access, a store and a pair too. Copies of entries of TLB table 0 (read ones; write ones for a store or a group with
   one in it), made and used by translated code and dropped (all at once) only by their own CPU:
   - when an entry of that table goes or changes, by whatever makes it do so (hv_tlb_set, hv_site_drop);
   - when another CPU dropped one from outside: it asks (HV_REQ_SITES) and waits, as it must for the entry (hv_tlbi_drop_remote_va);
   - an entry that only gave way to another page's in its slot leaves its copies, which are still right. From then on
     sites_loose has the page's bit (hv_site_bits), and a TLBI of a page with that bit may be about one of them;
   - when a page the CPU has had a write entry for becomes code, that entry still there or not (settle_code_page).
   page is the page's number, VA >> 14 with the VA's top byte: its own top 14 bits are 0, so no address's is HV_TLB_INVALID, which
   stands for none. (Were it an address, one of the guest's would match whatever stood for none.) */
typedef struct HvSite { uint64_t page; int64_t addend; } HvSite;
/* As many as a load reaches from the HvCpu, with the TLB's first entries: a larger table takes one more instruction before each access,
   which cost 2-5%. Given out in turn: two instructions that run at the same time and share one take it from each other every time. */
#define HV_SITES 1887 /* 1888 until HV_TLBI_DEFER took the last one's 16 bytes (HvCpu.tlbi_pend) */
/* The first ones are for what reads, the rest for what writes. Never one for both: a page that a load found may be read-only, or have
   code in it, and a store that finds it remembered asks no more. */
#define HV_SITES_READ 1248
/* HV_SITE_STAT: how often a site did not have its page (counted by translated code, on that way only), and how often that was because
   another site had the entry meanwhile: whether the entries are too few for what runs. by: whose each is, the number of the round in
   which it was given out. */
typedef struct HvSiteStat { uint64_t misses, taken, drops, empty, switches; uint16_t by[HV_SITES]; } HvSiteStat; /* empty: of the misses, at a
   dropped site; switches: of the drops, at a process switch. HvCpu.site_checks counts every check (with this knob on only) */
/* HV_SITE_STACK: what reads or writes off SP or x29 (the stack and its frames, nearly always one page) takes its site from the last
   ones of each part, which go round apart: these share theirs with each other alone, mostly in the same page, and leave the rest
   to what goes everywhere. */
#define HV_SITES_STACK_READ 128
#define HV_SITES_STACK_WRITE 64
/* HV_KSITES: the same for the kernel (HvCpu.ksites), copies of entries of TLB tables 1 and 2 for pages of the kernel's half alone
   (VA bit 55), so that what only drops user entries (a process switch, a TLBI of user pages) leaves them. Out of a load's reach
   from the HvCpu: one ADD more before each. By table (1, then 2: PAN), each with its reads first. Dropped all at once, as the
   user's are, by ksites_used and ksites_loose (hv_ksite_drop); everything that drops every site drops these too. */
#define HV_KSITES_TABLE 1024
#define HV_KSITES_READ 640
#define HV_KSITES (2 * HV_KSITES_TABLE)
#define HV_CPU_KSITES 0x406000
/* HV_KLINEAR (HvCpu.klinear): chunks of 1 << HV_KLINEAR_BITS bytes, a 16 KB granule's level 2 block; as many as the
   bits above that up to 31 name. Reached with one ADD of the 4 KB and a load, as ksites are. */
#define HV_KLINEAR_BITS 25
#define HV_KLINEAR_SLOTS 128
#define HV_CPU_KLINEAR 0x405200

/* exec_tag is the page's VA and its addend in one word: a block chained across pages checks
   the mapping is what it was with one comparison. Given the addend it gives the VA back. */
static inline uint64_t hv_exec_key(uint64_t page_va, int64_t addend) {
    return page_va ^ ((uint64_t)addend >> 20 | (uint64_t)addend << 44);
}

#define HV_TLB_PAGE_BITS 14
#define HV_TLB_ADJ 15
#define HV_TLB_INVALID 0x8080808080808080ull /* what memset(0x80) leaves */
_Static_assert(HV_TLB_INVALID >> (64 - HV_TLB_PAGE_BITS) != 0, "no page has the number that stands for none");
#define HV_TLB_BITS 14 /* 16384 entries per EL: 256 MB of 16 KB pages (xnu's working set overflowed 64 MB) */
#define HV_TLB_SIZE (1u << HV_TLB_BITS)
/* An entry's code: table << HV_TLB_BITS | slot (tables: 0 EL0, 1 EL1, 2 EL1 with PAN). */
#define HV_TLB_CODES (3u << HV_TLB_BITS)
#define HV_TLB_W_OFF (HV_TLB_CODES * 16u) /* from tlb_r to tlb_w */
#define HV_TLB_X_OFF (HV_TLB_CODES * 32u) /* from tlb_r to tlb_x */
#define HV_TLB_BYTES (HV_TLB_CODES * 40u)
#define HV_IJC_TABLES 16
#define HV_GROUP_TRIES 16
#define HV_RET_BITS 13 /* entries in a return table */
#define HV_RET_TAB_BYTES ((1u << HV_RET_BITS) * 16)
#define HV_CPU_TLB 0x7c00
#define HV_CPU_RET_TAB 0x205000 /* just past the TLB */
/* HV_IJC_GLOBAL: the salt for a user target, by its VA's 512 MB piece ((va >> 29) & 127: the first 64 GB, all of a
   process's VA unless it asked for more). Every entry is ijc_salt[0], but those of the shared region's pieces
   (0x180000000-0x27fffffff) when the knob is on: those hold the CPU's shared salt (ijc_gcid), one for every process. */
#define HV_CPU_IJC_RSALT 0x1f0000
#define HV_IJC_RSALT_SHIFT 29
#define HV_IJC_RSALTS 128
#define HV_IJC_GLO 12 /* the shared region's pieces: 12..19 */
#define HV_IJC_GN 8

/* Guest CPU state. While a translated block runs, host x28 points here and the
   guest's x0..x17, x19..x27, x29 and x30 live in the same host registers.
   Guest x18, x28 and SP stay in this struct: Darwin reserves host x18, and the
   translator owns host x28 and the host SP. */
typedef struct HvCpu {
    /* Fixed layout: translated code and host/enter.S address these by offset. */
    uint64_t x[31];          /* 0x000 */
    uint64_t sp;             /* 0x0f8: the guest SP for the current EL and SPSel */
    uint64_t pc;             /* 0x100 */
    uint64_t nzcv;           /* 0x108: N, Z, C, V in bits 31..28 */
    uint64_t exit_routine;   /* 0x110: host address blocks branch to when they leave */
    uint64_t spill[4];       /* 0x118: host scratch registers saved around a rewrite */
    uint32_t exit_reason;    /* 0x138 */
    uint32_t exit_insn;      /* 0x13c */
    __uint128_t v[32];       /* 0x140 */
    uint64_t fpcr;           /* 0x340 */
    uint64_t fpsr;           /* 0x348 */
    uint64_t helper_routine; /* 0x350: hv_helper_entry */
    uint64_t helper_ret;     /* 0x358: where hv_helper_entry returns into the block */
    /* System registers translated code reads and writes directly. */
    uint64_t tpidr_el0;      /* 0x360 */
    uint64_t tpidrro_el0;    /* 0x368 */
    uint64_t tpidr_el1;      /* 0x370 */
    uint64_t elr_el1;        /* 0x378 */
    uint64_t spsr_el1;       /* 0x380 */
    uint64_t sp_el0;         /* 0x388: banked SP_EL0 while SPSel is 1 */
    uint64_t daif;           /* 0x390: D, A, I, F in bits 9..6, as in SPSR */
    uint64_t sp_el1;         /* 0x398: banked SP_EL1 while SPSel is 0 */
    uint64_t pstate_extra;   /* 0x3a0: PAN (bit 22), UAO (23), SSBS (12), DIT (24), TCO (25) */
    uint64_t sctlr_el1;      /* 0x3a8 */
    uint64_t esr_el1;        /* 0x3b0 */
    uint64_t far_el1;        /* 0x3b8 */
    uint32_t exit_req;       /* 0x3c0: set (by another thread too) to make chained blocks leave */
    uint32_t el0_cnt;        /* 0x3c4: CNTKCTL_EL1 bits 1..0 (EL0VCTEN, EL0PCTEN), for translated counter reads */
    uint64_t last_stub;      /* 0x3c8: slot of the unchained exit just taken, or 0 */
    uint64_t ijc;            /* 0x3d0: indirect-branch cache, HV_IJC_TABLES tables of {tag, entry} */
    uint64_t ijc_salt[2];    /* 0x3d8: tags are VA ^ salt, [0] for user (EL0) tables, [1] kernel (see hv_ijc_* in mmu.c) */
    uint64_t miss_site;      /* 0x3e8: --stats: guest PC of the branch whose cache lookup just missed */
    uint64_t excl_addr;      /* 0x3f0: exclusive monitor: guest VA, or ~0 when clear */
    uint32_t excl_size;      /* 0x3f8: bytes the LDXR read */
    uint32_t spsel;          /* 0x3fc: SPSel (translated MSR SPSel writes it) */
    uint64_t excl_val[2];    /* 0x400: what it read (a pair's two halves) */
    uint64_t host_sp;        /* 0x410: the host's stack while blocks run: they keep the guest SP in the SP register */
    uint64_t lines_ptr;      /* 0x418: &pc_state->irq_line (irq, then fiq: one 8-byte load sees both) */
    uint64_t helper_thunk;   /* 0x420: hv_helper_thunk (blocks reach it through a register: it may be out of BL range) */
    uint64_t chain_thunk;    /* 0x428: hv_chain_thunk */
    uint64_t ijc_thunk;      /* 0x430: hv_ijc_thunk */
    uint64_t refill_ret;     /* 0x438: where it goes back to */
    uint64_t ijc_tab[16];    /* 0x440: each flags value's branch-cache table (ijc + flags * table size) */
    uint64_t gaddend[4];     /* 0x4c0: host addends of the pages groups of accesses on one base register were checked in (translate_mem) */
    uint64_t xjump_thunk;    /* 0x4e0: hv_xjump_thunk */
    uint64_t tcr_el1;        /* 0x4e8: here, in reach of one load, for translated MRS (xnu reads it ~17K times a second at login) */
    uint64_t par_el1;        /* 0x4f0: likewise, read after each AT */
    uint64_t cntvoff;        /* 0x4f8: the virtual counter is the host's less this (m->cntvoff), read inline */
    /* 0x500: what tags in the return tables (ret_tab) are xored with, [0] user, [1] kernel.
       Bits 63..48, as ijc_salt; a new value empties that half of the tables. */
    uint64_t ret_salt[2] __attribute__((aligned(128)));
    uint64_t helper_came_from; /* 0x510: where hv_helper_entry was called from, to tell if it goes back there */
    uint64_t page_va;        /* 0x518: where the page of the HV_BLOCK_ANYVA block now running is mapped (see hv_anyva) */
    /* 0x520..0x578: 12 inline-accessible sysregs fitting in the alignment gap before tlb (0x580). */
    uint64_t ttbr0_el1;      /* 0x520 */
    uint64_t ttbr1_el1;      /* 0x528 */
    uint64_t contextidr_el1; /* 0x530 */
    uint64_t vbar_el1;       /* 0x538 */
    uint64_t mair_el1;       /* 0x540 */
    uint64_t cpacr_el1;      /* 0x548 */
    uint64_t cntkctl_el1;    /* 0x550 */
    uint64_t actlr_el1;      /* 0x558 */
    uint64_t mdscr_el1;      /* 0x560 */
    uint64_t amair_el1;      /* 0x568 */
    uint64_t mpidr;          /* 0x570 */
    uint64_t cntv_cval;      /* 0x578 */
    /* HV_STACK: the page the EL0 stack was last seen in, for one check without a TLB lookup: its number (as in HvSite) and addend. Always a copy
       of a live write entry of TLB table 0: whatever drops, narrows or replaces one of those drops this (hv_stack_drop). Only
       this CPU fills it, in translated code (translate_grouped); others only ever store HV_TLB_INVALID in stack_page. */
    uint64_t stack_page __attribute__((aligned(128))); /* 0x580 */
    int64_t stack_addend;    /* 0x588 */
    uint64_t sites_used;     /* 0x590: not 0 once translated code has put something in sites */
    uint64_t sites_loose;    /* 0x598 */
    uint64_t memstat;        /* 0x5a0: HV_MEMSTAT: how far the counters are from the TLB entries (memstat.h) */
    uint64_t group_thunk;    /* 0x5a8: hv_group_thunk */
    /* HV_KSTACK: the same as stack_page for accesses off SP at EL1, by TLB table (1; 2, with PAN): a copy of a live write entry
       of that table. Entries of other pages coming and going leave it (hv_tlb_set). */
    HvSite kstack[2];        /* 0x5b0 */
    /* HV_SHORT_EXITS: what a chunk's two shared words lead to (hv_exits_make), and HvMachine.slots. */
    uint64_t short_chain;    /* 0x5d0: hv_short_chain */
    uint64_t short_xjump;    /* 0x5d8: hv_short_xjump */
    uint64_t slots;          /* 0x5e0 */
    uint64_t ksites_used;    /* 0x5e8: HV_KSITES, as sites_used and sites_loose are for sites */
    uint64_t ksites_loose;   /* 0x5f0 */
    uint64_t site_checks;    /* 0x5f8: HV_SITE_STAT: every check of a site (HvSiteStat) */
    HvSite sites[HV_SITES] __attribute__((aligned(128))); /* 0x600 */
    /* HV_TLBI_DEFER: not 0 while a broadcast TLBI of this CPU's has not been waited for (HvPerCpu.pend_seq); translated DSBs
       look here and call the helper if so. Written by this CPU's own thread only. */
    uint32_t tlbi_pend;      /* 0x7bf0 */
    uint32_t tlbi_pend_pad[3];
    /* 0x7c00: the TLB. Three tables: [0] EL0 and unprivileged accesses, [1] EL1, [2] EL1 with PSTATE.PAN set,
       so toggling PAN (the kernel does it around every user copy) flushes nothing. Each entry (by its code,
       hv_tlb_code) is in three arrays, each table-major: loads read only tlb_r, stores only tlb_w, so the
       lines a stream of loads pulls in hold eight pages each and nothing loads never use. The addend is in
       both; the exec tag (hv_exec_key, read by C and by cross-page chains) is apart in tlb_x, and C takes
       its addend from tlb_r (every fill and clear writes all three: see hv_tlb_set). */
    HvTlbHalf tlb_r[HV_TLB_CODES] __attribute__((aligned(128)));
    HvTlbHalf tlb_w[HV_TLB_CODES];
    uint64_t tlb_x[HV_TLB_CODES];
    /* Each flags value's return table: {tag, host address} of the code after a call, by the
       return address's low bits (see put_call). At a multiple of 4 KB from the HvCpu, as the
       translated code adds it with one ADD. */
    char rsalt_pad[HV_CPU_IJC_RSALT - HV_CPU_TLB - HV_TLB_BYTES];
    uint64_t ijc_rsalt[HV_IJC_RSALTS]; /* HV_IJC_GLOBAL: see HV_CPU_IJC_RSALT. Only the CPU's own thread writes it (ijc_salts_sync). */
    char ret_pad[HV_CPU_RET_TAB - HV_CPU_IJC_RSALT - 8 * HV_IJC_RSALTS];
    uint8_t ret_tab[HV_IJC_TABLES][HV_RET_TAB_BYTES];
    /* HV_NO_COPIES: the groups whose check failed last (hv_group_refill), by where their HvHelperInfo is: which one, with the
       page (bit 63: and a refill was no use), and fill_seq after that refill. */
    struct { uint64_t key, seq; } group_try[HV_GROUP_TRIES]; /* 0x405000 */
    uint64_t group_skips;    /* 0x405100: failures sent on at once: a page crossed, or one known to be no use */
    uint64_t group_stat[3];  /* refilled; failed again with no other refill since (at once, or its page went later); the refill was no use */
    uint64_t fill_seq;       /* light refills so far */
    uint64_t plain_pc;       /* the next block, if it is there, is to be one without groups (HV_BLOCK_PLAIN); or ~0 */
    char ksites_pad[HV_CPU_KLINEAR - 0x405130];
    /* HV_KLINEAR: 32 MB chunks of the kernel's half that the page tables map linearly onto RAM, readable at EL1 whatever PAN
       says, for EL1 loads to find with no TLB lookup (see hv_klinear_* and translate.c put_klinear_check). By the chunk's
       bits 31..25; tag: the chunk's VA - HV_TLB_ADJ, as the TLB's are. A cached block entry, in effect: dropped by whatever drops
       TLB entries of any page in it (mmu.c), filled only by this CPU, in C (hv_tlb_refill). Here, in what was padding: sizeof
       (HvCpu) stays what it was (snapshots look at it). */
    HvTlbHalf klinear[HV_KLINEAR_SLOTS]; /* 0x405200 */
    uint64_t klinear_no[HV_KLINEAR_SLOTS]; /* C only: chunk + 1 of what was found not to be linear, since the last drop of all */
    uint8_t klinear_seen[HV_KLINEAR_SLOTS]; /* C only: refills in a chunk of small pages since then (one is checked after a few) */
    uint64_t klinear_used;   /* C only: not 0 once something may be in klinear */
    char ksites_pad2[HV_CPU_KSITES - HV_CPU_KLINEAR - HV_KLINEAR_SLOTS * 25 - 8];
    HvSite ksites[HV_KSITES]; /* 0x406000: HV_KSITES */

    /* The rest is only touched by C. */
    struct HvMachine *m;
    uint32_t el;

    /* The exclusive monitor is excl_addr, excl_size and excl_val above: STXR is a
       compare-and-swap against the value the LDXR saw, the way QEMU does it, so
       another CPU's store in between makes it fail. */

    uint64_t afsr0_el1, afsr1_el1;
    uint64_t csselr_el1;
    uint64_t sctlr_seen;     /* MMU/FP state the current TLB contents were filled under */
    uint64_t timer_due;      /* host time this CPU's timer next fires (the dispatcher's last tick said), 0: none */
    /* TLB slots (table << HV_TLB_BITS | index) filled with user addresses since the
       last user flush, so a context switch clears those instead of scanning all
       three tables. More than HV_USER_FILLS means: scan. */
#define HV_USER_FILLS 2048
    uint16_t user_fills[HV_USER_FILLS];
    uint32_t nuser_fills;
    /* The same for kernel entries, so a whole-TLB flush (macOS 27 asks for hundreds a second) clears
       what was filled since the last one instead of all four tables (2 MB). More than HV_KERNEL_FILLS: all. */
#define HV_KERNEL_FILLS 4096
    uint16_t kernel_fills[HV_KERNEL_FILLS];
    uint32_t nkernel_fills;
    /* ASIDs given a user id since the user half was last started over: that drop clears just these. */
#define HV_ASID_LOG 512
    uint16_t asid_log[HV_ASID_LOG];
    uint32_t nasid_log;
    /* Indirect-branch cache salts live in bits 63..48, which no user VA sets and
       every kernel VA has all ones in, so each salt value names a distinct set
       of tags. User salts are per ASID (asid_cid[ASID], 0 = none yet), so a
       process switch keeps every process's entries; dropping one means giving
       its ASID a fresh id. Ids only grow until they run out, then the tables
       are cleared. */
    uint16_t asid_cid[65536];
    uint16_t cid_asid[65536]; /* the ASID a user id was given to: it is live while asid_cid there still names it */
    /* The translation table base asid_cid[ASID] was given under: an ASID back with another table (xnu gives one hardware
       ASID to more than one address space, and may follow a switch between them with a whole-TLB flush rather than one
       by ASID) gets a fresh id, as the TLB stashes are keyed by the whole TTBR0. */
    uint64_t asid_base[65536];
    uint32_t next_cid, kernel_gen;
    /* HV_IJC_GLOBAL: the user id of targets in global pages of the shared region, which every process of this CPU looks
       up under it (0: none); pieces of the region (bit per piece from HV_IJC_GLO) where a target was found in a page that
       is not global, so they use the process's own salt until the shared one is next started over; times the ids ran out. */
    uint32_t ijc_gcid, ijc_gbad, cid_wraps;
    uint32_t rsalt_on; /* ijc_rsalt is kept (the knob has been on): lookups in C take the salt from it too. Never goes back to 0. */
    uint64_t ttbr0_changed_at; /* --stats: host time of the last TTBR0 change */

    /* Generic timer: physical and virtual. The counter is host time scaled to 24 MHz. */
    uint64_t cntv_ctl;
    uint64_t cntp_ctl, cntp_cval;

    uint32_t index;          /* which CPU: m->percpu[index] holds its caches and interrupt lines */
    struct HvPerCpu *pc_state;
    uint64_t icount;         /* blocks entered, for tests and stats */
    _Atomic int halted;      /* HvHaltReason; published across CPU and UI threads */
    int off;                 /* PSCI: powered off (a secondary not started yet, or CPU_OFF) until CPU_ON */
    int parked_off;          /* off, and its thread is waiting (so CPU_ON may reset it) */
    HvSiteStat site_stat;    /* HV_SITE_STAT */
    /* The CPUs are one array (host/vm.c), so this end of one HvCpu sits right before the next one's registers, which
       its thread writes at every block exit. With under 1 KB between them, a CPU working on its own last fields
       (icount, pc_state, halted at every dispatcher entry) slowed its neighbour: 6 CPUs through the dispatcher took
       up to 2x as long on an M1 Max (256, 512 and 768 bytes were not enough; likely the hardware prefetcher). */
    uint8_t tail_pad[1024];
} HvCpu;

#define HV_CPU_X(n)        ((n) * 8)
#define HV_CPU_MEMSTAT     0x5a0
#define HV_CPU_SP          0x0f8
#define HV_CPU_PC          0x100
#define HV_CPU_NZCV        0x108
#define HV_CPU_EXIT        0x110
#define HV_CPU_SPILL(n)    (0x118 + (n) * 8)
#define HV_CPU_REASON      0x138
#define HV_CPU_V           0x140
#define HV_CPU_FPCR        0x340
#define HV_CPU_FPSR        0x348
#define HV_CPU_HELPER      0x350
#define HV_CPU_HELPER_RET  0x358
#define HV_CPU_TPIDR_EL0   0x360
#define HV_CPU_TPIDRRO_EL0 0x368
#define HV_CPU_TPIDR_EL1   0x370
#define HV_CPU_ELR_EL1     0x378
#define HV_CPU_SPSR_EL1    0x380
#define HV_CPU_SP_EL0      0x388
#define HV_CPU_DAIF        0x390
#define HV_CPU_PSTATE_EXTRA 0x3a0
#define HV_CPU_SCTLR_EL1   0x3a8
#define HV_CPU_ESR_EL1     0x3b0
#define HV_CPU_FAR_EL1     0x3b8
#define HV_CPU_EXIT_REQ    0x3c0
#define HV_CPU_EL0_CNT     0x3c4
#define HV_CPU_LAST_STUB   0x3c8
#define HV_CPU_IJC         0x3d0
#define HV_CPU_IJC_SALT    0x3d8
#define HV_CPU_MISS_SITE   0x3e8
#define HV_CPU_EXCL_ADDR   0x3f0
#define HV_CPU_EXCL_SIZE   0x3f8
#define HV_CPU_EXCL_VAL    0x400
#define HV_CPU_HOST_SP     0x410
#define HV_CPU_LINES_PTR   0x418
#define HV_CPU_HELPER_THUNK 0x420
#define HV_CPU_CHAIN_THUNK 0x428
#define HV_CPU_IJC_THUNK   0x430
#define HV_CPU_REFILL_RET  0x438
#define HV_CPU_SPSEL       0x3fc
#define HV_CPU_SP_EL1      0x398
#define HV_CPU_IJC_TAB     0x440
#define HV_CPU_STACK_PAGE  0x580
#define HV_CPU_STACK_ADDEND 0x588
#define HV_CPU_SITES_USED  0x590
#define HV_CPU_KSTACK      0x5b0
#define HV_CPU_GROUP_THUNK 0x5a8
#define HV_CPU_SHORT_CHAIN 0x5d0
#define HV_CPU_SHORT_XJUMP 0x5d8
#define HV_CPU_SLOTS       0x5e0
#define HV_CPU_GROUP_TRY   0x405000
#define HV_CPU_KSITES_USED 0x5e8
#define HV_CPU_SITE_CHECKS 0x5f8
#define HV_CPU_SITES       0x600
#define HV_CPU_TLBI_PEND   0x7bf0
#define HV_CPU_RET_SALT    0x500
#define HV_CPU_GADDEND     0x4c0
#define HV_CPU_XJUMP_THUNK 0x4e0
#define HV_CPU_TCR_EL1     0x4e8
#define HV_CPU_PAR_EL1     0x4f0
#define HV_CPU_CNTVOFF     0x4f8
#define HV_CPU_PAGE_VA     0x518
#define HV_CPU_TTBR0_EL1   0x520
#define HV_CPU_TTBR1_EL1   0x528
#define HV_CPU_CONTEXTIDR_EL1 0x530
#define HV_CPU_VBAR_EL1    0x538
#define HV_CPU_MAIR_EL1    0x540
#define HV_CPU_CPACR_EL1   0x548
#define HV_CPU_CNTKCTL_EL1 0x550
#define HV_CPU_ACTLR_EL1   0x558
#define HV_CPU_MDSCR_EL1   0x560
#define HV_CPU_AMAIR_EL1   0x568
#define HV_CPU_MPIDR       0x570
#define HV_CPU_CNTV_CVAL   0x578

/* Indirect-branch cache: one table per block-flags value, 64K entries of 16 bytes,
   indexed by ((va ^ va >> 16) >> 2) so code at the same offset in different pages spreads out. */
#define HV_IJC_BITS 18
#define HV_UCODE_BITS 18
#define HV_PAGE_IDS_BITS 16
#define HV_IJC_TABLE_BYTES ((1u << HV_IJC_BITS) * 16)

_Static_assert(offsetof(HvCpu, sp) == HV_CPU_SP, "HvCpu layout");
_Static_assert(offsetof(HvCpu, pc) == HV_CPU_PC, "HvCpu layout");
_Static_assert(offsetof(HvCpu, nzcv) == HV_CPU_NZCV, "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_routine) == HV_CPU_EXIT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, spill) == HV_CPU_SPILL(0), "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_reason) == HV_CPU_REASON, "HvCpu layout");
_Static_assert(offsetof(HvCpu, v) == HV_CPU_V, "HvCpu layout");
_Static_assert(offsetof(HvCpu, fpcr) == HV_CPU_FPCR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, fpsr) == HV_CPU_FPSR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_routine) == HV_CPU_HELPER, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_ret) == HV_CPU_HELPER_RET, "HvCpu layout");
_Static_assert(offsetof(HvCpu, stack_page) == HV_CPU_STACK_PAGE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, kstack) == HV_CPU_KSTACK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, short_chain) == HV_CPU_SHORT_CHAIN && offsetof(HvCpu, short_xjump) == HV_CPU_SHORT_XJUMP && offsetof(HvCpu, slots) == HV_CPU_SLOTS, "HvCpu layout");
_Static_assert(offsetof(HvCpu, group_thunk) == HV_CPU_GROUP_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, group_try) == HV_CPU_GROUP_TRY && offsetof(HvCpu, group_skips) == HV_CPU_GROUP_TRY + 0x100, "HvCpu layout");
_Static_assert(offsetof(HvCpu, stack_addend) == HV_CPU_STACK_ADDEND, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sites_used) == HV_CPU_SITES_USED, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sites) == HV_CPU_SITES, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ksites) == HV_CPU_KSITES && offsetof(HvCpu, ksites_pad) == 0x405130 && offsetof(HvCpu, ksites_used) == HV_CPU_KSITES_USED && offsetof(HvCpu, ksites_loose) == 0x5f0 && offsetof(HvCpu, site_checks) == HV_CPU_SITE_CHECKS && offsetof(HvCpu, sites) == HV_CPU_SITES, "HvCpu layout");
_Static_assert(offsetof(HvCpu, klinear) == HV_CPU_KLINEAR && offsetof(HvCpu, ksites) == HV_CPU_KSITES && (HV_CPU_KLINEAR & 0xfff) + HV_KLINEAR_SLOTS * 16 <= 4096 &&
               HV_KLINEAR_SLOTS == 1u << (32 - HV_KLINEAR_BITS), "HvCpu layout: an ADD of the 4 KB, then a load, for any slot");
_Static_assert(HV_CPU_KSITES % 4096 == 0 && HV_KSITES * sizeof(HvSite) <= 0x8000 && HV_CPU_KSITES >> 12 < 4096, "an ADD of the 4 KB, then a load");
_Static_assert(offsetof(HvCpu, memstat) == HV_CPU_MEMSTAT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tlb_r) == HV_CPU_TLB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tlbi_pend) == HV_CPU_TLBI_PEND && HV_CPU_TLBI_PEND + 16 <= HV_CPU_TLB, "HvCpu layout: HV_TLBI_DEFER");
_Static_assert(offsetof(HvCpu, tlb_w) == HV_CPU_TLB + HV_TLB_W_OFF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tlb_x) == HV_CPU_TLB + HV_TLB_X_OFF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ret_salt) == HV_CPU_RET_SALT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tcr_el1) == HV_CPU_TCR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntvoff) == HV_CPU_CNTVOFF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, page_va) == HV_CPU_PAGE_VA, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ttbr0_el1) == HV_CPU_TTBR0_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ttbr1_el1) == HV_CPU_TTBR1_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, contextidr_el1) == HV_CPU_CONTEXTIDR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, vbar_el1) == HV_CPU_VBAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mair_el1) == HV_CPU_MAIR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cpacr_el1) == HV_CPU_CPACR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntkctl_el1) == HV_CPU_CNTKCTL_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, actlr_el1) == HV_CPU_ACTLR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mdscr_el1) == HV_CPU_MDSCR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, amair_el1) == HV_CPU_AMAIR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mpidr) == HV_CPU_MPIDR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntv_cval) == HV_CPU_CNTV_CVAL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, par_el1) == HV_CPU_PAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ret_tab) == HV_CPU_RET_TAB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, gaddend) == HV_CPU_GADDEND, "HvCpu layout");
_Static_assert(offsetof(HvCpu, xjump_thunk) == HV_CPU_XJUMP_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tpidr_el0) == HV_CPU_TPIDR_EL0, "HvCpu layout");
_Static_assert(offsetof(HvCpu, daif) == HV_CPU_DAIF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, far_el1) == HV_CPU_FAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_req) == HV_CPU_EXIT_REQ, "HvCpu layout");
_Static_assert(offsetof(HvCpu, last_stub) == HV_CPU_LAST_STUB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_salt) == HV_CPU_IJC_SALT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_addr) == HV_CPU_EXCL_ADDR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, el0_cnt) == HV_CPU_EL0_CNT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_size) == HV_CPU_EXCL_SIZE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_val) == HV_CPU_EXCL_VAL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, host_sp) == HV_CPU_HOST_SP, "HvCpu layout");
_Static_assert(offsetof(HvCpu, lines_ptr) == HV_CPU_LINES_PTR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_thunk) == HV_CPU_HELPER_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, chain_thunk) == HV_CPU_CHAIN_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_thunk) == HV_CPU_IJC_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, spsel) == HV_CPU_SPSEL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sp_el1) == HV_CPU_SP_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_tab) == HV_CPU_IJC_TAB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_rsalt) == HV_CPU_IJC_RSALT && (HV_CPU_IJC_RSALT & 0xfff) == 0, "HvCpu layout: one ADD (lsl 12) reaches it");
_Static_assert(HV_IJC_TABLES == 16, "ijc_tab has one pointer per table");
_Static_assert(sizeof(HvTlbHalf) == 16, "TLB loads and stores index tlb_r and tlb_w with lsl #4");

/* Why the last block returned to the dispatcher. */
enum {
    HV_EXIT_NONE = 0,
    HV_EXIT_BRANCH,      /* reached the end of a block; pc holds the next guest PC */
    HV_EXIT_SYSREG,      /* a system register write changed state blocks depend on */
    HV_EXIT_EXCEPTION,   /* an exception was taken; pc is the vector */
    HV_EXIT_WFI,
    HV_EXIT_UNDEF,
    HV_EXIT_UNSUPPORTED, /* the translator cannot handle this instruction yet */
    HV_EXIT_HALT,        /* PSCI off, or a test asked to stop */
    HV_EXIT_FLUSH,       /* translated code was invalidated (IC, self-modifying code) */
    HV_EXIT_FAULT_LOOP,  /* fetching the exception vector itself faulted: the guest is dead */
};

/* PSTATE bits as laid out in SPSR. */
#define HV_PSTATE_M_EL1H 0x5u
#define HV_PSTATE_DAIF   (0xfu << 6)
#define HV_PSTATE_I      (1u << 7)
#define HV_PSTATE_F      (1u << 6)
#define HV_PSTATE_PAN    (1u << 22)

/* Which TLB table accesses at this EL use (EL0 for LDTR/STTR). */
static inline int hv_tlb_table(const HvCpu *cpu, int el) {
    return el == 0 ? 0 : (cpu->pstate_extra & HV_PSTATE_PAN) ? 2 : 1;
}

/* An entry's code (as user_fills, kernel_fills and the stashes keep it): which of the three arrays' elements are its. */
static inline uint32_t hv_tlb_code(uint32_t slot, int table) { return (uint32_t)table << HV_TLB_BITS | slot; }

/* The read or write tag of an empty entry at code. Translated code takes an address for a hit if it is from HV_TLB_REACH bytes
   before the tag to a page and a little after it, in the slot its own bits 27..14 name. Any 64-bit value may be an address (a
   guest program loads from what it likes), so whatever one value were the empty tag, the addresses at it would hit in the slot
   it names. So there are two, that name slots far apart, and each is only where the other's addresses go: HV_TLB_INVALID (what
   memset leaves) but in the 8 slots around the one it names itself, HV_TLB_INVALID2 there.
   The exec tags need no second one: they are compared whole, with keys of pages (or by C, which then looks whether the
   address is in the RAM), and no page the walk can map has HV_TLB_INVALID as its key: its bits 55..48 are 0x80.
   Should one hit all the same: an address at either value plus the addend of an empty entry, or any real addend, is no
   address a process can have (its bits 55..48 are not 0). */
#define HV_TLB_INVALID2 0x8080808088808080ull
#define HV_TLB_REACH 4096
#define HV_TLB_NAMES(va) ((uint32_t)((va) >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1))
#define HV_TLB_NEAR (HV_TLB_NAMES(HV_TLB_INVALID) & ~7u) /* the first of the 8 */
static inline uint64_t hv_tlb_empty(uint32_t code) {
    return (code & (HV_TLB_SIZE - 1) & ~7u) == HV_TLB_NEAR ? HV_TLB_INVALID2 : HV_TLB_INVALID;
}
_Static_assert((HV_TLB_NAMES(HV_TLB_INVALID - HV_TLB_REACH) & ~7u) == HV_TLB_NEAR && (HV_TLB_NAMES(HV_TLB_INVALID + (1u << HV_TLB_PAGE_BITS) + 2 * HV_TLB_ADJ) & ~7u) == HV_TLB_NEAR, "what HV_TLB_INVALID lets hit is in the 8 slots");
_Static_assert((HV_TLB_NAMES(HV_TLB_INVALID2 - HV_TLB_REACH) & ~7u) != HV_TLB_NEAR && (HV_TLB_NAMES(HV_TLB_INVALID2 + (1u << HV_TLB_PAGE_BITS) + 2 * HV_TLB_ADJ) & ~7u) != HV_TLB_NEAR, "what HV_TLB_INVALID2 lets hit is not");

/* The entry at code, whole: HV_TLB_INVALID for each tag that is empty. */
static inline uint64_t hv_tlb_tag(uint64_t tag) { return tag == HV_TLB_INVALID2 ? HV_TLB_INVALID : tag; } /* no page's: those end in -HV_TLB_ADJ */
static inline HvTlbEntry hv_tlb_get(const HvCpu *cpu, uint32_t code) {
    return (HvTlbEntry){hv_tlb_tag(cpu->tlb_r[code].tag), hv_tlb_tag(cpu->tlb_w[code].tag), cpu->tlb_x[code], cpu->tlb_r[code].addend};
}
static inline HvTlbEntry hv_tlb_at(const HvCpu *cpu, uint32_t slot, int table) { return hv_tlb_get(cpu, hv_tlb_code(slot, table)); }

/* After dropping or changing a TLB write entry (whichever: it costs its owner one refill). From another CPU there must be a full
   fence between the two, against the refill's: store stack_page, fence, look at the entry again. Either that look sees the
   entry gone, or this store comes after the refill's. */
static inline void hv_stack_drop(HvCpu *cpu) {
    __atomic_store_n(&cpu->stack_page, HV_TLB_INVALID, __ATOMIC_RELAXED);
    for (int i = 0; i < 2; i++) __atomic_store_n(&cpu->kstack[i].page, HV_TLB_INVALID, __ATOMIC_RELAXED);
}

/* HV_KLINEAR: the tag of an empty slot s. Translated code takes an address for a hit if it is from 4 KB before the tag (a group's
   span: GROUP_SPAN) to 32 MB after it, in the slot its own bits 31..25 name; any 64-bit value may be an address, so no address
   that names s may hit s's empty tag. Its bits 31..25 name a slot 64 away, and the rest is no chunk's (its low 25 bits are 0:
   a chunk's tag ends in -HV_TLB_ADJ). */
static inline uint64_t hv_klinear_empty(uint32_t s) {
    return 0x8080808000000000ull | (uint64_t)((s + HV_KLINEAR_SLOTS / 2) & (HV_KLINEAR_SLOTS - 1)) << HV_KLINEAR_BITS;
}
static inline uint32_t hv_klinear_slot(uint64_t va) { return (uint32_t)(va >> HV_KLINEAR_BITS) & (HV_KLINEAR_SLOTS - 1); }
static inline int hv_klinear_live(uint64_t tag) { return ((tag + HV_TLB_ADJ) & ((1ull << HV_KLINEAR_BITS) - 1)) == 0; }

/* The bits of sites_loose for the pages in the span from va (by the low 56 bits: tagged addresses). */
static inline uint64_t hv_site_bits(uint64_t va, uint64_t span) {
    uint64_t first = (va & 0x00ffffffffffffffull) >> HV_TLB_PAGE_BITS, last = ((va & 0x00ffffffffffffffull) + span - 1) >> HV_TLB_PAGE_BITS, bits = 0;
    if (last - first >= 64) return ~0ull;
    for (uint64_t p = first; p <= last; p++) bits |= 1ull << ((p ^ p >> 6 ^ p >> 14 ^ p >> 20) & 63); /* p >> 14: pages of one slot differ from there on */
    return bits;
}

/* The user's sites (of table 0, which has user pages alone). */
static inline void hv_usite_drop(HvCpu *cpu) {
    hv_stack_drop(cpu); /* HV_REQ_SITES: another CPU's drop of an entry may be under way, its tag gone and the stack's page not yet */
    if (!cpu->sites_used) return;
    /* The addend too: a rotated check (HV_SITE_ROT) lets one page of non-canonical addresses through an empty site, which
       this addend sends nowhere a host access can reach (hv_site_fault_resume). The same stores as the page's alone. */
    for (int i = 0; i < HV_SITES; i++) cpu->sites[i] = (HvSite){HV_TLB_INVALID, (int64_t)HV_TLB_INVALID};
    cpu->sites_used = 0;
    cpu->site_stat.drops++;
    __atomic_store_n(&cpu->sites_loose, 0, __ATOMIC_RELEASE);
}

/* HV_KSITES: the kernel's (kernel pages of tables 1 and 2). */
static inline void hv_ksite_drop(HvCpu *cpu) {
    hv_stack_drop(cpu); /* as for the user's: HV_REQ_KSITES */
    if (!cpu->ksites_used) return;
    for (int i = 0; i < HV_KSITES; i++) cpu->ksites[i] = (HvSite){HV_TLB_INVALID, (int64_t)HV_TLB_INVALID};
    cpu->ksites_used = 0;
    __atomic_store_n(&cpu->ksites_loose, 0, __ATOMIC_RELEASE);
}

static inline void hv_site_drop(HvCpu *cpu) {
    hv_usite_drop(cpu);
    hv_ksite_drop(cpu);
}

/* Put a whole entry at code: the addend into tlb_r whatever the tags (C reads it there), into tlb_w if stores may use it. */
static inline void hv_tlb_set(HvCpu *cpu, uint32_t code, HvTlbEntry v) {
    uint64_t rt = hv_tlb_tag(cpu->tlb_r[code].tag), wt = hv_tlb_tag(cpu->tlb_w[code].tag), was = rt != HV_TLB_INVALID ? rt : wt;
    int user = code < HV_TLB_SIZE; /* else HV_KSITES: only kernel pages are copied there */
    if ((user ? cpu->sites_used : cpu->ksites_used && ((was + HV_TLB_ADJ) >> 55 & 1)) && was != HV_TLB_INVALID &&
        ((rt != HV_TLB_INVALID && rt != v.read_tag) || (wt != HV_TLB_INVALID && wt != v.write_tag) || cpu->tlb_r[code].addend != v.addend)) {
        uint64_t other = v.read_tag != HV_TLB_INVALID ? v.read_tag : v.write_tag; /* neither: cleared, or now for execution only */
        uint64_t *loose = user ? &cpu->sites_loose : &cpu->ksites_loose;
        if (other == HV_TLB_INVALID || other == was) user ? hv_usite_drop(cpu) : hv_ksite_drop(cpu);
        else {
            __atomic_store_n(loose, *loose | hv_site_bits(was + HV_TLB_ADJ, 1), __ATOMIC_RELAXED);
            __atomic_thread_fence(__ATOMIC_RELEASE); /* seen by whoever sees the entry replaced (drop_others) */
        }
    }
    int r = v.read_tag != HV_TLB_INVALID, w = v.write_tag != HV_TLB_INVALID;
    cpu->tlb_r[code] = (HvTlbHalf){r ? v.read_tag : hv_tlb_empty(code), v.addend};
    cpu->tlb_w[code] = (HvTlbHalf){w ? v.write_tag : hv_tlb_empty(code), w ? v.addend : (int64_t)HV_TLB_INVALID};
    cpu->tlb_x[code] = v.exec_tag;
    if (code < HV_TLB_SIZE) __atomic_store_n(&cpu->stack_page, HV_TLB_INVALID, __ATOMIC_RELAXED);
    else { /* only if it was this entry's: others are filled all the time. If the tag was gone already, whoever took it drops the page */
        HvSite *k = &cpu->kstack[(code >> HV_TLB_BITS) - 1];
        if (k->page == (wt + HV_TLB_ADJ) >> HV_TLB_PAGE_BITS) __atomic_store_n(&k->page, HV_TLB_INVALID, __ATOMIC_RELAXED);
    }
}

/* Empty the entry at code (what memset(0x80) and the second tags leave: hv_tlb_flush). */
static inline void hv_tlb_clear(HvCpu *cpu, uint32_t code) {
    hv_tlb_set(cpu, code, (HvTlbEntry){HV_TLB_INVALID, HV_TLB_INVALID, HV_TLB_INVALID, (int64_t)HV_TLB_INVALID});
}

#endif
