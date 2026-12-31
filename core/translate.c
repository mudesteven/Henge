#include "translate.h"

#include <string.h>
#include <stdlib.h>

#include "classify.h"
#include "memop.h"
#include "mmu.h"
#include "operands.h"
#include "sysreg.h"

/* A block has two parts. The hot part is the code that runs every time: the translated
   instructions. The cold part is what hardly ever does: exits not chained yet, memory slow
   paths, branch-cache misses, and the literal pool. In a region of 1 MB (the reach of the
   short branches between them) hot parts grow from the bottom and cold parts from the top,
   so code that runs sits together. What runs is a small part of what a translation holds,
   and macOS runs so much code, so thinly, that how much fits in the CPU's caches and branch
   tables is a large part of how fast it goes. HV_K2=1: one part, in the order written.

   Each part is built in a static buffer and copied into the JIT region once. Branches between
   them are put right when it is known where they went (rel, hv_translate_place). */

#define MAX_WORDS 16384
#define MAX_LITS 2048
#define MAX_OOL 1024
#define WORDS_PER_INSN_MAX 96 /* stop the block before the buffer could overflow */
#define MAX_RELS 8192
#define JIT_CHUNK_WORDS (256u * 1024) /* 1 MB: CBZ, B.cond and LDR (literal) reach both ways from anywhere in it */

/* The out-of-line exact recheck ends in a cbz back into the hot part, and that cbz
   reaches imm19 words: -1 MB .. +1 MB. The cold part sits at the far end of a chunk
   and the access it resumes at near the start of one, so the worst case is
   JIT_CHUNK_WORDS - 2 words back (see emit_ool and the cross-part patch in
   hv_translate_place, which writes a 19-bit field without a range check). */
_Static_assert(JIT_CHUNK_WORDS - 2 <= (1u << 18), "the out-of-line recheck's cbz must reach the hot part");

enum { FIX_LDR, FIX_ADR };

typedef struct {
    uint32_t at, kind, idx;
    uint8_t cold; /* the instruction is in the cold part */
} LitFix;

enum { OOL_EXIT, OOL_SLOW, OOL_SYS, OOL_MRS, OOL_MSR, OOL_GROUP, OOL_COPY };

typedef struct {
    uint32_t at;        /* the branch that jumps here */
    uint32_t join;      /* slow paths come back here */
    uint64_t pc;        /* exit target, or the guest PC of the slow-path instruction */
    uint32_t insn;
    uint8_t kind;
    uint8_t nrestore;
    uint8_t restore[4]; /* scratch registers to reload from cpu->spill first */
    /* Loads and stores: redo the TLB check exactly (the fast one rejects an
       access in a page's last HV_TLB_ADJ bytes) and go back if it passes. */
    uint8_t recheck, addr, t, u, bytes;
    uint32_t tag_off;
    uint64_t site;      /* guest PC of the instruction that branches out of line */
    uint32_t retry;     /* loads and stores: where their translation starts, to run again after a refill */
    uint32_t rflags;    /* hv_tlb_refill's flags for it (0: no refill, straight to the helper) */
    uint8_t cold;       /* the branch, and where it comes back to, are in the cold part (a region's plain copy) */
    uint32_t start;     /* exits: where their code is */
    uint8_t plain;      /* exits: an ordinary branch (see put_branch_exit); 2: one whose exit_req check is done already */
} Ool;

/* Loads and stores on one base register, close together in a block: the first
   checks the TLB once for the whole range they touch and leaves the page's
   host addend in cpu->gaddend[slot]; the rest use it with no check of their
   own. If that check fails, the block runs a plain translation of the
   instructions from the first through `end` instead (copy_at) and comes back
   after them. See plan_groups. */
#define MAX_GROUPS 8
#define GROUP_SLOTS 4
#define GROUP_SPAN 4096   /* bytes one group may cover */
_Static_assert(GROUP_SPAN <= HV_TLB_REACH, "no address may hit an empty TLB entry (hv_tlb_empty)");
#define GROUP_INSNS 48    /* and instructions */
typedef struct {
    int32_t lo, hi;       /* bytes touched, relative to the base at the first access */
    uint8_t store, base, slot, live;
    uint16_t first, last, end;
    uint32_t copy_at;
} Group;

/* HV_REGIONS=n: a block goes on past conditional branches (whose taken side leaves out of line) for up to n
   instructions, and its groups span them. A group's first access checks the TLB for the whole range and leaves the host
   address of the range's start (H) in x15 and in cpu->gaddend[slot]; each later one is a load or store at H + offset,
   whatever the base register holds by then. In C terms the check holds only as long as nothing but translated code runs:
   any slow path among the instructions that depend on one (a cluster: groups that overlap, first to last access) goes to
   a plain copy of the cluster, at the same instruction, and stays there to its end. So a check is never relied on across
   a helper, a TLB refill, a barrier or an exit, and a fault is always taken by a plain access, with its own PC and
   address. Another CPU's TLBI of the page waits until this one has left its block (hv_tlbi_drop_remote_va). */
#define REGION_SPAN 256 /* bytes one group may cover: a range across a page end always runs the copy */

typedef struct {
    uint32_t site_round; /* of the site made last (HvSiteStat.by) */
    uint32_t again, again_seg; /* HV_HOT: its HvHot + 1 and where it goes, when this is a block's second translation; or 0 */
    uint64_t run_va;     /* where the CPU translating has the block mapped */
    int sites, gsites, regions, stack, site_stack; /* HvMachine's, or 0 for a first translation with HV_HOT */
    uint32_t hot[MAX_WORDS], cold[MAX_WORDS];
    uint32_t *w;        /* the part being written */
    uint32_t n;         /* its words so far */
    uint32_t other_n;   /* the other part's */
    int in_cold;        /* writing what belongs in the cold part */
    int flat;           /* HV_K2: all in one, in the order written */
    struct { uint32_t at, target; uint8_t from_cold; } rel[MAX_RELS]; /* a branch in one part to a word in the other */
    uint32_t nrel;
    uint32_t nhot, ncold; /* the finished block's parts in words, ncold with the pool */
    uint64_t pool[MAX_LITS];
    uint32_t npool;
    LitFix fix[MAX_LITS];
    uint32_t nfix;
    Ool ool[MAX_OOL];
    uint32_t nool;
    struct { uint32_t slot, at, flags, stub, cond_at; uint64_t target; uint8_t cold, stub_cold, has_cond; } site[MAX_OOL]; /* chainable exits: their slot, the B chaining patches, its stub, where to; the hot part's conditional branch to it if chaining may patch that too */
    struct { uint32_t at, to; } shared[2 * MAX_OOL]; /* HV_SHORT_EXITS: branches in the cold part to the chunk's HV_EXITS_* */
    uint32_t nshared;
    int short_exits;
    int nocopy;         /* HV_NO_COPIES: groups have no plain copy; the exit a failed check leaves by goes to a HV_BLOCK_PLAIN block */
    int to_plain;       /* writing that exit */
    int site_direct;    /* the exit just written needs nothing done before its B: no check, no restores */
    uint32_t nsite;
    uint32_t place_seg;
    uint32_t pool_at;    /* where the literal pool is, in the cold part */
    uint32_t flags;
    int slow_mem;
    uint64_t page;       /* guest VA of the 16 KB page the block is in */
    uint64_t start;      /* the block's va */
    int no_ijc;          /* indirect branches always go to the dispatcher (breakpoints, tests' stop PC) */
    HvMachine *m;
    uint64_t cur_pc;     /* guest PC of the instruction being translated (or whose out-of-line exit is) */
    /* Grouped accesses (Group). */
    Group grp[MAX_GROUPS];
    uint32_t ngrp;
    int8_t gid[HV_MAX_BLOCK_INSNS];     /* the group an instruction is in, or -1 */
    uint8_t grole[HV_MAX_BLOCK_INSNS];  /* 1: its first access, 2: a later one */
    int32_t goff[HV_MAX_BLOCK_INSNS];   /* the access's address minus the base at the group's first */
    uint32_t after[HV_MAX_BLOCK_INSNS]; /* where each instruction's translation ends */
    uint32_t cur_i;
    int nogroup;                        /* translating plain (copies, or the retry when they do not fit) */
    int u_live, u_prev;                 /* slot + 1 when x15 holds that group's addend after the last instruction */
    /* HV_REGIONS */
    int region;                         /* its value for this block; 0: off */
    int copying;                        /* writing the plain copy of a cluster */
    int h_live, h_prev;                 /* slot + 1 when x15 holds that group's H, after this instruction and before it */
    uint16_t cl_end[HV_MAX_BLOCK_INSNS]; /* one past the last instruction of the cluster an instruction is in, or 0 */
    uint32_t cl_at[HV_MAX_BLOCK_INSNS]; /* where its copy is, in the cold part */
    int32_t exit_ool[HV_MAX_BLOCK_INSNS]; /* a conditional branch's exit, which its copy shares */
    struct { uint32_t at, ool; } alias[HV_MAX_BLOCK_INSNS];
    uint32_t nalias;
    int overflow;
} Emit;

static __thread Emit E; /* each CPU translates on its own thread, outside the translation lock */

/* ---- encodings ---- */

#define STR_X(t, n, off) (0xf9000000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define LDR_X(t, n, off) (0xf9400000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define STP_X(t1, t2, n, off) (0xa9000000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define LDP_X(t1, t2, n, off) (0xa9400000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define BR_X(n) (0xd61f0000u | (n) << 5)
#define BLR_X(n) (0xd63f0000u | (n) << 5)
#define SBFM_X(d, n, immr, imms) (0x93400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define UBFM_X(d, n, immr, imms) (0xd3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define BFM_X(d, n, immr, imms) (0xb3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define B_OP 0x14000000u
#define MOV_X(d, m) (0xaa0003e0u | (m) << 16 | (d))
#define ADD_SP_TO(d) (0x910003e0u | (d)) /* add xd, sp, #0: what mov from SP is (an ORR would read XZR) */
#define ADD_LSL(d, n, m, sh) (0x8b000000u | (m) << 16 | (sh) << 10 | (n) << 5 | (d))
#define EOR_LSR(d, n, m, s) (0xca400000u | (uint32_t)(m) << 16 | (uint32_t)(s) << 10 | (uint32_t)(n) << 5 | (uint32_t)(d))
#define SUB_X(d, n, m) (0xcb000000u | (m) << 16 | (n) << 5 | (d))
#define ADD_EXT(d, n, m, opt, sh) (0x8b200000u | (m) << 16 | (opt) << 13 | (sh) << 10 | (n) << 5 | (d))

static void put(Emit *e, uint32_t w);

/* T = where the TLB entry for the page of the address in register va is, for table `table` (0 EL0, 1 EL1, 2 EL1 with
   PAN): its half in tlb_r for a load, in tlb_w for a store (cpu.h). Returns the offset from T of the half's tag; its
   addend is 8 bytes on. */
static uint32_t put_tlb_slot(Emit *e, int T, int va, int table, int store) {
    put(e, UBFM_X(T, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
    put(e, ADD_LSL(T, 28, T, 4));
    uint32_t off = (store ? HV_TLB_W_OFF : 0) + ((uint32_t)table << HV_TLB_BITS) * (uint32_t)sizeof(HvTlbHalf);
    if (off) put(e, 0x91400000u | (off >> 12) << 10 | (uint32_t)T << 5 | (uint32_t)T); /* add T, T, #off (a multiple of 4 KB) */
    return HV_CPU_TLB;
}
#define CBNZ_X(t) (0xb5000000u | (t))
#define CBZ_X(t) (0xb4000000u | (t))

static void patch_branch(uint32_t *w, int64_t off);

static inline int64_t sext(uint64_t v, int bits) {
    return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

static void put(Emit *e, uint32_t w) {
    if (e->n < MAX_WORDS) e->w[e->n] = w;
    e->n++;
}

/* Write the cold part for a while. */
static void cold_on(Emit *e) {
    e->in_cold = 1;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->cold;
}

static void cold_off(Emit *e) {
    e->in_cold = 0;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->hot;
}

/* The branch at `at` in one part goes to `target` in that part or the other. */
static void plink(Emit *e, uint32_t at, int from_cold, uint32_t target, int to_cold) {
    if (e->flat || from_cold == to_cold) {
        uint32_t *w = e->flat || !from_cold ? e->hot : e->cold;
        patch_branch(&w[at], (int64_t)target - at);
        return;
    }
    if (e->nrel < MAX_RELS) {
        e->rel[e->nrel].at = at, e->rel[e->nrel].target = target, e->rel[e->nrel].from_cold = (uint8_t)from_cold;
        e->nrel++;
    } else {
        e->overflow = 1;
    }
}

/* To the next word to be written. */
static void link_here(Emit *e, uint32_t at, int from_cold) {
    plink(e, at, from_cold, e->n, e->in_cold);
}

/* xR = value with MOVZ or MOVN and then MOVKs, if that takes at most max instructions. */
static int put_mov_imm(Emit *e, int reg, uint64_t value, int max) {
    int zeros = 0, ones = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        zeros += h == 0, ones += h == 0xffff;
    }
    int inverted = ones > zeros; /* kernel addresses: start from all ones */
    int n = 4 - (inverted ? ones : zeros);
    if ((n ? n : 1) > max) return 0;
    uint16_t skip = inverted ? 0xffff : 0;
    int first = 1;
    for (uint32_t i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        if (h == skip) continue;
        if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | i << 21 | (uint32_t)(inverted ? (uint16_t)~h : h) << 5 | (uint32_t)reg);
        else put(e, 0xf2800000u | i << 21 | (uint32_t)h << 5 | (uint32_t)reg); /* movk */
        first = 0;
    }
    if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | (uint32_t)reg); /* 0 or all ones */
    return 1;
}

/* ldr xR, =value. The pool sits after the cold code, so a hot block's literal is a load from a line the data
   cache rarely holds (5% of translated-code samples on the Mac): values that take at most three MOVZ/MOVN/MOVK
   (nearly all addresses, user and kernel) can be built in the register instead, in as many words: HV_MOVIMM=1
   (off: no measured gain on the Mac mix, 2026-11-08). On the iPad, starting processes, 7.9% of translated-code samples were
   such loads: 6.5% the guest's ADRP and ADR, 1.2% the keys of exits to other pages, which take four (put_key). */
static void put_lit(Emit *e, int reg, uint64_t value) {
    if (hv_knob[HV_K_MOVIMM] && put_mov_imm(e, reg, value, 3)) return;
    e->pool[e->npool] = value;
    e->fix[e->nfix++] = (LitFix){e->n, FIX_LDR, e->npool++, (uint8_t)(e->in_cold && !e->flat)};
    put(e, 0x58000000u | reg);
}

/* The same for a hv_exec_key, whose four halfwords are all something: HV_MOVIMM=2 builds one too, a word more in all
   than a load of it. */
static void put_key(Emit *e, int reg, uint64_t value) {
    if (hv_knob[HV_K_MOVIMM] > 1 && put_mov_imm(e, reg, value, 4)) return;
    put_lit(e, reg, value);
}

/* adr xR, <16-byte HvHelperInfo in the pool> */

/* d = n + imm for |imm| < 2^24; n and d are general registers, never SP. */
static void put_add_imm(Emit *e, int d, int n, int64_t imm) {
    if (imm == 0) {
        if (d != n) put(e, MOV_X(d, n));
        return;
    }
    uint32_t op = imm < 0 ? 0xd1000000u : 0x91000000u;
    uint64_t a = imm < 0 ? (uint64_t)-imm : (uint64_t)imm;
    if (a < 4096) {
        put(e, op | (uint32_t)a << 10 | n << 5 | d);
        return;
    }
    put(e, op | 1u << 22 | (uint32_t)(a >> 12) << 10 | n << 5 | d);
    if (a & 0xfff) put(e, op | (uint32_t)(a & 0xfff) << 10 | d << 5 | d);
}

/* xR = a guest address known at translation: a literal, or in a block good at any VA (hv_anyva), where v is relative to
   the page, that added to where the page is mapped. tmp: a register to spoil if v is 16 MB away or more. */
static void put_pc(Emit *e, int reg, uint64_t v, int tmp) {
    if (!(e->flags & HV_BLOCK_ANYVA)) {
        put_lit(e, reg, v);
        return;
    }
    int64_t d = (int64_t)v;
    if (d > -(1 << 24) && d < (1 << 24)) {
        put(e, LDR_X(reg, 28, HV_CPU_PAGE_VA));
        put_add_imm(e, reg, reg, d);
        return;
    }
    put_lit(e, tmp, v);
    put(e, LDR_X(reg, 28, HV_CPU_PAGE_VA));
    put(e, ADD_LSL(reg, reg, tmp, 0));
}

static void put_ool(Emit *e, Ool o) {
    o.at = e->n - 1; /* the branch just emitted */
    o.site = e->cur_pc;
    o.cold = (uint8_t)(e->in_cold && !e->flat);
    e->ool[e->nool++] = o;
}

/* Guest x0/x1 are saved, x0 = target = cpu->pc. Jumps to the target block
   through the indirect-branch cache for this block's flags if it is there and
   nobody asked the CPU to leave, else leaves for the dispatcher (which fills
   the cache). A hit reloads guest x0 and x1, which the hash used as scratch,
   and enters the block directly: no block has a prologue. Tags are VA ^ salt;
   the salt changes when mappings or code do. */
/* Jump to the guest VA in host x15 through the indirect-branch cache for this
   block's flags. Guest x0/x1 stay in their registers on the hit path, and
   nothing is stored: the target block just runs. A miss (or exit_req) saves
   x0/x1 and pc and leaves for the dispatcher, which fills the cache. */
/* HV_IJC_GLOBAL: dst = the salt for the user VA (or tag: they agree in bits 29..35) in host register va, by its 512 MB
   piece (HvCpu.ijc_rsalt); x6 and x7 are used. */
static void put_rsalt(Emit *e, int va, int dst) {
    put(e, UBFM_X(7, va, HV_IJC_RSALT_SHIFT, HV_IJC_RSALT_SHIFT + 6));     /* ubfx x7, va, #29, #7: the piece */
    put(e, 0x91400000u | (HV_CPU_IJC_RSALT >> 12) << 10 | 28 << 5 | 6); /* add x6, x28, #rsalt, lsl #12 */
    put(e, 0xf8607800u | 7 << 16 | 6 << 5 | dst);                         /* ldr dst, [x6, x7, lsl #3] */
}
_Static_assert(HV_IJC_RSALTS == 128, "put_rsalt takes 7 bits");

static void put_ijc_jump_site(Emit *e, int check, uint32_t site);
static void put_ijc_jump(Emit *e, int check) {
    put_ijc_jump_site(e, check, HV_IJC_SITE_B);
}

/* site: what kind of branch it is, for --stats (HV_IJC_SITE_*). */
static void put_ijc_jump_site(Emit *e, int check, uint32_t site) {
    if (e->no_ijc) {
        put(e, STP_X(0, 1, 28, 0));
        put(e, MOV_X(0, 15));
        put(e, STR_X(0, 28, HV_CPU_PC));
        put(e, LDR_X(1, 28, HV_CPU_EXIT));
        put(e, BR_X(1));
        return;
    }
    int p0 = e->in_cold;
    uint32_t to_exit = 0;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | 6);                            /* cbnz w6, exit (x15 still the VA) */
    }
    /* The tag, VA ^ salt, also picks the slot (hv_ijc_index), so each address
       space's copy of shared library code gets its own slots. */
    uint32_t salt = HV_CPU_IJC_SALT + 8 * (e->flags & HV_BLOCK_EL1);
    /* HV_IJC_GLOBAL: a user block's lookups take the salt of the target's piece of VA (the shared one in the shared region).
       Decided here: changing the knob flushes the translations (hv_knob_set). */
    int rsalt = !(e->flags & HV_BLOCK_EL1) && hv_knob[HV_K_IJCGLOBAL] == 1;
    if (rsalt) put_rsalt(e, 15, 6);
    else put(e, LDR_X(6, 28, salt));
    put(e, 0xca000000u | 6 << 16 | 15 << 5 | 15);           /* eor x15, x15, x6: the tag */
    put(e, 0xca400000u | 15 << 16 | 16 << 10 | 15 << 5 | 7); /* eor x7, x15, x15, lsr #16 */
    put(e, 0xca400000u | 15 << 16 | 46 << 10 | 7 << 5 | 7);  /* eor x7, x7, x15, lsr #46 */
    put(e, UBFM_X(7, 7, 2, 2 + HV_IJC_BITS - 2));           /* ubfx x7, x7, #2, #bits - 1: the set */
    put(e, LDR_X(6, 28, HV_CPU_IJC_TAB + 8 * (e->flags & (HV_IJC_TABLES - 1))));
    put(e, ADD_LSL(6, 6, 7, 5));
    put(e, LDR_X(7, 6, 0));                                 /* way 0's tag */
    put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);            /* eor x7, x7, x15 */
    uint32_t to_way1 = e->n;
    put(e, CBNZ_X(7));
    put(e, LDR_X(6, 6, 8));
    put(e, BR_X(6));                                        /* hit: x0, x1 are the guest's */
    /* HV_IJC_WAY1=1: way 1 right after way 0, in the hot part, not out of line. A fill puts the new target in way 0 and
       moves the old one to way 1, where a hit stays, so a set used by two targets sends one of them out of line every
       time; on the iPad the first word there was 1.9-2.2% of translated-code samples (profiles t7, prof-spawn), more
       than way 0's own load. Five words more in the hot part for each BR and BLR. */
    int way1_hot = !p0 && hv_knob[HV_K_IJCWAY1];
    if (!p0 && !way1_hot) cold_on(e);
    link_here(e, to_way1, p0);
    put(e, LDR_X(7, 6, 16));                                /* way 1's */
    put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);
    uint32_t to_miss = e->n;
    int miss_from = e->in_cold;
    put(e, CBNZ_X(7));
    put(e, LDR_X(6, 6, 24));
    put(e, BR_X(6));
    if (way1_hot) cold_on(e);
    link_here(e, to_miss, miss_from);                       /* miss: x15 is the tag, so the VA is x15 ^ salt */
    if (rsalt) put_rsalt(e, 15, 7);
    else put(e, LDR_X(7, 28, salt));
    put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);            /* eor x7, x7, x15: the VA */
    put(e, STR_X(30, 28, HV_CPU_X(30)));
    put(e, LDR_X(15, 28, HV_CPU_IJC_THUNK));
    put(e, BLR_X(15));                                      /* the block exists? then the thunk goes there */
    put(e, e->flags | site);
    put(e, STP_X(0, 1, 28, 0));
    put(e, MOV_X(0, 7));
    if (check) {
        uint32_t to_common = e->n;
        put(e, B_OP);
        link_here(e, to_exit, p0);                          /* exit_req: x15 is the VA */
        put(e, STP_X(0, 1, 28, 0));
        put(e, MOV_X(0, 15));
        patch_branch(&e->w[to_common], (int64_t)e->n - to_common);
    }
    put(e, STR_X(0, 28, HV_CPU_PC));
    put_lit(e, 1, e->cur_pc);                               /* say where, for --stats */
    put(e, STR_X(1, 28, HV_CPU_MISS_SITE));
    put(e, LDR_X(1, 28, HV_CPU_EXIT));
    put(e, BR_X(1));
    if (!p0) cold_off(e);
}

/* A direct branch to another page through hv_xjump_thunk (the cache lookup in
   one shared copy): a BR, so the CPU's own stack of return addresses gets nothing it
   would use on the guest's next return. check: test exit_req first. */
static void put_xjump(Emit *e, uint64_t target, int check) {
    if (e->no_ijc || (e->flags & HV_BLOCK_ANYVA)) { /* its data would hold one address */
        put_pc(e, 15, target, 6);
        put_ijc_jump(e, e->no_ijc ? 1 : check);
        return;
    }
    if (!(e->n & 1)) put(e, 0xd503201f); /* nop: the data after the br starts 8-byte aligned */
    put(e, 0x10000007u | 3u << 5);       /* adr x7, data */
    put(e, LDR_X(15, 28, HV_CPU_XJUMP_THUNK));
    put(e, BR_X(15));
    put(e, (e->flags & 0x7fffffffu) | (check ? 1u << 31 : 0));
    put(e, 0);
    put(e, (uint32_t)target);
    put(e, (uint32_t)(target >> 32));
}

/* Leave the block with pc = target. */
static void put_exit(Emit *e, uint64_t target) {
    put(e, STP_X(0, 1, 28, 0));
    put_pc(e, 0, target, 1);
    put(e, STR_X(0, 28, HV_CPU_PC));
    put(e, LDR_X(1, 28, HV_CPU_EXIT));
    put(e, BR_X(1));
}

/* A direct branch to target. Within the block's own 16 KB page the exit is
   chainable: it jumps to the block whose entry the dispatcher stored in this
   exit's slot (plain data, so chaining never rewrites code), as long as nobody
   has asked the CPU to leave. The hit path touches only the free scratch
   registers, so guest x0/x1 stay live and the target needs no prologue. An
   empty slot leaves with its address in last_stub so the dispatcher can fill
   it. A same-page target always has the same physical mapping as this block,
   so the chain stays correct across page-table changes. Other pages go through
   the indirect-branch cache. */
/* plain: an ordinary branch, not an exit that synchronises (ISB, a system
   register write, an interrupt let through). One going forward (to a higher
   address than the branch) skips the exit_req check: blocks only run forward
   that way, so any loop of chained blocks still has a checked edge, and a CPU
   asked to leave reaches one soon. */
static int check_exits_always(void) {
    static int v = -1; /* HV_EXIT_CHECKS: check on every exit (debugging) */
    if (v < 0) v = getenv("HV_EXIT_CHECKS") != NULL;
    return v;
}

/* A direct branch to another page can chain too, if a check that the target
   page is still mapped where it was comes first: its TLB entry (the slot is
   known now, as the VA is) must allow fetching and hold the host addend the
   page had when this block was translated. The block the dispatcher chains
   it to must be in that physical page (chain() in dispatch.c). The addend is
   looked up now, in the translating CPU's page tables; 0 if it cannot be.
   A block good at any VA (hv_anyva) has the target page's host address instead of its addend: where the page is
   mapped, and so its TLB entry, are worked out as it runs. */
static uint64_t cross_addend(Emit *e, uint64_t target) {
    static int off = -1; /* HV_NO_XCHAIN: exits to other pages always look the target up */
    if (off < 0) off = getenv("HV_NO_XCHAIN") != NULL;
    HvCpu *cpu = hv_self;
    if (off || !cpu || e->no_ijc || !e->m->chain) return 0;
    uint64_t page = 0;
    if (e->flags & HV_BLOCK_ANYVA) {
        int64_t d = (int64_t)(target & ~HV_PAGE_OFF);
        if (e->m->anyva < 2 || d <= -(1 << 24) || d >= (1 << 24) || ((e->run_va ^ e->start) & HV_PAGE_OFF)) return 0;
        page = e->run_va & ~HV_PAGE_OFF;
        target += page;
        if (!hv_anyva(e->m, target, e->flags)) return 0;
        page = target & ~HV_PAGE_OFF; /* added to the addend: the host page */
    } else if (hv_anyva(e->m, target, e->flags)) return 0; /* page_va would not be set */
    /* This CPU's TLB first: an entry there is the mapping now. */
    int table = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    HvTlbEntry te = hv_tlb_at(cpu, (target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t tpage = target & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    if (te.exec_tag == hv_exec_key(tpage, te.addend)) return (uint64_t)te.addend + page;
    HvWalk w;
    hv_mmu_walk(cpu, target, HV_ACC_EXEC, (e->flags & HV_BLOCK_EL1) ? 1 : 0, &w);
    if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 0;
    uint64_t page_pa = w.pa & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    HvRam *ram = hv_ram_lookup(e->m, page_pa);
    if (!ram || page_pa + (1ull << HV_TLB_PAGE_BITS) - ram->pa > ram->size) return 0;
    return (uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - (target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) + page;
}

static int use_xjump(void) {
    static int v = -1; /* HV_INLINE_XJUMP: each direct branch to another page has its own cache lookup */
    if (v < 0) v = getenv("HV_INLINE_XJUMP") == NULL;
    return v;
}

static int far_stub(void) {
    static int v = -1;
    if (v < 0) v = !getenv("HV_FAR_STUB") || atoi(getenv("HV_FAR_STUB")) != 0;
    return v;
}

/* A B in the cold part to a shared way out of the chunk the block will be in (hv_translate_place). */
static void put_shared(Emit *e, uint32_t to) {
    e->shared[e->nshared].at = e->n, e->shared[e->nshared++].to = to; /* two an exit with a site at most */
    put(e, B_OP);
}

static void put_branch_exit(Emit *e, uint64_t target, int plain) {
    int check = !(plain && ((int64_t)target > (int64_t)e->cur_pc || plain == 2) && !check_exits_always());
    int p0 = e->in_cold;
    e->site_direct = 0;
    uint32_t slot_index = ~0u;
    int same_page = (target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page;
    uint64_t xa = same_page ? 0 : cross_addend(e, target);
    /* Only an exit the block keeps a site for (nsite) gets a slot: placing records where its code is, which is how
       an eviction knows the slot is free again once that code is gone. */
    if ((same_page || xa) && e->nsite < MAX_OOL) {
        /* Translations run in parallel. The counters are looked at before they are bumped, so that a long run with
           no eviction or flush cannot take them round past 2^32 and hand out a slot in use. */
        HvMachine *m = e->m;
        uint32_t k = __atomic_load_n(&m->slot_take, __ATOMIC_RELAXED) < m->nslot_free ? __atomic_fetch_add(&m->slot_take, 1, __ATOMIC_RELAXED) : ~0u;
        if (k < m->nslot_free) slot_index = m->slot_free[k]; /* freed by the last eviction */
        else if (__atomic_load_n(&m->nslots, __ATOMIC_RELAXED) < m->max_slots) {
            slot_index = __atomic_fetch_add(&m->nslots, 1, __ATOMIC_RELAXED);
            if (slot_index >= m->max_slots) slot_index = ~0u;
        } /* else out of slots until an eviction or flush: no chaining */
    }
    if (slot_index == ~0u && e->to_plain) { /* no other way there: this block without groups, then */
        e->overflow = 1;
        return;
    }
    if (slot_index == ~0u) {
        /* Another page may be remapped under us, so look it up by VA instead of chaining. */
        if (!same_page && use_xjump()) put_xjump(e, target, check);
        else {
            put_pc(e, 15, target, 6);
            put_ijc_jump(e, check);
        }
        return;
    }
    uint64_t *slot = &e->m->slots[slot_index];
    *slot = 0;
    e->m->slot_site[slot_index] = 0; /* until placed: what it held is a dropped block's */
    e->m->slot_stub[slot_index] = 0;
    e->m->slot_cond[slot_index] = 0;
    e->m->slot_xa[slot_index] = xa;
    e->m->slot_xpa[slot_index] = 0;
    e->m->slot_xnext[slot_index] = 0;
    e->m->slot_xprev[slot_index] = 0;
    e->m->slot_tseg[slot_index] = 0;
    e->m->slot_tprev[slot_index] = 0;
    e->m->slot_tnext[slot_index] = 0;
    uint32_t to_exit = ~0u, to_miss = ~0u;
    int moves = xa && (e->flags & HV_BLOCK_ANYVA);
    if (moves) {
        /* As below, with the page's VA from page_va; then page_va is the target's, which the exit's data is relative to. */
        int64_t d = (int64_t)(target & ~HV_PAGE_OFF);
        uint32_t off = HV_CPU_TLB + HV_TLB_X_OFF; /* EL0's table is the first */
        put(e, LDR_X(7, 28, HV_CPU_PAGE_VA));
        put_add_imm(e, 7, 7, d);
        put_lit(e, 15, xa);
        put(e, 0xcb000000u | 7 << 16 | 15 << 5 | 15);           /* sub x15, x15, x7: the addend if it is mapped so */
        put(e, 0xca000000u | 3u << 22 | 15 << 16 | 20 << 10 | 7 << 5 | 15); /* eor x15, x7, x15, ror #20: hv_exec_key */
        put(e, UBFM_X(6, 7, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
        put(e, ADD_LSL(6, 28, 6, 3));
        put(e, 0x91400000u | (off >> 12) << 10 | 6 << 5 | 6);   /* add x6, x6, #off & ~0xfff */
        put(e, LDR_X(6, 6, off & 0xfff));
        put(e, 0xca000000u | 15 << 16 | 6 << 5 | 6);            /* eor x6, x6, x15 */
        to_miss = e->n;
        put(e, CBNZ_X(6));
        put(e, STR_X(7, 28, HV_CPU_PAGE_VA));
    }
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 15); /* ldr w15, [x28, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | 15);                                         /* cbnz w15, slow (patched below) */
    }
    if (xa && !moves) {
        /* The target page's fetch tag: its VA and addend, against what they were. */
        int table = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
        uint32_t off = HV_CPU_TLB + HV_TLB_X_OFF + hv_tlb_code((uint32_t)(target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table) * 8u;
        put(e, 0x91400000u | (off >> 12) << 10 | 28 << 5 | 7);  /* add x7, x28, #off & ~0xfff */
        put(e, LDR_X(7, 7, off & 0xfff));
        put_key(e, 15, hv_exec_key(target & ~((1ull << HV_TLB_PAGE_BITS) - 1), (int64_t)xa));
        put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);            /* eor x7, x7, x15 */
        to_miss = e->n;
        put(e, CBNZ_X(7));                                      /* not mapped so now: the branch cache */
    }
    /* Chaining rewrites this B to go straight to the target block (one aligned
       B may be rewritten while other CPUs run it); until then, or when the
       target is out of B's range, it goes to the stub, into hv_chain_thunk. */
    uint32_t site_at = e->n;
    put(e, B_OP | 1);
    if (!p0) cold_on(e);
    link_here(e, site_at, p0);
    if (e->nsite < MAX_OOL) {
        e->site[e->nsite].slot = slot_index;
        e->site[e->nsite].flags = e->flags | (e->to_plain ? HV_BLOCK_PLAIN : 0);
        e->site[e->nsite].target = target;
        e->site[e->nsite].at = site_at;
        e->site[e->nsite].cold = (uint8_t)(p0 && !e->flat);
        e->site[e->nsite].stub = e->n;
        e->site[e->nsite].has_cond = 0;
        e->site[e->nsite++].stub_cold = (uint8_t)(e->in_cold && !e->flat);
        e->site_direct = !check && !xa;
    }
    if (e->short_exits) { /* see HV_EXITS_CHAIN: exit_req, the slot and leaving are all in hv_short_chain */
        if (check) link_here(e, to_exit, p0);
        uint64_t to = moves ? target & HV_PAGE_OFF : target;
        put(e, 0x10000007u | 2u << 5);                               /* adr x7, data */
        put_shared(e, HV_EXITS_CHAIN);
        put(e, slot_index | (e->flags & 15u) << HV_SHORT_TABLE | (e->flags & HV_BLOCK_ANYVA ? HV_SHORT_ANYVA : 0));
        put(e, (uint32_t)to);
        put(e, (uint32_t)(to >> 32));
        if (xa && (moves || !use_xjump() || e->no_ijc)) {
            link_here(e, to_miss, p0);
            if (use_xjump()) put_xjump(e, target, moves && check);
            else {
                put_pc(e, 15, target, 6);
                put_ijc_jump(e, moves && check);
            }
        } else if (xa) {
            link_here(e, to_miss, p0);
            put(e, 0x10000007u | (0x7ffffu & -3u) << 5);             /* adr x7, the same data */
            put_shared(e, HV_EXITS_LOOKUP);
        }
        if (!p0) cold_off(e);
        return;
    }
    /* Chained beyond the B's reach (128 MB; the code cache may be 1 GB), the B stays on the stub, and the stub
       follows the slot itself: a BR of its own, which the CPU predicts, where hv_chain_thunk's RET went somewhere
       other than its BLR's return address every time. An empty slot (not chained, or unchained meanwhile) goes on
       to the thunk. HV_FAR_STUB=0: always through the thunk. */
    uint32_t lit_at = ~0u;
    if (far_stub()) {
        lit_at = e->n;
        put(e, 0x58000000u | 15);                                    /* ldr x15, <the slot's address, below> */
        put(e, LDR_X(15, 15, 0));
        put(e, CBZ_X(15) | 2u << 5);                                 /* cbz x15, the thunk */
        put(e, BR_X(15));
    }
    if (check) link_here(e, to_exit, p0);                            /* asked to leave: the thunk, which sees it */
    put(e, STR_X(30, 28, HV_CPU_X(30)));
    put(e, LDR_X(15, 28, HV_CPU_CHAIN_THUNK));
    if ((e->n & 1) == 0) put(e, 0xd503201f);                         /* nop: the data starts 8-byte aligned */
    put(e, BLR_X(15));
    if (lit_at != ~0u) patch_branch(&e->w[lit_at], (int64_t)e->n - lit_at);
    put(e, (uint32_t)(uintptr_t)slot);
    put(e, (uint32_t)((uintptr_t)slot >> 32));
    uint64_t to = moves ? target & HV_PAGE_OFF : target;
    put(e, (uint32_t)to | (e->flags & HV_BLOCK_ANYVA ? 1u : 0u)); /* bit 0: relative to page_va */
    put(e, (uint32_t)(to >> 32));
    if (xa) {
        link_here(e, to_miss, p0);
        if (use_xjump()) put_xjump(e, target, moves && check); /* exit_req was checked above if it had to be */
        else {
            put_pc(e, 15, target, 6);
            put_ijc_jump(e, moves && check);
        }
    }
    if (!p0) cold_off(e);
}

/* Call hv_helper(cpu, info) and continue unless it leaves. */
/* Call hv_helper: guest x30 saved, a blr to hv_helper_thunk with x6 = its HvHelperInfo,
   and x0 reloaded when it comes back. Host x6 and x15 are clobbered. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op);

/* A group's failed check (HV_NO_COPIES), x7 = the address of its first byte: hv_group_thunk, which goes back to `retry` or
   comes back here. */
static void put_group_refill(Emit *e, const Group *g, int table, uint32_t retry) {
    uint32_t len = (uint32_t)(g->hi - g->lo), info = e->npool;
    e->npool += 2;
    put(e, STR_X(30, 28, HV_CPU_X(30)));
    put(e, LDR_X(15, 28, HV_CPU_GROUP_THUNK));
    e->fix[e->nfix++] = (LitFix){e->n, FIX_ADR, info, (uint8_t)(e->in_cold && !e->flat)};
    put(e, 0x10000006u); /* adr x6, info */
    put(e, BLR_X(15));
    uint32_t back = e->n - retry, flags = 1u << 9 | g->store | (uint32_t)table << 1; /* hv_tlb_refill's, for one byte: the thunk checks the range */
    if (back >= 1u << 13) e->overflow = 1;
    e->pool[info] = (1u << HV_TLB_PAGE_BITS) - (len > HV_TLB_ADJ + 1 ? len : HV_TLB_ADJ + 1);
    e->pool[info + 1] = (uint64_t)(flags << 8 | back << 19) << 32;
}

/* A memory slow path whose thunk may refill the TLB and resume at `retry`:
   the op word carries the refill flags (bits 18..8) and how far back retry is
   from where the helper would resume (bits 31..19, in words). */
static void put_helper_refill(Emit *e, uint64_t pc, uint32_t insn, uint32_t rflags, uint32_t retry) {
    put_helper(e, pc, insn, HV_OP_MEM);
    uint32_t resume = e->n; /* where BLR returns (thunk already reloads x0) */
    uint32_t back = resume - retry;
    if (back < (1u << 13) && rflags < (1u << 11)) e->pool[e->npool - 1] = (uint64_t)insn | (uint64_t)(HV_OP_MEM | (e->flags & HV_BLOCK_ANYVA ? HV_OP_ANYVA : 0) | rflags << 8 | back << 19) << 32;
}

/* The return address is where it goes back to, so the thunk's RET goes where the CPU expects
   and leaves its stack of return addresses as it was. The HvHelperInfo is in the pool. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op) {
    uint32_t info = e->npool;
    e->pool[info] = pc;
    if (e->flags & HV_BLOCK_ANYVA) op |= HV_OP_ANYVA;
    e->pool[info + 1] = (uint64_t)insn | (uint64_t)op << 32;
    e->npool += 2;
    put(e, STR_X(30, 28, HV_CPU_X(30)));
    put(e, LDR_X(15, 28, HV_CPU_HELPER_THUNK));
    e->fix[e->nfix++] = (LitFix){e->n, FIX_ADR, info, (uint8_t)(e->in_cold && !e->flat)};
    put(e, 0x10000006u); /* adr x6, info */
    put(e, BLR_X(15));
}

/* ---- scratch registers ---- */

/* Host registers that can be borrowed: any guest-allocated one, saved in cpu->spill. */
/* Host x6, x7 and x15 hold no guest register (guest x6, x7, x15 live in the
   HvCpu, like x18 and x28: they are the least used in compiled code), so they
   are free scratch: picked first and never spilled. */
static const uint8_t candidates[] = {6, 7, 15, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 8,
                                     16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30};

static int is_free(int reg) {
    return reg == 6 || reg == 7 || reg == 15;
}

static int pick(uint32_t *used) {
    for (unsigned i = 0; i < sizeof candidates; i++) {
        int r = candidates[i];
        if (!(*used & (1u << r))) {
            *used |= 1u << r;
            return r;
        }
    }
    return -1;
}

/* Free scratch registers need no saving; the rest go to cpu->spill in order. */
static int need_spill(const uint8_t *regs, int n, uint8_t *out) {
    int k = 0;
    for (int i = 0; i < n; i++)
        if (!is_free(regs[i])) out[k++] = regs[i];
    return k;
}

static void spill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, STP_X(r[i], r[i + 1], 28, HV_CPU_SPILL(i)));
    if (i < n) put(e, STR_X(r[i], 28, HV_CPU_SPILL(i)));
}

static void unspill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, LDP_X(r[i], r[i + 1], 28, HV_CPU_SPILL(i)));
    if (i < n) put(e, LDR_X(r[i], 28, HV_CPU_SPILL(i)));
}

/* Where a register the translator does not keep in a host register lives. */
static int is_stolen(int reg) {
    return reg == 18 || reg == 28 || is_free(reg);
}

static uint32_t slot_of(int reg) {
    return reg == 31 ? HV_CPU_SP : HV_CPU_X(reg);
}

/* ---- instruction groups ---- */

static void translate_copy(Emit *e, uint32_t insn) {
    uint32_t fields = hv_gpr_fields(insn);
    if (!fields) {
        put(e, insn);
        return;
    }
    int stolen[4] = {-1, -1, -1, -1}; /* per field: the guest register to rename, or -1 */
    uint32_t used = 0;
    int any = 0;
    for (int f = 0; f < 4; f++) {
        if (!(fields & (1u << f))) continue;
        int r = hv_field_reg(insn, f);
        used |= 1u << r;
        if (is_stolen(r)) { /* guest SP is the host SP while blocks run: copied as it is */
            stolen[f] = r;
            any = 1;
        }
    }
    if (!any) {
        put(e, insn);
        return;
    }
    /* One scratch per distinct stolen register; x6, x7 and x15 use their own host register. */
    int guest_of[4] = {-1, -1, -1, -1}, scratch_of[4];
    uint8_t regs[4];
    int n = 0;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (k < n && guest_of[k] != stolen[f]) k++;
        if (k == n) {
            guest_of[n] = stolen[f];
            scratch_of[n] = is_free(stolen[f]) ? stolen[f] : pick(&used);
            regs[n] = scratch_of[n];
            n++;
        }
    }
    spill(e, regs, n);
    /* All copied forms only write Rd but for MOVK and BFM (BFI, BFXIL), so what is in Rd alone
       needs no loading first. */
    int rd_read = (insn & 0x7f800000) == 0x72800000 || (insn & 0x7f800000) == 0x33000000 || hv_knob[HV_K_TEST3];
    for (int k = 0; k < n; k++) {
        int read = 0;
        for (int f = 0; f < 4; f++)
            if (stolen[f] == guest_of[k] && (f || rd_read)) read = 1;
        if (read) put(e, LDR_X(scratch_of[k], 28, slot_of(guest_of[k])));
    }
    uint32_t out = insn;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (guest_of[k] != stolen[f]) k++;
        out = hv_field_set(out, f, scratch_of[k]);
    }
    put(e, out);
    if (stolen[0] >= 0) { /* Rd was renamed: every copied form with an Rd field writes it */
        int k = 0;
        while (guest_of[k] != stolen[0]) k++;
        put(e, STR_X(scratch_of[k], 28, slot_of(stolen[0])));
    }
    unspill(e, regs, n);
}

/* Write a translation-time constant to guest register rd (31 is XZR here). */
static void put_const_to(Emit *e, int rd, uint64_t value) {
    if (rd == 31) return;
    if (!is_stolen(rd)) {
        put_lit(e, rd, value);
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put_lit(e, s, value);
    put(e, STR_X(s, 28, slot_of(rd)));
    unspill(e, &s, 1);
}

static void put_pc_to(Emit *e, int rd, uint64_t value) {
    if (rd == 31) return;
    if (!is_stolen(rd)) {
        put_pc(e, rd, value, 15);
        return;
    }
    put_pc(e, 15, value, 6);
    put(e, STR_X(15, 28, slot_of(rd)));
}

static void translate_pcrel(Emit *e, uint32_t insn, uint64_t pc) {
    int64_t imm = sext(((insn >> 5) & 0x7ffff) << 2 | ((insn >> 29) & 3), 21);
    uint64_t value = (insn >> 31) ? (pc & ~0xfffull) + ((uint64_t)imm << 12) : pc + imm;
    put_pc_to(e, insn & 0x1f, value);
}

/* Bits 54..48 take bit 55's value. Guest pointers are never signed, so for a
   canonical pointer this changes nothing; it only clears a stray PAC field. */
static void put_strip(Emit *e, int r) {
    if (r == 31) return;
    uint32_t used = 1u << r;
    if (!is_stolen(r)) {
        uint8_t t = pick(&used);
        spill(e, &t, 1);
        put(e, SBFM_X(t, r, 55, 55));
        put(e, BFM_X(r, t, 16, 6));
        unspill(e, &t, 1);
        return;
    }
    uint8_t regs[2];
    regs[0] = pick(&used);
    regs[1] = pick(&used);
    spill(e, regs, 2);
    put(e, LDR_X(regs[0], 28, slot_of(r)));
    put(e, SBFM_X(regs[1], regs[0], 55, 55));
    put(e, BFM_X(regs[0], regs[1], 16, 6));
    put(e, STR_X(regs[0], 28, slot_of(r)));
    unspill(e, regs, 2);
}

static void translate_pac(Emit *e, uint32_t insn) {
    if ((insn & 0xfffff01f) == 0xd503201f) { /* hint space */
        uint32_t imm = ((insn >> 8) & 0xf) << 3 | ((insn >> 5) & 7);
        if (imm == 7 || imm >= 28) put_strip(e, 30);       /* XPACLRI, AUTIASP and friends */
        else if (imm == 12 || imm == 14) put_strip(e, 17); /* AUTIA1716, AUTIB1716 */
        return;                                            /* PAC*: no-op */
    }
    int rd = insn & 0x1f;
    if ((insn & 0xffe0fc00) == 0x9ac03000) { /* PACGA: a fixed code keeps sign/verify pairs consistent */
        if (rd == 31) return;
        if (is_stolen(rd)) put(e, STR_X(31, 28, slot_of(rd)));
        else put(e, 0xd2800000u | rd); /* movz xd, #0 */
        return;
    }
    uint32_t opcode = (insn >> 10) & 0x3f;
    if (opcode >= 16 || (opcode & 4)) put_strip(e, rd); /* XPAC*, AUT* */
}

/* A knob that is 2 for hot code only (HV_HOT). */
static int for_this(const Emit *e, int knob) { return knob && (knob != 2 || !e->m->hot || e->again); }

/* HV_SUPERBLOCKS=1: a conditional branch does not end its block; the block goes
   on with the instruction after it (the taken side leaves out of line). */
static int superblocks(const Emit *e) {
    return e->region || for_this(e, hv_knob[HV_K_SUPERBLOCKS]);
}

/* The block may go on past a conditional branch at pc: the next instruction is
   in the same page and the block is not long already. */
static int go_on(Emit *e, uint64_t pc) {
    return ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && e->cur_i + 1 < (e->region ? (uint32_t)e->region : 48);
}

/* The taken side of the conditional branch just written. In a cluster's copy, a forward one leaves through the exit the
   branch itself has (a backward one's may have had its exit_req check hoisted into the hot part). */
static void put_cond_exit(Emit *e, uint64_t target, uint64_t pc, Ool o) {
    if (e->copying && (int64_t)target > (int64_t)pc && e->exit_ool[e->cur_i] >= 0 && e->nalias < HV_MAX_BLOCK_INSNS) {
        e->alias[e->nalias].at = e->n - 1;
        e->alias[e->nalias++].ool = (uint32_t)e->exit_ool[e->cur_i];
        return;
    }
    put_ool(e, o);
    if (!e->copying && e->cur_i < HV_MAX_BLOCK_INSNS) e->exit_ool[e->cur_i] = (int32_t)e->nool - 1;
}

/* Calls and returns the way the host's CPU can predict them. It keeps a stack of return
   addresses of its own, filled by its BL and used by its RET, and those are right nearly
   always, even in code run for the first time. A return reached through a register-indirect
   branch gets none of that, and a mispredicted branch costs some twenty instructions' time.
   So a guest call is a host BL, whose return address (H: the code for what follows the call)
   goes in a table by the guest's return address; a guest return that finds its own address
   there is a host RET to H. Otherwise the indirect-branch cache, as ever.

   A table and not a stack, so calls and returns don't wait for each other: a stack's top has
   to go through memory from each to the next. One table per block-flags value, so what H
   assumes about the CPU's state still holds; tags are VA ^ ret_salt, which changes whenever
   what is in the table may have gone out of date (see ret_new in mmu.c). Host x6, x7 and x15
   are free at a call and a return, and x30 is about to be set.

       bl   L
    H: (exit to the block after the call)
    L: add  x7, x28, #entry, lsl #12
       str  x30, [x7, #entry & 0xfff + 8]
       ldr  x30, =return address
       ldr  x6, [x28, #salt]
       eor  x6, x6, x30
       str  x6, [x7, #entry & 0xfff]                                    */
static int use_ras(const Emit *e) {
    return !hv_knob[HV_K_NO_RAS] && !e->no_ijc; /* HV_NO_RAS: every return through the indirect-branch cache */
}

static void put_call(Emit *e, uint64_t ret) {
    uint32_t off = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES + (((uint32_t)ret >> 2) & ((1u << HV_RET_BITS) - 1)) * 16;
    uint32_t to_l = e->n;
    put(e, 0x94000000u); /* bl L */
    if (e->flags & HV_BLOCK_ANYVA) {
        /* H: the callee may have been in another page. x30 is the return address, which the return just compared. */
        put_add_imm(e, 15, 30, -(int64_t)ret);
        put(e, STR_X(15, 28, HV_CPU_PAGE_VA));
        put_branch_exit(e, ret, 1);
        patch_branch(&e->w[to_l], (int64_t)e->n - to_l);
        /* L: the entry's place depends on the address, bit 14 on: worked out as put_return does. */
        put(e, MOV_X(6, 30)); /* not x15: a BLR's target is in it */
        put_pc(e, 30, ret, 30); /* at most a page: no temporary */
        put(e, UBFM_X(7, 30, 2, 2 + HV_RET_BITS - 1));
        put(e, ADD_LSL(7, 28, 7, 4));
        put(e, 0x91400000u | ((HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES) >> 12) << 10 | 7 << 5 | 7);
        put(e, STR_X(6, 7, 8));
        put(e, LDR_X(6, 28, HV_CPU_RET_SALT));
        put(e, 0xca000000u | 30 << 16 | 6 << 5 | 6);                      /* eor x6, x6, x30 */
        put(e, STR_X(6, 7, 0));
        return;
    }
    put_branch_exit(e, ret, 1);
    patch_branch(&e->w[to_l], (int64_t)e->n - to_l);
    put(e, 0x91400000u | (off >> 12) << 10 | 28 << 5 | 7);                /* add x7, x28, #off, lsl #12 */
    put(e, STR_X(30, 7, (off & 0xfff) + 8));
    put_lit(e, 30, ret);
    put(e, LDR_X(6, 28, HV_CPU_RET_SALT + 8 * (e->flags & HV_BLOCK_EL1)));
    put(e, 0xca000000u | 30 << 16 | 6 << 5 | 6);                          /* eor x6, x6, x30 */
    put(e, STR_X(6, 7, off & 0xfff));
}

/* The other half: a return. A miss goes through the indirect-branch cache. */
static void put_return(Emit *e) {
    uint32_t tab = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES;
    put(e, UBFM_X(7, 30, 2, 2 + HV_RET_BITS - 1));                        /* ubfx x7, x30, #2, #bits */
    put(e, ADD_LSL(7, 28, 7, 4));
    put(e, 0x91400000u | (tab >> 12) << 10 | 7 << 5 | 7);                 /* add x7, x7, #tab, lsl #12 */
    put(e, 0xa9400000u | 6 << 10 | 7 << 5 | 15);                          /* ldp x15, x6, [x7] */
    put(e, LDR_X(7, 28, HV_CPU_RET_SALT + 8 * (e->flags & HV_BLOCK_EL1)));
    put(e, 0xca000000u | 30 << 16 | 7 << 5 | 7);                          /* eor x7, x7, x30 */
    put(e, 0xca000000u | 7 << 16 | 15 << 5 | 15);                         /* eor x15, x15, x7 */
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(15));
    put(e, 0xd65f0000u | 6 << 5);                                         /* ret x6 */
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    link_here(e, to_miss, p0);
    put(e, MOV_X(15, 30));
    put_ijc_jump_site(e, 1, HV_IJC_SITE_RET);
    if (!p0) cold_off(e);
}

/* HV_HOIST_CHECK: a conditional branch back (a loop's) tests exit_req before it, in the hot part, where the test is
   one load and a branch not taken; its exit then needs none, so chaining takes the guest's branch straight to the
   target block, one taken branch an iteration (as forward ones are) where the exit's own test made it two. Asked to
   leave: the branch's condition again, and out to the dispatcher at whichever PC it picks. bare: the branch
   instruction with no offset, x15 free. */
static int hoist_check(Emit *e, uint64_t target, uint64_t pc) {
    return hv_knob[HV_K_HOIST] && (int64_t)target <= (int64_t)pc && !check_exits_always() && !e->no_ijc;
}

static void put_exit_to(Emit *e, uint64_t va) { /* to the dispatcher at va, guest x0/x1 kept */
    put(e, STP_X(0, 1, 28, 0));
    put_pc(e, 0, va, 1);
    put(e, STR_X(0, 28, HV_CPU_PC));
    put(e, LDR_X(1, 28, HV_CPU_EXIT));
    put(e, BR_X(1));
}

static void put_hoisted_check(Emit *e, uint32_t bare, uint64_t target, uint64_t pc) {
    put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 15); /* ldr w15, [x28, #exit_req] */
    uint32_t to_req = e->n;
    put(e, 0x35000000u | 15);                                         /* cbnz w15, asked (below) */
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    link_here(e, to_req, p0);
    uint32_t to_taken = e->n;
    put(e, bare);                                                     /* the guest's condition: taken? */
    put_exit_to(e, pc + 4);
    patch_branch(&e->w[to_taken], (int64_t)e->n - to_taken);
    put_exit_to(e, target);
    if (!p0) cold_off(e);
}

/* Ends the block (returns 1), or 0 for a conditional branch the block goes on past. */
static int translate_branch(Emit *e, uint32_t insn, uint64_t pc) {
    if ((insn & 0x7c000000) == 0x14000000) { /* B, BL */
        uint64_t target = pc + (sext(insn & 0x3ffffff, 26) << 2);
        if (insn >> 31) {
            if (use_ras(e)) put_call(e, pc + 4);
            else put_pc_to(e, 30, pc + 4);
        }
        put_branch_exit(e, target, 1);
        return 1;
    }
    if ((insn & 0xff000000) == 0x54000000) { /* B.cond, BC.cond */
        uint64_t target = pc + (sext((insn >> 5) & 0x7ffff, 19) << 2);
        uint32_t cond = insn & 0xf;
        if (cond >= 14) {
            put_branch_exit(e, target, 1);
            return 1;
        }
        int hoist = hoist_check(e, target, pc);
        if (hoist) put_hoisted_check(e, 0x54000000u | cond, target, pc);
        put(e, 0x54000000u | cond);
        put_cond_exit(e, target, pc, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
        if (superblocks(e) && go_on(e, pc)) return 0;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    /* CBZ/CBNZ (imm19) and TBZ/TBNZ (imm14) */
    int tb = (insn & 0x7e000000) == 0x36000000;
    uint64_t target = pc + (tb ? sext((insn >> 5) & 0x3fff, 14) << 2 : sext((insn >> 5) & 0x7ffff, 19) << 2);
    uint32_t bare = tb ? insn & ~(0x3fffu << 5) : insn & ~(0x7ffffu << 5);
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        int hoist = hoist_check(e, target, pc);
        if (hoist) put_hoisted_check(e, bare, target, pc);
        put(e, bare);
        put_cond_exit(e, target, pc, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
        if (superblocks(e) && go_on(e, pc)) return 0;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, slot_of(rt)));
    put(e, (bare & ~0x1fu) | s);
    put_cond_exit(e, target, pc, (Ool){.kind = OOL_EXIT, .pc = target, .nrestore = 1, .restore = {s}, .plain = 1});
    unspill(e, &s, 1);
    if (superblocks(e) && go_on(e, pc)) return 0;
    put_branch_exit(e, pc + 4, 1);
    return 1;
}

/* BR, BLR, RET and their PAC forms. Ends the block. The target is looked up
   inline in the indirect-branch cache for this block's flags: a hit jumps
   straight to the target block's first entry (which reloads guest x1 and x0);
   a miss leaves for the dispatcher, which fills the cache. Tags are VA ^ salt,
   and the salt changes whenever mappings or code change. */
static void translate_branch_reg(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t opc = (insn >> 21) & 3;
    int rn = (insn >> 5) & 0x1f;
    if (opc == 2 && ((insn >> 11) & 0x1f) == 1) rn = 30; /* RETAA, RETAB: the Rn field is all ones, the target is x30 */
    if (opc == 2 && rn == 30 && use_ras(e)) { /* RET, the usual way out of a function */
        put_return(e);
        return;
    }
    if (is_stolen(rn)) put(e, LDR_X(15, 28, slot_of(rn)));
    else put(e, MOV_X(15, rn));                             /* 31 is XZR here */
    if (opc == 1) {                                         /* BLR: after reading Rn */
        if (use_ras(e)) put_call(e, pc + 4);
        else put_pc(e, 30, pc + 4, 6);
    }
    put_ijc_jump_site(e, 1, HV_IJC_SITE_BR);
}

/* Loads and stores. A, T and U are borrowed host registers: A holds the guest
   address and then the host address, T and U index the TLB and then stand in
   for x18/x28 operands. A miss goes out of line to hv_mem_emulate, which does
   the whole instruction (writeback included) and comes back to the join. */
static void translate_mem(Emit *e, uint32_t insn, uint64_t pc);
static void put_load_field(Emit *e, int rt, uint32_t off);
static void put_store_field(Emit *e, int rt, uint32_t off);

/* LDXR/LDAXR and STXR/STLXR (not the pairs), the way QEMU does them: LDXR is
   an ordinary load that records the address, size and value; STXR, if the
   address still matches, is a compare-and-swap of that value (CASAL, through
   the ordinary fast path), and succeeds if memory still held it. Another CPU's
   store in between makes it fail, and so does an exception (which clears the
   address), as on hardware; only an ABA change goes unnoticed. */
static void translate_excl(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t size = insn >> 30;
    int rn = (insn >> 5) & 0x1f, rt = insn & 0x1f, rs = (insn >> 16) & 0x1f;
    int load = (insn >> 22) & 1;
    if (!load && (rs == 31 || rs == rt || rs == rn)) { /* the status register is the CAS's compare value: keep these in C */
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    int a = rn;
    if (rn == 31) {
        put(e, ADD_SP_TO(15));
        a = 15;
    } else if (is_stolen(rn)) {
        put(e, LDR_X(15, 28, slot_of(rn)));
        a = 15;
    }
    if (load) {
        put(e, STR_X(a, 28, HV_CPU_EXCL_ADDR));
        put(e, 0x52800006u | (1u << size) << 5);                /* movz w6, #bytes */
        put(e, 0xb9000000u | (HV_CPU_EXCL_SIZE / 4) << 10 | 28 << 5 | 6); /* str w6, [x28, #excl_size] */
        if ((insn >> 15) & 1) /* LDAXR: keep the acquire (other CPUs' stores must be seen in order) */
            translate_mem(e, size << 30 | 0x08dffc00u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldar{b,h} rt, [rn] */
        else
            translate_mem(e, size << 30 | 0x39400000u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldr{b,h} rt, [rn] */
        put_store_field(e, rt, HV_CPU_EXCL_VAL);
        return;
    }
    put(e, LDR_X(6, 28, HV_CPU_EXCL_ADDR));
    put(e, 0xca000000u | (uint32_t)a << 16 | 6 << 5 | 6); /* eor x6, x6, xa */
    uint32_t to_fail = e->n;
    put(e, CBNZ_X(6));
    put(e, 0x92800006u);                                   /* movn x6, #0: the monitor clears either way */
    put(e, STR_X(6, 28, HV_CPU_EXCL_ADDR));
    put_load_field(e, rs, HV_CPU_EXCL_VAL);                /* rs = the value LDXR saw */
    translate_mem(e, size << 30 | 0x08e0fc00u | (uint32_t)rs << 16 | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* casal */
    /* rs now holds what memory held: success if that is what LDXR saw. */
    if (is_stolen(rs)) put(e, LDR_X(7, 28, slot_of(rs)));
    else put(e, MOV_X(7, rs));
    put(e, LDR_X(6, 28, HV_CPU_EXCL_VAL));
    put(e, 0xca000000u | 7 << 16 | 6 << 5 | 6);            /* eor x6, x6, x7 */
    uint32_t to_lost = e->n;
    put(e, CBNZ_X(6));
    put_const_to(e, rs, 0);
    uint32_t to_done = e->n;
    put(e, B_OP);
    patch_branch(&e->w[to_fail], (int64_t)e->n - to_fail);
    put(e, 0x92800006u);
    put(e, STR_X(6, 28, HV_CPU_EXCL_ADDR));
    patch_branch(&e->w[to_lost], (int64_t)e->n - to_lost);
    put_const_to(e, rs, 1);
    patch_branch(&e->w[to_done], (int64_t)e->n - to_done);
}

/* An access of a live group in a region (HV_REGIONS): role 1 checks the whole range first. x15: H; x6, x7: the check's,
   and stand-ins for guest registers kept in the HvCpu. */
/* A new site (HvCpu.sites): where it is, or 0: none is free (HV_HOT). store: what it is for writes, if only in part. base: the
   address's base register (31: SP), or -1; regoff: it is at a register offset (HV_SITE_STACK_REGS). With HV_SITE_STACK, what is off the stack goes round in the last ones of its part
   (HV_SITES_STACK_READ, _WRITE), and the rest in the others: never a read's for a write, nor the other way round. */
static uint32_t site_new(Emit *e, int store, int base, int regoff) {
    int stack = (base == 31 && (e->site_stack & HV_SITE_STACK_SP)) || (base == 29 && (e->site_stack & HV_SITE_STACK_FP));
    if ((e->site_stack & HV_SITE_STACK_ONLY) && !e->again && !stack && !(regoff && (e->site_stack & HV_SITE_STACK_REGS))) return 0;
    if (e->again && !stack) {
        uint32_t n = hv_hot_site(e->m, e->again, store);
        e->site_round = e->again;
        return n == ~0u ? 0 : HV_CPU_SITES + n * (uint32_t)sizeof(HvSite);
    }
    uint32_t first = store ? HV_SITES_READ : 0, of = store ? HV_SITES - HV_SITES_READ : HV_SITES_READ, *next = &e->m->next_site[store];
    if (e->site_stack) {
        uint32_t part = store ? HV_SITES_STACK_WRITE : HV_SITES_STACK_READ;
        if (stack) /* (HV_HOT's own are never these: hv_hot_site) */
            first += of - part, of = part, next = &e->m->next_ssite[store];
        else
            of -= part;
    }
    uint32_t n = __atomic_fetch_add(next, 1, __ATOMIC_RELAXED);
    e->site_round = n / of & 0xffff;
    return HV_CPU_SITES + (first + n % of) * (uint32_t)sizeof(HvSite);
}
_Static_assert(HV_SITES_STACK_READ < HV_SITES_READ && HV_SITES_STACK_WRITE < HV_SITES - HV_SITES_READ, "HV_SITE_STACK's parts");

/* HV_KSITES: a new entry of HvCpu.ksites, in the part of the block's TLB table and of what it is for. They go round, as sites do
   without HV_HOT (the kernel's code is not translated again). */
static uint32_t ksite_new(Emit *e, int store) {
    uint32_t t = (e->flags & HV_BLOCK_PAN) ? 1 : 0, of = store ? HV_KSITES_TABLE - HV_KSITES_READ : HV_KSITES_READ;
    uint32_t n = __atomic_fetch_add(&e->m->next_ksite[t][store ? 1 : 0], 1, __ATOMIC_RELAXED) % of;
    return HV_CPU_KSITES + (t * HV_KSITES_TABLE + (store ? HV_KSITES_READ : 0) + n) * (uint32_t)sizeof(HvSite);
}

/* ldr xR, [x28, #at], also past a load's reach (HvCpu.ksites): then the 4 KB first, into xR. */
static void put_cpu_load(Emit *e, int r, uint32_t at) {
    if (at < 0x8000) {
        put(e, LDR_X(r, 28, at));
        return;
    }
    put(e, 0x91400000u | (at >> 12) << 10 | 28u << 5 | (uint32_t)r); /* add xR, x28, #at & ~0xfff */
    put(e, LDR_X(r, r, at & 0xfff));
}

/* HV_SITE_STAT: counts a miss of the site made last (HvSiteStat). xP and xA are free; no flags. */
static void put_site_stat(Emit *e, uint32_t site, int P, int A) {
    uint32_t at = (uint32_t)offsetof(HvCpu, site_stat), lo = at & 0xfff, by = lo + (uint32_t)offsetof(HvSiteStat, by) + (site - HV_CPU_SITES) / (uint32_t)sizeof(HvSite) * 2, r = e->site_round;
    put(e, 0x91400000u | (at >> 12) << 10 | 28 << 5 | (uint32_t)P);                      /* add xP, x28, #at & ~0xfff */
    put(e, LDR_X(A, P, lo + offsetof(HvSiteStat, misses)));
    put_add_imm(e, A, A, 1);
    put(e, STR_X(A, P, lo + offsetof(HvSiteStat, misses)));
    put(e, LDR_X(A, 28, site));
    uint32_t dropped = e->n;
    put(e, 0xb7000000u | 31u << 19 | (uint32_t)A);                                        /* tbnz xA, #63: HV_TLB_INVALID, dropped since */
    put(e, 0x79400000u | by / 2 << 10 | (uint32_t)P << 5 | (uint32_t)A);                 /* ldrh wA, [xP, #by]: whose it was */
    put(e, 0xd1000000u | (r & 0xfff) << 10 | (uint32_t)A << 5 | (uint32_t)A);
    put(e, 0xd1400000u | (r >> 12) << 10 | (uint32_t)A << 5 | (uint32_t)A);
    uint32_t own = e->n;
    put(e, CBZ_X(A));                                                                     /* its own, for another page */
    put(e, LDR_X(A, P, lo + offsetof(HvSiteStat, taken)));
    put_add_imm(e, A, A, 1);
    put(e, STR_X(A, P, lo + offsetof(HvSiteStat, taken)));
    uint32_t mine = e->n;
    put(e, B_OP);
    patch_branch(&e->w[dropped], (int64_t)e->n - dropped);
    put(e, LDR_X(A, P, lo + offsetof(HvSiteStat, empty)));
    put_add_imm(e, A, A, 1);
    put(e, STR_X(A, P, lo + offsetof(HvSiteStat, empty)));
    patch_branch(&e->w[mine], (int64_t)e->n - mine);
    put(e, 0xd2800000u | r << 5 | (uint32_t)A);                                           /* movz xA, #r: it is this one's now */
    put(e, 0x79000000u | by / 2 << 10 | (uint32_t)P << 5 | (uint32_t)A);                 /* strh */
    patch_branch(&e->w[own], (int64_t)e->n - own);
}

/* HV_SITE_STAT: one more check of a user site, on the way its hits and misses both go on by (HvCpu.site_checks). xP is free. */
static void put_site_count(Emit *e, uint32_t site, int P) {
    if (!hv_knob[HV_K_SITESTAT] || site >= HV_CPU_KSITES || site < HV_CPU_SITES) return;
    put(e, LDR_X(P, 28, HV_CPU_SITE_CHECKS));
    put_add_imm(e, P, P, 1);
    put(e, STR_X(P, 28, HV_CPU_SITE_CHECKS));
}

/* The site's check for the `bytes` bytes at the address in register addr: xA is their addend, unless it branches (the word returned) for
   another page than the site's. xP is spoiled. By page numbers, which HV_TLB_INVALID is not (HvSite): no address passes for an empty
   site, nor one that has every bit of the page different. */
static uint32_t put_site_check(Emit *e, uint32_t site, int addr, int64_t bytes, int P, int A) {
    put_cpu_load(e, P, site);
    if (bytes > 1) { /* the last byte's page too */
        put_add_imm(e, A, addr, bytes - 1);
        put(e, EOR_LSR(A, P, A, HV_TLB_PAGE_BITS));
    }
    put(e, EOR_LSR(P, P, addr, HV_TLB_PAGE_BITS));
    if (bytes > 1) put(e, 0xaa000000u | (uint32_t)A << 16 | (uint32_t)P << 5 | (uint32_t)P); /* orr P, P, A */
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(P));
    put_cpu_load(e, A, site + 8);
    return to_miss;
}

/* HV_SITE_ROT: the same check for one access of 2, 4 or 8 bytes in two words fewer: the address rotated by 14 bits puts its
   page number where the site's is and its offset in the page above it, so one AND keeps both whether the page is the site's
   and whether the address is a multiple of the size, which an access that leaves its page never is. A misaligned one takes
   the lookup out of line, which is exact, every time. AND and CBNZ, not TST and B.NE: the guest's flags may be in the
   host's across the access (a CMP, the load, a B.EQ). */
static uint32_t put_site_check_rot(Emit *e, uint32_t site, int addr, int64_t bytes, int P, int A) {
    uint32_t len = 50u + (uint32_t)__builtin_ctzll((uint64_t)bytes); /* the page number's 50 bits and the alignment's */
    put_cpu_load(e, P, site);
    put(e, 0xcac00000u | (uint32_t)addr << 16 | (uint32_t)HV_TLB_PAGE_BITS << 10 | (uint32_t)P << 5 | (uint32_t)P); /* eor P, P, addr, ror #14 */
    put(e, 0x92400000u | (len - 1) << 10 | (uint32_t)P << 5 | (uint32_t)P);                                       /* and P, P, #(1 << len) - 1 */
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(P));
    put_cpu_load(e, A, site + 8);
    return to_miss;
}

/* Remember addr's page at k (HvCpu.stack_page, and its addend after it), if it has a write entry. T: the entry in tlb_w, less tlb.
   T and U are spoiled. Written down first, then looked up: see hv_stack_drop. The look is the whole check, so an entry that is
   empty, another page's or dropped meanwhile is never what is remembered. */
static void put_stack_fill(Emit *e, uint32_t k, int addr, int T, int U, uint32_t tlb) {
    put(e, LDR_X(U, T, tlb + 8));
    put(e, STR_X(U, 28, k + 8));
    put(e, UBFM_X(U, addr, HV_TLB_PAGE_BITS, 63));
    put(e, STR_X(U, 28, k));
    put(e, 0xd5033bbf);                             /* dmb ish */
    put(e, LDR_X(U, T, tlb));
    put(e, SUB_X(U, addr, U));
    put_add_imm(e, U, U, -HV_TLB_ADJ);              /* the offset in the page */
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    uint32_t to_same = e->n;
    put(e, 0xb4000000u | (uint32_t)U);              /* cbz U */
    put_mov_imm(e, U, HV_TLB_INVALID, 4);
    put(e, STR_X(U, 28, k));
    patch_branch(&e->w[to_same], (int64_t)e->n - to_same);
}

/* Its miss, in the cold part: the lookup in TLB table `table`, with a branch to `slow` for what the TLB does not have, and the site gets
   what it finds. Goes on to `hit` in the hot part. HV_KSITES (a site in HvCpu.ksites): only a page of the kernel's half is remembered. */
static void put_site_miss(Emit *e, uint32_t site, int table, int addr, int64_t bytes, int store, int P, int A, uint32_t hit, Ool slow) {
    int k = site >= HV_CPU_KSITES;
    if (hv_knob[HV_K_SITESTAT] && !k) put_site_stat(e, site, P, A);
    uint32_t tlb = put_tlb_slot(e, P, addr, table, store);
    put(e, LDR_X(A, P, tlb));
    put(e, SUB_X(A, addr, A));
    put_add_imm(e, A, A, bytes - 1 - HV_TLB_ADJ); /* exactly: what is always in a page's last bytes must get its entry too */
    put(e, UBFM_X(A, A, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(A));
    slow.tag_off = tlb;
    put_ool(e, slow);
    put(e, LDR_X(A, P, tlb + 8));
    if (k) {
        uint32_t lo = site & 0xfff, user = e->n;
        put(e, 0xb6000000u | 23u << 19 | (uint32_t)addr);             /* tbz addr, #55: a user page, not remembered */
        put(e, 0x91400000u | (site >> 12) << 10 | 28u << 5 | (uint32_t)P); /* add P, x28, #site & ~0xfff */
        put(e, STR_X(A, P, lo + 8));
        put(e, UBFM_X(A, addr, HV_TLB_PAGE_BITS, 63));
        put(e, STR_X(A, P, lo));
        put(e, LDR_X(A, P, lo + 8));
        put(e, STR_X(28, 28, HV_CPU_KSITES_USED)); /* anything but 0 */
        patch_branch(&e->w[user], (int64_t)e->n - user);
    } else {
    put(e, UBFM_X(P, addr, HV_TLB_PAGE_BITS, 63));
    put(e, STR_X(A, 28, site + 8));
    put(e, STR_X(P, 28, site));
    put(e, STR_X(28, 28, HV_CPU_SITES_USED)); /* anything but 0 */
    }
    put(e, B_OP);
    plink(e, e->n - 1, 1, hit, 0);
}

/* HV_KSTACK: EL1 accesses off SP look at the page the stack was last in (HvCpu.kstack) before the TLB. In first translations
   too (HV_HOT): there is one page, not one for each instruction. */
static int kstack_here(const Emit *e, const HvMemOp *op) {
    return e->m->kstack && (e->flags & HV_BLOCK_EL1) && op->rn == 31 && (op->kind == HV_MEM_SINGLE || op->kind == HV_MEM_PAIR) &&
           (op->mode == HV_ADDR_OFFSET || op->mode == HV_ADDR_PRE || op->mode == HV_ADDR_POST) && !op->align && !op->unpriv &&
           !e->m->big_lock_on && !e->region && !(e->nogroup && e->ngrp) /* a group's plain copy */ && !e->in_cold && !e->flat && !e->slow_mem;
}

/* The way of a miss, in the cold part: the usual lookup (on to `slow` if that misses too), then the page's write entry, if it has
   one, is what is remembered; back to hit with U = the addend. */
static void put_kstack_miss(Emit *e, int table, int addr, int64_t bytes, int store, int T, int U, uint32_t hit, Ool slow) {
    uint32_t k = HV_CPU_KSTACK + (uint32_t)sizeof(HvSite) * (uint32_t)(table - 1);
    uint32_t tlb = put_tlb_slot(e, T, addr, table, store);
    put(e, LDR_X(U, T, tlb));
    put(e, SUB_X(U, addr, U));
    put_add_imm(e, U, U, bytes - 1 - HV_TLB_ADJ); /* exactly: what is always in a page's last bytes must get its entry too */
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    slow.tag_off = tlb;
    put_ool(e, slow);
    if (!store) put(e, 0x91400000u | (HV_TLB_W_OFF >> 12) << 10 | (uint32_t)T << 5 | (uint32_t)T); /* the page's write entry, or one of no use */
    put_stack_fill(e, k, addr, T, U, tlb);
    put_tlb_slot(e, T, addr, table, store); /* this access's own again: a page one may only read has no addend in tlb_w */
    put(e, LDR_X(U, T, tlb + 8));
    put(e, B_OP);
    plink(e, e->n - 1, 1, hit, 0);
}

/* HV_KLINEAR: EL1 loads (and groups of loads alone) look in HvCpu.klinear before the TLB, if their base is not SP or x29: kernel
   stacks are mapped page by page, never in a linear chunk, and would only miss. Not in a group's plain copy, which seldom runs. */
static int klinear_here(const Emit *e, int base) {
    return e->m->klinear && (e->flags & HV_BLOCK_EL1) && base != 31 && base != 29 && !e->m->big_lock_on && !e->region && !(e->nogroup && e->ngrp) &&
           !e->in_cold && !e->flat && !e->slow_mem;
}

/* Its check for the `bytes` bytes at the address in register addr (a group's range: more than 16): xU is their addend, unless it
   branches (the word returned) for the TLB. As the TLB's check, by the chunk instead of the page, in a table of 2 KB: no address
   hits a slot with none in it (hv_klinear_empty), nor one in the slot of another chunk, nor one whose last byte is past the chunk.
   xT is spoiled. */
static uint32_t put_klinear_check(Emit *e, int addr, int64_t bytes, int T, int U) {
    put(e, UBFM_X(T, addr, HV_KLINEAR_BITS, 31));                                             /* ubfx T, addr, #25, #7: the slot */
    put(e, ADD_LSL(T, 28, T, 4));
    put(e, 0x91400000u | (HV_CPU_KLINEAR >> 12) << 10 | (uint32_t)T << 5 | (uint32_t)T);       /* add T, T, #HV_CPU_KLINEAR & ~0xfff */
    put(e, LDR_X(U, T, HV_CPU_KLINEAR & 0xfff));
    put(e, SUB_X(U, addr, U));
    if (bytes > HV_TLB_ADJ + 1) put_add_imm(e, U, U, bytes - 1 - HV_TLB_ADJ);
    put(e, UBFM_X(U, U, HV_KLINEAR_BITS, 63));
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(U));
    put(e, LDR_X(U, T, (HV_CPU_KLINEAR & 0xfff) + 8));
    return to_miss;
}
_Static_assert(GROUP_SPAN <= 4096 && (HV_CPU_KLINEAR & 0xfff) % 8 == 0, "no address may hit an empty slot of HvCpu.klinear (hv_klinear_empty)");

/* Its miss, in the cold part: the TLB's check (exact, as put_site_miss's), on to `slow` if that misses too, else back to `hit` with xU
   the addend. A refill there may fill the chunk (hv_tlb_refill). */
static void put_klinear_miss(Emit *e, int table, int addr, int64_t bytes, int T, int U, uint32_t hit, Ool slow) {
    uint32_t tlb = put_tlb_slot(e, T, addr, table, 0);
    put(e, LDR_X(U, T, tlb));
    put(e, SUB_X(U, addr, U));
    put_add_imm(e, U, U, bytes - 1 - HV_TLB_ADJ);
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    slow.tag_off = tlb;
    put_ool(e, slow);
    put(e, LDR_X(U, T, tlb + 8));
    put(e, B_OP);
    plink(e, e->n - 1, 1, hit, 0);
}

static int sites_here(const Emit *e) {
    return e->sites > 0 && !e->m->big_lock_on && !(e->flags & HV_BLOCK_EL1) && !e->in_cold && !e->flat && !e->slow_mem;
}

/* HV_KSITES: does `what` (HV_KSITES_*) of the kernel's code get a site here? Not in a group's plain copy, which seldom runs. */
static int ksites_here(const Emit *e, int what) {
    return (e->m->ksites & what) && (e->flags & HV_BLOCK_EL1) && !e->m->big_lock_on && !e->region && !(e->nogroup && e->ngrp) && !e->in_cold && !e->flat &&
           !e->slow_mem;
}

static void translate_grouped(Emit *e, const HvMemOp *op, const Group *g, int role) {
    uint32_t held = HV_CPU_GADDEND + 8 * g->slot;
    if (role == 1 && op->rn == 31 && e->stack && !(e->flags & HV_BLOCK_EL1)) {
        /* HV_STACK: the page the stack was last in, no TLB lookup. Both ends must be in it: there is no slot here to tell the
           page below from this one, as a lookup's does. As a write entry's, which the guest may read through too. */
        if (g->lo) put_add_imm(e, 6, 31, g->lo);
        else put(e, ADD_SP_TO(6));
        uint32_t to_miss = put_site_check(e, HV_CPU_STACK_PAGE, 6, g->hi - g->lo, 7, 15);
        put(e, ADD_LSL(15, 6, 15, 0));
        put(e, STR_X(15, 28, held));
        /* A miss fills it for the next time and does these accesses one by one. */
        int p0 = e->in_cold;
        if (!p0) cold_on(e);
        link_here(e, to_miss, p0);
        uint32_t tlb = put_tlb_slot(e, 7, 6, 0, 1);
        put_stack_fill(e, HV_CPU_STACK_PAGE, 6, 7, 15, tlb);
        put(e, B_OP);
        put_ool(e, (Ool){.kind = OOL_COPY, .pc = e->cur_i});
        if (!p0) cold_off(e);
    } else if (role == 1) {
        int64_t len = g->hi - g->lo;
        int at = 6; /* the register with the range's first address */
        if (g->lo) put_add_imm(e, 6, op->rn, g->lo); /* ADD and SUB (immediate) read SP as register 31 */
        else if (op->rn == 31) put(e, ADD_SP_TO(6));
        else at = op->rn;
        uint32_t site = sites_here(e) && e->gsites & (g->store ? HV_GSITES_STORE_GROUPS : HV_GSITES_LOAD_GROUPS) ? site_new(e, g->store ? 1 : 0, op->rn, 0) : 0;
        if (site) {
            /* HV_GSITES: the page this group was last in first, as a single load does (see translate_mem). */
            uint32_t to_miss = put_site_check(e, site, at, len, 7, 15);
            uint32_t hit = e->n;
            put_site_count(e, site, 7);
            put(e, ADD_LSL(15, at, 15, 0));
            put(e, STR_X(15, 28, held));
            cold_on(e);
            link_here(e, to_miss, 0);
            put_site_miss(e, site, 0, at, len, g->store, 7, 15, hit, (Ool){.kind = OOL_COPY, .pc = e->cur_i});
            cold_off(e);
        } else {
        uint32_t tlb = put_tlb_slot(e, 7, at, !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1, g->store);
        put(e, LDR_X(15, 7, tlb));
        put(e, SUB_X(15, at, 15));
        if (len > HV_TLB_ADJ + 1) put_add_imm(e, 15, 15, len - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(15, 15, HV_TLB_PAGE_BITS, 63));
        put(e, CBNZ_X(15));
        put_ool(e, (Ool){.kind = OOL_COPY, .pc = e->cur_i});
        put(e, LDR_X(15, 7, tlb + 8));
        put(e, ADD_LSL(15, at, 15, 0));
        put(e, STR_X(15, 28, held));
        }
    } else if (e->h_prev != g->slot + 1) {
        put(e, LDR_X(15, 28, held));
    }
    e->h_live = g->slot + 1;

    int pair = op->kind == HV_MEM_PAIR;
    int64_t off = e->goff[e->cur_i] - g->lo, scale = 1ll << op->size;
    int scaled = off % scale == 0 && off / scale < (pair ? 64 : 4096);
    int A = 15, rt = op->rt, rt2 = op->rt2;
    int rt_stolen = !op->vec && is_stolen(rt), rt2_stolen = pair && !op->vec && is_stolen(rt2);
    if (!scaled && (pair || off >= 256)) {
        A = rt2_stolen ? 15 : 6;
        put_add_imm(e, A, 15, off);
        off = 0, scaled = 1;
        if (A == 15) e->h_live = 0;
    }
    if (rt_stolen) rt = 7;
    if (rt2_stolen) rt2 = op->rt2 == op->rt ? 7 : 6;
    if (op->store) {
        if (rt_stolen) put(e, LDR_X(7, 28, slot_of(op->rt)));
        if (rt2_stolen && rt2 != rt) put(e, LDR_X(6, 28, slot_of(op->rt2)));
    }
    uint32_t regs = (uint32_t)A << 5 | (uint32_t)rt, size, opc;
    if (pair) {
        opc = op->vec ? op->size - 2u : (op->sign ? 1u : op->size == 3 ? 2u : 0u);
        put(e, opc << 30 | 0x29000000u | (uint32_t)op->vec << 26 | (uint32_t)op->load << 22 | (uint32_t)(off / scale) << 15 | (uint32_t)rt2 << 10 | regs);
    } else {
        if (op->vec) size = op->size == 4 ? 0 : op->size, opc = (op->size == 4 ? 2u : 0u) | op->load;
        else size = op->size, opc = op->store ? 0 : op->sign == 64 ? 2 : op->sign == 32 ? 3 : 1;
        uint32_t common = size << 30 | (uint32_t)op->vec << 26 | opc << 22 | regs;
        put(e, common | (scaled ? 0x39000000u | (uint32_t)(off / scale) << 10 : 0x38000000u | (uint32_t)off << 12)); /* LDR, STR or LDUR, STUR */
    }
    if (op->load) {
        if (rt_stolen) put(e, STR_X(7, 28, slot_of(op->rt)));
        if (rt2_stolen && rt2 != rt) put(e, STR_X(6, 28, slot_of(op->rt2)));
    }
    if (op->mode == HV_ADDR_PRE || op->mode == HV_ADDR_POST) put_add_imm(e, op->rn, op->rn, op->imm); /* an ordinary register or SP */
}

static void translate_mem(Emit *e, uint32_t insn, uint64_t pc) {
    HvMemOp op;
    if (hv_mem_decode(insn, &op) != 0) {
        put_helper(e, pc, insn, HV_OP_UNDEF);
        return;
    }
    static int c_excl = -1; /* HV_C_EXCL: keep every exclusive on the C path (debugging) */
    if (c_excl < 0) c_excl = getenv("HV_C_EXCL") != NULL;
    if (op.kind == HV_MEM_EXCL && op.bytes == 1u << op.size && !e->slow_mem && !c_excl) {
        translate_excl(e, insn, pc);
        return;
    }
    /* CASP on the host address, as the guest wrote it, when its two pairs are guest registers that live
       in their own host registers (pairs must be even and consecutive: no stand-ins). macOS 27 runs tens of
       thousands a second, and each took the helper. */
    int casp = op.kind == HV_MEM_CASP;
    if (casp && (is_stolen(op.rs) || is_stolen(op.rs + 1) || is_stolen(op.rt) || is_stolen((op.rt + 1) & 31))) casp = -1;
    if (e->slow_mem || op.kind == HV_MEM_EXCL || casp < 0) {
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    if (casp) op.align = 1; /* a misaligned one goes to the helper, which raises the alignment fault */
    if (e->region && !e->nogroup && e->gid[e->cur_i] >= 0 && e->grp[e->gid[e->cur_i]].live) {
        translate_grouped(e, &op, &e->grp[e->gid[e->cur_i]], e->grole[e->cur_i]);
        return;
    }
    int literal = op.mode == HV_ADDR_LITERAL;
    int vec_kind = op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE;
    int pair = op.kind == HV_MEM_PAIR;
    int rmw = op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC || casp;
    int rm_used = op.mode == HV_ADDR_REG || (vec_kind && op.mode == HV_ADDR_POST && op.rm != 31);

    uint32_t used = 0;
    if (!literal) used |= 1u << op.rn;
    if (!op.vec) used |= 1u << op.rt | (pair ? 1u << op.rt2 : 0);
    if (rm_used) used |= 1u << op.rm;
    if (rmw) used |= 1u << op.rs;
    if (casp) used |= 1u << (op.rs + 1) | 1u << op.rt | 1u << ((op.rt + 1) & 31);
    /* Guest x6, x7 and x15 live in the HvCpu: their host registers are as free as ever. */
    if (!hv_knob[HV_K_TEST3]) used &= ~(1u << 6 | 1u << 7 | 1u << 15);
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int A = s[0], T = s[1], U = s[2];
    uint32_t retry = e->n; /* a refilled TLB miss runs the access again from here */
    spill(e, s, 3);

    /* Grouped (see Group): plan_groups only puts plain single and pair accesses
       with an immediate offset on SP or an ordinary register here. */
    int role = 0;
    Group *grp = NULL;
    if (!e->nogroup && !e->region && e->cur_i < HV_MAX_BLOCK_INSNS && e->gid[e->cur_i] >= 0 && e->grp[e->gid[e->cur_i]].live) {
        role = e->grole[e->cur_i];
        grp = &e->grp[e->gid[e->cur_i]];
    }
    int g_el = op.unpriv || !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    if (role == 1) {
        /* The whole range: A = base + lo, then the usual check for hi - lo bytes. */
        int64_t lo = grp->lo, len = grp->hi - grp->lo;
        int ch = A; /* the register the check reads: base + lo */
        if (op.rn == 31) {
            if (lo) put_add_imm(e, A, 31, lo); /* ADD/SUB (immediate) read SP as register 31 */
            else put(e, ADD_SP_TO(A));
        } else if (lo) {
            put_add_imm(e, A, op.rn, lo);
        } else {
            ch = op.rn;
        }
        Ool gslow = {.kind = OOL_GROUP, .pc = (uint64_t)(grp - e->grp), .nrestore = 3, .restore = {A, T, U}, .addr = (uint8_t)ch, .t = (uint8_t)g_el, .retry = retry};
        uint32_t gsite = 0;
        if (kstack_here(e, &op)) {
            uint32_t to_miss = put_site_check(e, HV_CPU_KSTACK + (uint32_t)sizeof(HvSite) * (uint32_t)(g_el - 1), ch, len, T, U), hit = e->n;
            cold_on(e);
            link_here(e, to_miss, 0);
            put_kstack_miss(e, g_el, ch, len, grp->store, T, U, hit, gslow);
            cold_off(e);
        } else if (g_el ? ksites_here(e, HV_KSITES_GROUPS) && (gsite = ksite_new(e, grp->store)) :
                          sites_here(e) && (e->gsites & HV_GSITES_PLAIN) && (e->gsites & (grp->store ? HV_GSITES_STORE_GROUPS : HV_GSITES_LOAD_GROUPS)) &&
                              (gsite = site_new(e, grp->store, op.rn, 0))) {
            /* HV_KSITES, HV_GSITES_PLAIN: the page the group was last in first (as a single access does below); the lookup out of line */
            uint32_t to_miss = put_site_check(e, gsite, ch, len, T, U), hit = e->n;
            put_site_count(e, gsite, T);
            cold_on(e);
            link_here(e, to_miss, 0);
            put_site_miss(e, gsite, g_el, ch, len, grp->store, T, U, hit, gslow);
            cold_off(e);
        } else if (g_el && !grp->store && klinear_here(e, op.rn)) {
            uint32_t to_miss = put_klinear_check(e, ch, len, T, U), hit = e->n;
            cold_on(e);
            link_here(e, to_miss, 0);
            put_klinear_miss(e, g_el, ch, len, T, U, hit, gslow);
            cold_off(e);
        } else {
        uint32_t gtlb = put_tlb_slot(e, T, ch, g_el, grp->store);
        gslow.tag_off = gtlb;
        put(e, LDR_X(U, T, gtlb));
        put(e, SUB_X(U, ch, U));
        if (len > HV_TLB_ADJ + 1) put_add_imm(e, U, U, len - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
        put(e, CBNZ_X(U));
        put_ool(e, gslow);
        put(e, LDR_X(U, T, gtlb + 8));
        }
        put(e, STR_X(U, 28, HV_CPU_GADDEND + 8 * grp->slot));
        put(e, ADD_LSL(A, ch, U, 0)); /* host address of base + lo */
    } else if (role == 2) {
        if (!(e->u_prev == grp->slot + 1 && U == 15)) put(e, LDR_X(U, 28, HV_CPU_GADDEND + 8 * grp->slot));
        put(e, op.rn == 31 ? ADD_EXT(A, 31, U, 3, 0) : ADD_LSL(A, op.rn, U, 0)); /* host address of the base */
    }
    /* Grouped: A + gimm is the host address (the access encodes gimm when it can). */
    int64_t gimm = role ? (op.mode == HV_ADDR_POST ? 0 : op.imm) - (role == 1 ? grp->lo : 0) : 0;

    /* Effective address into A, or used where it is: a guest base register with nothing added. */
    int sp_base = !literal && op.rn == 31; /* the guest SP, which is the host SP while blocks run */
    int base_stolen = !literal && (sp_base || is_stolen(op.rn));
    int direct = !literal && !base_stolen &&
                 (op.mode == HV_ADDR_POST || ((op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm == 0));
    int addr = direct ? op.rn : A;
    int base = op.rn;
    if (role) {
        /* the address is in A already */
    } else if (literal) {
        put_pc(e, A, pc + op.imm, A); /* within 1 MB */
    } else {
        /* SP plus an offset: one ADD/SUB (immediate), which reads SP as register 31, not a copy of SP and then the add. */
        int sp_imm = sp_base && op.imm && (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE);
        if (base_stolen && !sp_imm) {
            put(e, sp_base ? ADD_SP_TO(A) : LDR_X(A, 28, slot_of(op.rn)));
            base = A;
        }
        switch (op.mode) {
        case HV_ADDR_OFFSET:
        case HV_ADDR_PRE:
            if (!direct) put_add_imm(e, A, base, op.imm);
            break;
        case HV_ADDR_REG: {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(T, 28, slot_of(rm)));
                rm = T;
            }
            put(e, ADD_EXT(A, base, rm, op.ext, op.shift));
            break;
        }
        default:
            if (!direct && base != A) put(e, MOV_X(A, base));
            break;
        }
    }

    /* TLB: index from the first byte; the tag check (see HvTlbEntry) also
       makes an access that runs into the next page miss. Uses no flags. */
    int el_idx = g_el;
    uint32_t slow = ~0u;
    /* HV_SITES: the page this instruction found last time first (a register offset seldom leaves it: 93-100% of the time), so
       that the access does not wait for the lookup; the lookup is out of line, and leaves the page for the next time. */
    int site = sites_here(e) && !role && !op.unpriv && !op.align && ((op.kind == HV_MEM_SINGLE && op.load) || (e->gsites & HV_GSITES_STORES && op.kind == HV_MEM_SINGLE) || (e->gsites & HV_GSITES_PAIRS && op.kind == HV_MEM_PAIR)) &&
               (op.mode == HV_ADDR_REG || e->sites > 1) && op.mode != HV_ADDR_PRE && op.mode != HV_ADDR_POST &&
               !(e->gsites & HV_GSITES_PLAIN && e->nogroup && e->ngrp); /* HV_GSITES_PLAIN: a group's plain copy, which seldom runs once the group has one */
    uint32_t site_miss = 0, site_hit = 0, site_no = 0;
    if (site && !(site_no = site_new(e, op.store ? 1 : 0, op.rn, op.mode == HV_ADDR_REG))) site = 0;
    int ks = !role && kstack_here(e, &op); /* never both: sites are for EL0 */
    if (ks) site_no = HV_CPU_KSTACK + (uint32_t)sizeof(HvSite) * (uint32_t)(el_idx - 1);
    else if (!site && !role && el_idx && !op.align && op.mode != HV_ADDR_PRE && op.mode != HV_ADDR_POST &&
             ksites_here(e, op.kind == HV_MEM_PAIR ? HV_KSITES_PAIRS : op.kind == HV_MEM_SINGLE ? (op.load ? HV_KSITES_LOADS : HV_KSITES_STORES) : 0))
        site = 1, site_no = ksite_new(e, op.store); /* HV_KSITES: as HV_SITES, for the kernel */
    int kl = !site && !ks && !role && el_idx && op.load && !rmw && !op.align && (op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_PAIR || op.kind == HV_MEM_LITERAL) &&
             klinear_here(e, literal ? -1 : op.rn);
    if (kl) {
        site_miss = put_klinear_check(e, addr, op.bytes, T, U);
        site_hit = e->n;
    } else if (site || ks) {
        site_miss = !ks && hv_knob[HV_K_SITEROT] && op.kind == HV_MEM_SINGLE && (op.bytes == 2 || op.bytes == 4 || op.bytes == 8)
                        ? put_site_check_rot(e, site_no, addr, op.bytes, T, U)
                        : put_site_check(e, site_no, addr, op.bytes, T, U);
        site_hit = e->n;
        if (!ks) put_site_count(e, site_no, T);
    } else if (!role) {
    uint32_t tlb = put_tlb_slot(e, T, addr, el_idx, op.store);
    put(e, LDR_X(U, T, tlb));
    put(e, SUB_X(U, addr, U));
    if (op.align && op.bytes > 1) {
        /* and U, U, #~(0x3fff & ~(bytes-1)) after taking the adjustment back off:
           zero only if same page and aligned */
        uint32_t k = __builtin_ctz(op.bytes);
        put(e, 0xd1000000u | HV_TLB_ADJ << 10 | U << 5 | U); /* sub U, U, #ADJ */
        put(e, 0x92400000u | 50u << 16 | (49u + k) << 10 | U << 5 | U);
    } else {
        if (op.bytes > HV_TLB_ADJ + 1) put_add_imm(e, U, U, op.bytes - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    }
    put(e, CBNZ_X(U));
    /* Writeback forms change their base, and the retry recomputes it: those
       (and RMW, exclusive and vector forms) go straight to the helper. */
    int can_refill = !vec_kind && !rmw && op.mode != HV_ADDR_PRE && op.mode != HV_ADDR_POST && op.bytes <= 64 && !e->slow_mem;
    /* hv_tlb_refill's flags: bit 9 set (so never 0), bit 0 write, bits 2..1 the table, 8..3 bytes - 1, bit 10 it must be aligned */
    uint32_t rflags = can_refill ? 1u << 9 | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3 | (uint32_t)(op.align ? 1 : 0) << 10 : 0;
    uint8_t none[4];
    if (e->region && !e->nogroup && e->cl_end[e->cur_i]) { /* between accesses that rely on a check: on in the plain copy */
        if (need_spill(s, 3, none)) e->overflow = 1;
        put_ool(e, (Ool){.kind = OOL_COPY, .pc = e->cur_i});
    } else
    put_ool(e, (Ool){.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U},
                     /* Only narrower accesses need an exact recheck: the fast tag already checks all 16 bytes. */
                     .recheck = hv_knob[HV_K_RECHECK] && !(op.align && op.bytes > 1) && op.bytes <= HV_TLB_ADJ, .addr = (uint8_t)addr,
                     .t = (uint8_t)T, .u = (uint8_t)U, .bytes = (uint8_t)op.bytes,
                     .tag_off = tlb, .retry = retry, .rflags = rflags});
    slow = e->nool - 1;
    if (e->m->memstat && !(e->flags & HV_BLOCK_EL1)) { /* HV_MEMSTAT: one more for this entry (HV_MEMSTAT_WORDS) */
        put(e, LDR_X(U, 28, HV_CPU_MEMSTAT));
        put(e, ADD_LSL(T, T, U, 0));
        put(e, LDR_X(U, T, tlb));
        put_add_imm(e, U, U, 1);
        put(e, STR_X(U, T, tlb));
        put(e, LDR_X(U, 28, HV_CPU_MEMSTAT));
        put(e, SUB_X(T, T, U));
    }
    put(e, LDR_X(U, T, tlb + 8));
    }
    /* Single loads and stores take [addr, addend] directly; the rest want the host address in A. */
    int reg_offset = op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_LDRA;
    if (!reg_offset && !role) put(e, ADD_LSL(A, addr, U, 0));
    if (role) {
        int64_t scale = 1ll << op.size;
        int fits = pair ? gimm % scale == 0 && gimm / scale >= -64 && gimm / scale < 64
                        : (gimm >= 0 && gimm % scale == 0 && gimm / scale < 4096) || (gimm >= -256 && gimm < 256);
        if (!fits) {
            put_add_imm(e, A, A, gimm);
            gimm = 0;
        }
    }

    /* Stand-ins for x18/x28 operands: Rt (or Rs for RMW) in T, the other in U. */
    int rt = op.rt, rt2 = op.rt2, rs = op.rs;
    int rt_stolen = !op.vec && is_stolen(op.rt);
    int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
    int rs_stolen = rmw && is_stolen(op.rs);
    if (rmw) {
        if (rs_stolen) rs = T;
        if (rt_stolen) rt = (op.rt == op.rs) ? T : U;
    } else {
        if (rt_stolen) rt = T;
        if (rt2_stolen) rt2 = (op.rt2 == op.rt) ? T : U;
    }
    if (rs_stolen) put(e, LDR_X(rs, 28, slot_of(op.rs)));
    /* Only RMW forms have an Rs; elsewhere bits 20..16 are immediate bits. */
    int plain_load = op.load && !rmw && !hv_knob[HV_K_TEST3]; /* it only overwrites them */
    if (rt_stolen && !plain_load && !(rmw && rs_stolen && rt == rs)) put(e, LDR_X(rt, 28, slot_of(op.rt)));
    if (rt2_stolen && rt2 != rt && !plain_load) put(e, LDR_X(rt2, 28, slot_of(op.rt2)));

    uint32_t out;
    switch (op.kind) {
    case HV_MEM_PAIR: {
        uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
        out = opc << 30 | 0x29000000u | (uint32_t)op.vec << 26 | (uint32_t)op.load << 22 | rt2 << 10 | A << 5 | rt;
        if (role) out |= ((uint32_t)(gimm >> op.size) & 0x7f) << 15;
        break;
    }
    case HV_MEM_SINGLE:
    case HV_MEM_LITERAL:
    case HV_MEM_LDRA: {
        uint32_t size, opc;
        if (op.vec) {
            size = op.size == 4 ? 0 : op.size;
            opc = (op.size == 4 ? 2u : 0u) | op.load;
        } else {
            size = op.size;
            opc = op.store ? 0 : op.sign == 64 ? 2 : op.sign == 32 ? 3 : 1;
        }
        if (role && gimm >= 0 && gimm % (1ll << op.size) == 0 && (gimm >> op.size) < 4096) /* [A, #gimm] */
            out = size << 30 | 0x39000000u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)(gimm >> op.size) << 10 | (uint32_t)A << 5 | rt;
        else if (role) /* LDUR/STUR [A, #gimm] */
            out = size << 30 | 0x38000000u | (uint32_t)op.vec << 26 | opc << 22 | ((uint32_t)gimm & 0x1ff) << 12 | (uint32_t)A << 5 | rt;
        else /* LDR/STR (register), LSL #0: [addr, U] */
            out = size << 30 | 0x38206800u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)U << 16 | (uint32_t)addr << 5 | rt;
        break;
    }
    case HV_MEM_VEC_MULTI:
    case HV_MEM_VEC_SINGLE:
        out = (insn & ~(1u << 23) & ~(0x1fu << 16) & ~(0x1fu << 5)) | A << 5;
        break;
    default: /* ORDERED, CAS, ATOMIC: same instruction on the host address */
        out = (insn & ~(0x1fu << 5) & ~0x1fu) | A << 5 | rt;
        if ((insn & 0x3f200c00) == 0x19000000) out &= ~(0x1ffu << 12); /* LDAPUR/STLUR: drop imm9 */
        if (rmw) out = (out & ~(0x1fu << 16)) | rs << 16;
        break;
    }
    put(e, out);

    if (rmw) {
        if (rs_stolen && op.kind == HV_MEM_CAS) put(e, STR_X(rs, 28, slot_of(op.rs)));
        if (rt_stolen && op.kind == HV_MEM_ATOMIC) put(e, STR_X(rt, 28, slot_of(op.rt)));
    } else if (op.load) {
        if (rt_stolen) put(e, STR_X(rt, 28, slot_of(op.rt)));
        if (rt2_stolen) put(e, STR_X(rt2, 28, slot_of(op.rt2)));
    }

    /* Base writeback. */
    if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
        int b = op.rn;
        if (base_stolen && !sp_base) {
            put(e, LDR_X(T, 28, slot_of(op.rn)));
            b = T;
        }
        if (vec_kind && op.rm != 31) {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(U, 28, slot_of(rm)));
                rm = U;
            }
            put(e, sp_base ? ADD_EXT(31, 31, rm, 3, 0) : ADD_LSL(b, b, rm, 0)); /* add sp, sp, rm, uxtx */
        } else {
            put_add_imm(e, b, b, op.imm); /* the immediate forms take SP as it is */
        }
        if (base_stolen && !sp_base) put(e, STR_X(T, 28, slot_of(op.rn)));
    }
    unspill(e, s, 3);
    if (slow != ~0u) e->ool[slow].join = e->n;
    if (site || ks || kl) {
        uint32_t after = e->n;
        cold_on(e);
        link_here(e, site_miss, 0);
        uint8_t none[4];
        int copy = e->region && !e->nogroup && e->cl_end[e->cur_i];
        if (copy && need_spill(s, 3, none)) e->overflow = 1;
        uint32_t k = e->nool;
        int refill = op.mode != HV_ADDR_PRE && op.mode != HV_ADDR_POST; /* those change their base: to the helper, as in line */
        if (ks || kl) {
            Ool slow_ool = {.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}, .addr = (uint8_t)addr, .t = (uint8_t)T, .u = (uint8_t)U,
                            .bytes = (uint8_t)op.bytes, .rflags = refill ? 1u << 9 | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3 : 0};
            if (ks) put_kstack_miss(e, el_idx, addr, op.bytes, op.store, T, U, site_hit, slow_ool);
            else put_klinear_miss(e, el_idx, addr, op.bytes, T, U, site_hit, slow_ool);
        }
        else put_site_miss(e, site_no, el_idx, addr, op.bytes, op.store, T, U, site_hit, copy ? (Ool){.kind = OOL_COPY, .pc = e->cur_i} :
                                   (Ool){.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}, .addr = (uint8_t)addr, .t = (uint8_t)T, .u = (uint8_t)U,
                                         .bytes = (uint8_t)op.bytes, .rflags = 1u << 9 | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3});
        if (!copy) { /* a refilled miss, and the helper once it has done the access, come back through here */
            e->ool[k].retry = e->n;
            put(e, B_OP);
            plink(e, e->n - 1, 1, retry, 0);
            e->ool[k].join = e->n;
            put(e, B_OP);
            plink(e, e->n - 1, 1, after, 0);
        }
        cold_off(e);
    }
    /* Stand-ins for x18/x28 and writeback may have used U. */
    if (role && U == 15 && !rt2_stolen && !(rt_stolen && rt == U) && op.mode == HV_ADDR_OFFSET) e->u_live = grp->slot + 1;
}

/* DC ZVA: zero the 64-byte block holding Xt, on the host's own copy when the
   TLB maps it writable (xnu's bzero does this a million times a second).
   The host's DC ZVA block is 64 bytes too (checked at translation time);
   a miss, a code page or a device takes the SYS helper. */
static int host_zva_is_64(void) {
    static int known = -1;
    if (known < 0) {
        uint64_t dczid;
        __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
        known = (dczid & 0x1f) == 4;
    }
    return known;
}

/* IC IVAU at EL1 (xnu: 100K+ a second), without the helper when the page holds
   no translated code: look the address up like a load, find its host page, and
   check the main RAM's code-page flags. A TLB miss, another RAM region or a
   code page take the helper, which invalidates. */
static void translate_ic_ivau(Emit *e, uint32_t insn, uint64_t pc) {
    HvRam *ram = e->m->main_ram;
    int rt = insn & 0x1f;
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int A = s[0], T = s[1], U = s[2];
    spill(e, s, 3);
    if (is_stolen(rt)) put(e, LDR_X(A, 28, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    int el_idx = (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    uint32_t tlb = put_tlb_slot(e, T, A, el_idx, 0);
    put(e, LDR_X(U, T, tlb)); /* read tag */
    put(e, SUB_X(U, A, U));
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o1 = e->nool - 1;
    put(e, LDR_X(U, T, tlb + 8));
    put(e, ADD_LSL(A, A, U, 0));                                   /* host address */
    put_lit(e, U, (uint64_t)(uintptr_t)ram->host);
    put(e, SUB_X(A, A, U));
    put(e, UBFM_X(A, A, HV_TLB_PAGE_BITS, 63));                    /* page index in the main RAM */
    put(e, UBFM_X(U, A, ram->pages_log2, 63));
    put(e, CBNZ_X(U));                                             /* not in it */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o2 = e->nool - 1;
    put_lit(e, U, (uint64_t)(uintptr_t)ram->code_pages);
    put(e, 0x38606800u | (uint32_t)A << 16 | (uint32_t)U << 5 | (uint32_t)U); /* ldrb wU, [xU, xA] */
    put(e, CBNZ_X(U) & ~(1u << 31));                               /* cbnz wU: code there */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o3 = e->nool - 1;
    unspill(e, s, 3);
    e->ool[o1].join = e->ool[o2].join = e->ool[o3].join = e->n;
}

static void translate_dc_zva(Emit *e, uint32_t insn, uint64_t pc) {
    int rt = insn & 0x1f;
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int A = s[0], T = s[1], U = s[2];
    spill(e, s, 3);
    if (is_stolen(rt)) put(e, LDR_X(A, 28, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    put(e, 0x92400000u | 58u << 16 | 57u << 10 | A << 5 | A); /* and A, A, #~63 */
    int el_idx = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    uint32_t tlb = put_tlb_slot(e, T, A, el_idx, 1);
    put(e, LDR_X(U, T, tlb)); /* write tag */
    put(e, SUB_X(U, A, U));
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t slow = e->nool - 1;
    put(e, LDR_X(U, T, tlb + 8));
    put(e, ADD_LSL(A, A, U, 0));
    put(e, 0xd50b7420u | A); /* dc zva, A */
    unspill(e, s, 3);
    e->ool[slow].join = e->n;
}

/* System registers that are plain storage, or host registers that already
   hold the guest's value: MRS/MSR to these need no helper and do not end the
   block. Anything with side effects (DAIF, SPSel writes, the MMU, timers, GIC)
   still goes through the helper. Returns 1 if handled. */
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))

static void put_load_field(Emit *e, int rt, uint32_t off) {
    if (rt == 31) return;
    if (!is_stolen(rt)) {
        put(e, LDR_X(rt, 28, off));
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, off));
    put(e, STR_X(s, 28, slot_of(rt)));
    unspill(e, &s, 1);
}

static void put_store_field(Emit *e, int rt, uint32_t off) {
    if (!is_stolen(rt)) {
        put(e, STR_X(rt, 28, off)); /* 31 stores XZR */
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, slot_of(rt)));
    put(e, STR_X(s, 28, off));
    unspill(e, &s, 1);
}

/* MRS/MSR of NZCV, FPCR, FPSR: the host registers are the guest's. */
static void put_native_sysreg(Emit *e, uint32_t insn, int read) {
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        put(e, insn);
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    if (read) {
        put(e, (insn & ~0x1fu) | s);
        put(e, STR_X(s, 28, slot_of(rt)));
    } else {
        put(e, LDR_X(s, 28, slot_of(rt)));
        put(e, (insn & ~0x1fu) | s);
    }
    unspill(e, &s, 1);
}

/* MRS/MSR of a PSTATE bit kept in cpu->pstate_extra at the same position as in the register. */
static void put_pstate_bit(Emit *e, int rt, int bit, int read) {
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int t = s[0], u = s[1], v = s[2];
    spill(e, s, 3);
    put(e, LDR_X(t, 28, HV_CPU_PSTATE_EXTRA));
    if (read) {
        put(e, UBFM_X(t, t, bit, bit));                       /* ubfx t, t, #bit, #1 */
        put(e, UBFM_X(t, t, (64 - bit) & 63, 63 - bit));      /* lsl t, t, #bit */
        if (rt != 31) put(e, is_stolen(rt) ? STR_X(t, 28, slot_of(rt)) : MOV_X(rt, t));
    } else {
        int r = rt;
        if (rt == 31) {
            put(e, 0xd2800000u | v);                          /* movz v, #0 */
            r = v;
        } else if (is_stolen(rt)) {
            put(e, LDR_X(v, 28, slot_of(rt)));
            r = v;
        }
        put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)t << 5 | (uint32_t)u); /* eor u, t, r */
        put(e, UBFM_X(u, u, bit, bit));                       /* the bit that differs */
        put(e, 0xca000000u | (uint32_t)u << 16 | (uint32_t)bit << 10 | (uint32_t)t << 5 | (uint32_t)t); /* eor t, t, u, lsl #bit */
        put(e, STR_X(t, 28, HV_CPU_PSTATE_EXTRA));
    }
    unspill(e, s, 3);
}

/* The commonest PSTATE writes, at EL1, without the helper. DAIF: a masked
   interrupt let through is taken before the next instruction (leave if either
   line is up; the dispatcher sorts out masking). SPSel: the guest SP is the
   host SP, so the switch swaps it with the banked one, then continues through
   the new flags' branch cache. PAN: the bit, then likewise. Returns 0 if not
   handled, 1 if the block carries on, 2 if it ended. */
static int translate_msr_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (!(e->flags & HV_BLOCK_EL1) || e->m->log >= 3) return 0;
    int imm_form = ((insn >> 19) & 3) == 0;
    uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7), imm = (insn >> 8) & 0xf;
    uint32_t reg = (insn >> 5) & 0xffff;
    int daif_reg = !imm_form && reg == (3u << 14 | 3u << 11 | 4u << 7 | 2u << 3 | 1u); /* MSR DAIF, Xt */
    if (!e->no_ijc && ((imm_form && (field == 036 || field == 037)) || daif_reg)) {
        if (daif_reg) {
            int rt = insn & 0x1f;
            if (rt == 31) put(e, 0xd2800006u);                                        /* movz x6, #0 */
            else if (is_stolen(rt)) put(e, LDR_X(6, 28, slot_of(rt)));
            else put(e, MOV_X(6, rt));
            put(e, 0x92400000u | 58u << 16 | 3u << 10 | 6 << 5 | 6);                 /* and x6, x6, #0x3c0 */
        } else {
            put(e, LDR_X(6, 28, HV_CPU_DAIF));
            put(e, 0xd2800007u | (imm << 6) << 5);                                   /* movz x7, #imm << 6 */
            put(e, (field == 036 ? 0xaa000000u : 0x8a200000u) | 7 << 16 | 6 << 5 | 6); /* orr / bic x6, x6, x7 */
        }
        put(e, STR_X(6, 28, HV_CPU_DAIF));
        if (field != 036 || daif_reg) { /* it may have unmasked something */
            put(e, LDR_X(7, 28, HV_CPU_LINES_PTR));
            put(e, LDR_X(7, 7, 0));                                                  /* irq and fiq lines */
            put(e, CBNZ_X(7));
            put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4});
        }
        return 1;
    }
    if (imm_form && field == 003) { /* MSR UAO, #imm */
        uint8_t s = 15;
        spill(e, &s, 1);
        put(e, LDR_X(s, 28, HV_CPU_PSTATE_EXTRA));
        put(e, ((imm & 1) ? 0xb2690000u : 0x9268f800u) | (uint32_t)s << 5 | s);
        put(e, STR_X(s, 28, HV_CPU_PSTATE_EXTRA));
        unspill(e, &s, 1);
        return 1;
    }
    if (!imm_form && reg == SR(3, 0, 1, 0, 0)) {
        /* SCTLR_EL1 writes usually only flip PAC enables (EnIA/IB/DA/DB); only M/WXN/E0E/EE need the helper. */
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[3];
        for (int i = 0; i < 3; i++) s[i] = (uint8_t)pick(&used);
        uint8_t V = s[0], C = s[1], M = s[2];
        spill(e, s, 3);
        int r = rt;
        if (rt != 31 && is_stolen(rt)) {
            put(e, LDR_X(V, 28, slot_of(rt)));
            r = V;
        }
        put(e, 0xb2790400u | (uint32_t)r << 5 | V);             /* orr V, r_or_xzr, #0x180 */
        put(e, 0x927af800u | (uint32_t)V << 5 | V);             /* and V, V, #~0x20 */
        put(e, LDR_X(C, 28, HV_CPU_SCTLR_EL1));
        put(e, 0xca000000u | (uint32_t)V << 16 | (uint32_t)C << 5 | C); /* eor C, C, V */
        put(e, 0xd2800020u | M);                                /* movz M, #1 */
        put(e, 0xf2a06100u | M);                                /* movk M, #0x0308, lsl #16 */
        put(e, 0x8a000000u | (uint32_t)M << 16 | (uint32_t)C << 5 | C); /* and C, C, M */
        put(e, CBNZ_X(C));
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .nrestore = 3, .restore = {V, C, M}});
        put(e, STR_X(V, 28, HV_CPU_SCTLR_EL1));
        unspill(e, s, 3);
        return 1;
    }
    if (!imm_form && reg == SR(3, 0, 2, 0, 1)) {
        /* TTBR1_EL1 is frequently rewritten unchanged on context switches: trap only if it changes. */
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[2] = {(uint8_t)pick(&used), 0};
        int need2 = rt != 31 && is_stolen(rt);
        if (need2) s[1] = (uint8_t)pick(&used);
        spill(e, s, need2 ? 2 : 1);
        put(e, LDR_X(s[0], 28, HV_CPU_TTBR1_EL1));
        if (rt != 31) {
            int r = rt;
            if (need2) {
                put(e, LDR_X(s[1], 28, slot_of(rt)));
                r = s[1];
            }
            put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)s[0] << 5 | s[0]);
        }
        put(e, CBNZ_X(s[0]));
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .nrestore = (uint8_t)(need2 ? 2 : 1), .restore = {s[0], s[1]}});
        unspill(e, s, need2 ? 2 : 1);
        return 1;
    }
    if (e->no_ijc) return 0;
    if (!imm_form && reg == (3u << 14 | 0u << 11 | 4u << 7 | 2u << 3 | 0u)) { /* MSR SPSel, Xt: bit 0 picks, at run time */
        int rt = insn & 0x1f;
        uint32_t flags = e->flags, to_set = 0;
        if (rt != 31) {
            if (is_stolen(rt)) put(e, LDR_X(7, 28, slot_of(rt)));
            else put(e, MOV_X(7, rt));
            to_set = e->n;
            put(e, 0x37000007u);                                                     /* tbnz x7, #0, set (patched) */
        }
        for (uint32_t on = 0; on < (rt == 31 ? 1u : 2u); on++) {
            if (on) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
            if (!!(flags & HV_BLOCK_SPX) != on) {
                put(e, ADD_SP_TO(6));
                put(e, STR_X(6, 28, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));
                put(e, LDR_X(6, 28, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
                put(e, 0x910000dfu);                                                 /* mov sp, x6 */
                put(e, on ? 0x52800026u : 0x52800006u);
                put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | 28 << 5 | 6);
            }
            put_pc(e, 15, pc + 4, 6);
            e->flags = on ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
            put_ijc_jump(e, 1);
            e->flags = flags;
        }
        return 2;
    }
    if (imm_form && (field == 005 || field == 004)) { /* SPSel, PAN */
        uint32_t flags = e->flags, bit = field == 005 ? HV_BLOCK_SPX : HV_BLOCK_PAN, on = imm & 1;
        if (!!(flags & bit) == on) return 1; /* already so: nothing changes */
        if (field == 005) {
            put(e, ADD_SP_TO(6));                                                    /* mov x6, sp */
            put(e, STR_X(6, 28, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));                /* the one in use goes to its bank */
            put(e, LDR_X(6, 28, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
            put(e, 0x910000dfu);                                                     /* mov sp, x6 */
            put(e, on ? 0x52800026u : 0x52800006u);                                  /* movz w6, #on */
            put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | 28 << 5 | 6);            /* str w6, [x28, #spsel] */
        } else {
            put(e, LDR_X(6, 28, HV_CPU_PSTATE_EXTRA));
            put(e, 0xd2a00807u);                                                     /* movz x7, #0x40, lsl #16: PAN */
            put(e, (on ? 0xaa000000u : 0x8a200000u) | 7 << 16 | 6 << 5 | 6);
            put(e, STR_X(6, 28, HV_CPU_PSTATE_EXTRA));
        }
        put_pc(e, 15, pc + 4, 6);
        e->flags = on ? flags | bit : flags & ~bit;
        put_ijc_jump(e, 1);
        e->flags = flags;
        return 2;
    }
    return 0;
}

/* The guest's physical counter is the host's mach_absolute_time: the counter
   register the commpage names plus the commpage's offset, read the way libsystem
   does; its virtual counter is that less the CPU's CNTVOFF (the count when the
   machine started). EL0 reads check CNTKCTL_EL1's enables and trap through the
   helper when they are off. */
#define COMMPAGE_TIMEBASE_OFFSET 0xfffffc088ull
#define COMMPAGE_TIMEBASE_TYPE   0xfffffc090ull
static int translate_counter(Emit *e, uint32_t insn, uint64_t pc, int physical) {
    static int type = -1;
    if (type < 0) type = *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE;
    if (type == 0) return 0; /* the kernel's own path: leave it to the helper */
    int rt = insn & 0x1f;
    if (rt == 31) return 1;
    if (!(e->flags & HV_BLOCK_EL1)) {
        put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #el0_cnt] */
        put(e, 0x36000000u | (physical ? 0u : 1u) << 19 | 6);         /* tbz w6, #enable, helper (patched) */
        put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
    }
    uint32_t slow = e->nool - 1;
    int el0 = !(e->flags & HV_BLOCK_EL1);
    int r = is_stolen(rt) ? 15 : rt;
    if (type == 1) put(e, 0xd5033fdfu);                                  /* isb; then CNTVCT_EL0 */
    put(e, (type == 1 ? 0xd53be040u : type == 2 ? 0xd53be0c0u : 0xd53cfac0u) | (uint32_t)r);
    put_lit(e, 6, COMMPAGE_TIMEBASE_OFFSET);
    put(e, LDR_X(6, 6, 0));
    put(e, ADD_LSL(r, r, 6, 0));
    if (!physical) {
        put(e, LDR_X(6, 28, HV_CPU_CNTVOFF));
        put(e, SUB_X(r, r, 6));
    }
    if (r != rt) put(e, STR_X(r, 28, slot_of(rt)));
    if (el0) e->ool[slow].join = e->n;
    return 1;
}

static int translate_sysreg_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (((insn >> 19) & 3) == 0 || e->m->log >= 3) return 0; /* MSR (immediate) or sysreg trace */
    int read = (insn >> 21) & 1, rt = insn & 0x1f;
    uint32_t reg = (insn >> 5) & 0xffff;
    int el1 = (e->flags & HV_BLOCK_EL1) != 0, spx = (e->flags & HV_BLOCK_SPX) != 0;
    int fp_ok = !(e->flags & HV_BLOCK_FPOFF);
    switch (reg) {
    case SR(3, 3, 14, 0, 2): /* CNTVCT_EL0 */
    case SR(3, 3, 14, 0, 6): /* CNTVCTSS_EL0 */
    case SR(3, 3, 14, 0, 1): /* CNTPCT_EL0 */
    case SR(3, 3, 14, 0, 5): /* CNTPCTSS_EL0 */
        if (!read) return 0;
        return translate_counter(e, insn, pc, reg == SR(3, 3, 14, 0, 1) || reg == SR(3, 3, 14, 0, 5));
    case SR(3, 3, 4, 2, 0): /* NZCV */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 4, 4, 0): /* FPCR */
    case SR(3, 3, 4, 4, 1): /* FPSR */
        if (!fp_ok) return 0; /* traps: leave it to the helper */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 13, 0, 2): /* TPIDR_EL0 */
        if (read) put_load_field(e, rt, HV_CPU_TPIDR_EL0);
        else put_store_field(e, rt, HV_CPU_TPIDR_EL0);
        return 1;
    case SR(3, 3, 13, 0, 3): /* TPIDRRO_EL0: EL0 may only read it */
        if (read) put_load_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else if (el1) put_store_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else return 0;
        return 1;
    case SR(3, 0, 13, 0, 4): /* TPIDR_EL1 */
    case SR(3, 0, 13, 0, 1): /* CONTEXTIDR_EL1 */
    case SR(3, 0, 4, 0, 1):  /* ELR_EL1 */
    case SR(3, 0, 4, 0, 0):  /* SPSR_EL1 */
    case SR(3, 0, 5, 2, 0):  /* ESR_EL1 */
    case SR(3, 0, 6, 0, 0):  /* FAR_EL1 */
    case SR(3, 0, 7, 4, 0):  /* PAR_EL1 */
    case SR(3, 0, 1, 0, 1):  /* ACTLR_EL1 */
    case SR(3, 0, 10, 3, 0): /* AMAIR_EL1 */
    case SR(2, 0, 0, 2, 2): { /* MDSCR_EL1 */
        if (!el1) return 0;
        uint32_t off = reg == SR(3, 0, 13, 0, 4) ? HV_CPU_TPIDR_EL1
                     : reg == SR(3, 0, 13, 0, 1) ? HV_CPU_CONTEXTIDR_EL1
                     : reg == SR(3, 0, 4, 0, 1)  ? HV_CPU_ELR_EL1
                     : reg == SR(3, 0, 4, 0, 0)  ? HV_CPU_SPSR_EL1
                     : reg == SR(3, 0, 5, 2, 0)  ? HV_CPU_ESR_EL1
                     : reg == SR(3, 0, 6, 0, 0)  ? HV_CPU_FAR_EL1
                     : reg == SR(3, 0, 7, 4, 0)  ? HV_CPU_PAR_EL1
                     : reg == SR(3, 0, 1, 0, 1)  ? HV_CPU_ACTLR_EL1
                     : reg == SR(3, 0, 10, 3, 0) ? HV_CPU_AMAIR_EL1
                                                 : HV_CPU_MDSCR_EL1;
        if (read) put_load_field(e, rt, off);
        else put_store_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 12, 0, 0): /* VBAR_EL1 (writes clear low 11 bits) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_VBAR_EL1);
        else if (rt == 31) put_store_field(e, 31, HV_CPU_VBAR_EL1);
        else {
            uint8_t s = 15;
            spill(e, &s, 1);
            int r = rt;
            if (is_stolen(rt)) {
                put(e, LDR_X(s, 28, slot_of(rt)));
                r = s;
            }
            put(e, 0x9275d000u | (uint32_t)r << 5 | s); /* and s, r, #~0x7ff */
            put(e, STR_X(s, 28, HV_CPU_VBAR_EL1));
            unspill(e, &s, 1);
        }
        return 1;
    case SR(3, 0, 14, 1, 0): /* CNTKCTL_EL1 (also mirrors EL0 enables in el0_cnt) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_CNTKCTL_EL1);
        else {
            put_store_field(e, rt, HV_CPU_CNTKCTL_EL1);
            if (rt == 31) {
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | 28u << 5 | 31u);
            } else {
                uint8_t s = 15;
                spill(e, &s, 1);
                int r = rt;
                if (is_stolen(rt)) {
                    put(e, LDR_X(s, 28, slot_of(rt)));
                    r = s;
                }
                put(e, 0x12000400u | (uint32_t)r << 5 | s); /* and w15, wR, #3 */
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | 28u << 5 | s);
                unspill(e, &s, 1);
            }
        }
        return 1;
    case SR(3, 0, 1, 0, 0):  /* SCTLR_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 0):  /* TTBR0_EL1 (writes switch process) */
    case SR(3, 0, 2, 0, 1):  /* TTBR1_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 2):  /* TCR_EL1 (writes flush TLB) */
    case SR(3, 0, 10, 2, 0): /* MAIR_EL1 (writes flush TLB) */
    case SR(3, 0, 1, 0, 2):  /* CPACR_EL1 (writes change block FP flags) */
    case SR(3, 0, 0, 0, 5):  /* MPIDR_EL1 */
    case SR(3, 3, 14, 3, 2): { /* CNTV_CVAL_EL0 (EL0 gated by CNTKCTL, writes arm timer) */
        if (!read || !el1) return 0;
        uint32_t off = reg == SR(3, 0, 1, 0, 0)  ? HV_CPU_SCTLR_EL1
                     : reg == SR(3, 0, 2, 0, 0)  ? HV_CPU_TTBR0_EL1
                     : reg == SR(3, 0, 2, 0, 1)  ? HV_CPU_TTBR1_EL1
                     : reg == SR(3, 0, 2, 0, 2)  ? HV_CPU_TCR_EL1
                     : reg == SR(3, 0, 10, 2, 0) ? HV_CPU_MAIR_EL1
                     : reg == SR(3, 0, 1, 0, 2)  ? HV_CPU_CPACR_EL1
                     : reg == SR(3, 0, 0, 0, 5)  ? HV_CPU_MPIDR
                                                 : HV_CPU_CNTV_CVAL;
        put_load_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 0, 0, 0): /* MIDR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, HV_MIDR);
        return 1;
    case SR(2, 0, 1, 1, 4): /* OSLSR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 0x8);
        return 1;
    case SR(3, 3, 0, 0, 7): /* DCZID_EL0 */
        if (!read) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 0, 0, 1): /* CTR_EL0 */
        if (!read) return 0;
        if (!el1) {
            put(e, LDR_X(6, 28, HV_CPU_SCTLR_EL1));
            put(e, 0x36000000u | (15u << 19) | 6); /* tbz x6, #15, ool (UCT) */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, HV_CTR_EL0);
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, HV_CTR_EL0);
        }
        return 1;
    case SR(3, 3, 14, 0, 0): /* CNTFRQ_EL0 */
        if (!read) return 0;
        if (!el1) {
            put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #el0_cnt] */
            put(e, 0x34000006u);                                             /* cbz w6, ool */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, HV_CNTFRQ);
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, HV_CNTFRQ);
        }
        return 1;
    case SR(3, 0, 4, 2, 3): /* PAN: a block is translated for one PAN state (HV_BLOCK_PAN) and every write ends it */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (e->flags & HV_BLOCK_PAN) ? HV_PSTATE_PAN : 0);
        return 1;
    case SR(3, 0, 4, 2, 4): /* UAO */
        if (!el1) return 0;
        put_pstate_bit(e, rt, 23, read);
        return 1;
    case SR(3, 0, 4, 1, 0): /* SP_EL0: only while it is banked (SPSel = 1) */
        if (!el1 || !spx) return 0;
        if (read) put_load_field(e, rt, HV_CPU_SP_EL0);
        else put_store_field(e, rt, HV_CPU_SP_EL0);
        return 1;
    case SR(3, 3, 4, 2, 1): /* DAIF: reads only; writes can unmask interrupts */
        if (!read || !el1) return 0;
        put_load_field(e, rt, HV_CPU_DAIF);
        return 1;
    case SR(3, 0, 4, 2, 0): /* SPSel */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (uint64_t)spx);
        return 1;
    case SR(3, 0, 4, 2, 2): /* CurrentEL */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 4, 2, 5): /* DIT: one bit of PSTATE, nothing depends on it here */
    case SR(3, 3, 4, 2, 6): /* SSBS */
        put_pstate_bit(e, rt, reg == SR(3, 3, 4, 2, 5) ? 24 : 12, read);
        return 1;
    default:
        break;
    }
    if (el1) {
        uint32_t op0 = reg >> 14, op1 = (reg >> 11) & 7, crn = (reg >> 7) & 15, crm = (reg >> 3) & 15;
        /* PAuth keys (CRn 2, CRm 1..3), Debug (op0 2: MDSCR/OSLSR handled above), PMU (op0 3, CRn 9), Apple impdef (op0 3, CRn 15). */
        int pauth = op0 == 3 && op1 == 0 && crn == 2 && crm >= 1 && crm <= 3;
        int debug = op0 == 2;
        int pmu = op0 == 3 && crn == 9;
        int impdef = op0 == 3 && crn == 15 && !e->m->log;
        if (pauth || debug || pmu || impdef) {
            if (read) put_const_to(e, rt, 0);
            return 1;
        }
    }
    return 0;
}

/* HV_OP_LIGHT for the virtual timer's registers (CNTV_TVAL, CNTV_CTL, CNTV_CVAL) at EL1. */
static uint32_t light_timer(const Emit *e, uint32_t insn) {
    uint32_t reg = (insn >> 5) & 0xffff;
    return (hv_knob[HV_K_FASTEXC] & HV_FASTEXC_TIMER) && (e->flags & HV_BLOCK_EL1) && reg >= SR(3, 3, 14, 3, 0) && reg <= SR(3, 3, 14, 3, 2) ? HV_OP_LIGHT : 0;
}

static int is_fp_insn(uint32_t insn) {
    uint32_t op0 = (insn >> 25) & 0xf;
    if ((op0 & 0x7) == 0x7) return 1;                        /* SIMD and FP data processing */
    if ((op0 & 0x5) == 0x4 && ((insn >> 26) & 1)) return 1;  /* SIMD and FP loads and stores */
    return 0;
}

/* Returns 1 if the instruction ends the block. */
static int translate_one(Emit *e, uint32_t insn, uint64_t pc) {
    /* One verified CSET in EL1: the helper lets the policy replace only the
       answer observed by selected account/activation/cloud processes. */
    if (insn == 0x1a9f07e8 && (e->flags & HV_BLOCK_EL1) && e->m->cpus[0] &&
        e->m->compat_match && e->m->compat_match(e->m->cpus[0], pc)) {
        put_helper(e, pc, insn, HV_OP_COMPAT);
        return 0;
    }
    HvInsnKind kind = hv_classify(insn);
    if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) {
        put_helper(e, pc, insn, HV_OP_FPTRAP);
        return 1;
    }
    switch (kind) {
    case HV_INSN_COPY:
        translate_copy(e, insn);
        return 0;
    case HV_INSN_PCREL:
        translate_pcrel(e, insn, pc);
        return 0;
    case HV_INSN_BRANCH:
        return translate_branch(e, insn, pc);
    case HV_INSN_BRANCH_REG:
        translate_branch_reg(e, insn, pc);
        return 1;
    case HV_INSN_PAC:
        translate_pac(e, insn);
        return 0;
    case HV_INSN_PREFETCH:
        return 0;
    case HV_INSN_LOAD_LITERAL:
    case HV_INSN_MEMORY:
        translate_mem(e, insn, pc);
        return 0;
    case HV_INSN_SYSREG:
        if (translate_sysreg_inline(e, insn, pc)) return 0;
        if (((insn >> 21) & 1) && ((insn >> 19) & 3)) { /* MRS */
            put_helper(e, pc, insn, HV_OP_MRS | light_timer(e, insn));
            return 0;
        }
        {
            int r = translate_msr_inline(e, insn, pc);
            if (r) return r - 1; /* 1: carries on, 2: the block ended */
        }
        put_helper(e, pc, insn, HV_OP_MSR | light_timer(e, insn)); /* state blocks depend on may change */
        if (((insn >> 19) & 3) == 0 && (e->flags & HV_BLOCK_EL1)) {
            /* MSR SPSel/PAN, #imm at EL1: the flags of the next block are known, so
               go to it through that flags' indirect-branch cache instead of the dispatcher. */
            uint32_t op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7, imm = (insn >> 8) & 1;
            uint32_t bit = op1 == 0 && op2 == 5 ? HV_BLOCK_SPX : op1 == 0 && op2 == 4 ? HV_BLOCK_PAN : 0;
            if (bit) {
                uint32_t flags = e->flags;
                put_pc(e, 15, pc + 4, 6);
                e->flags = imm ? flags | bit : flags & ~bit;
                put_ijc_jump(e, 1);
                e->flags = flags;
                return 1;
            }
        }
        {
            /* Writes blocks are translated against (the flags: FP enable, PAN,
               SPSel) or that change translation leave for the dispatcher. The
               rest carry on: DAIF writes inside the block (the helper asks to
               leave if an interrupt is now due), others through a chainable exit,
               which still notices exit_req. */
            uint32_t reg = (insn >> 5) & 0xffff;
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))
            int imm_form = ((insn >> 19) & 3) == 0;
            uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7);
            if ((imm_form && (field == 036 || field == 037)) || (!imm_form && reg == SR(3, 3, 4, 2, 1))) {
                /* An interrupt this let through is taken before the next instruction. */
                put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #exit_req] */
                put(e, 0x35000000u | 6);                                         /* cbnz w6, out of line */
                put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4});
                return 0;
            }
            if (!imm_form && reg == SR(3, 0, 4, 2, 0) && (e->flags & HV_BLOCK_EL1) && !e->no_ijc) {
                /* MSR SPSel, Xt at EL1: bit 0 of Xt picks the next block's flags, so pick the
                   cache at run time (the immediate form knows it now). */
                int rt = insn & 0x1f, r = rt;
                if (rt != 31 && is_stolen(rt)) {
                    put(e, LDR_X(15, 28, slot_of(rt)));
                    r = 15;
                }
                uint32_t flags = e->flags, to_set = 0;
                if (rt != 31) {
                    to_set = e->n;
                    put(e, 0x37000000u | (uint32_t)r); /* tbnz xr, #0, set (patched below) */
                }
                for (int set = 0; set < (rt == 31 ? 1 : 2); set++) {
                    if (set) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
                    put_pc(e, 15, pc + 4, 6);
                    e->flags = set ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
                    put_ijc_jump(e, 1);
                    e->flags = flags;
                }
                return 1;
            }
            /* TTBR0 (a process switch) and SCTLR carry on too: the indirect-branch
               cache reads the new salt at run time, and a change that matters to
               chained exits sets exit_req. */
            if (!imm_form && reg != SR(3, 0, 1, 0, 2) && reg != SR(3, 0, 4, 2, 3) && reg != SR(3, 0, 4, 2, 0) &&
                reg != SR(3, 0, 2, 0, 1) && reg != SR(3, 0, 2, 0, 2) && !e->no_ijc) {
                put_branch_exit(e, pc + 4, 0);
                return 1;
            }
#undef SR
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_SYS: {
        uint32_t crn = (insn >> 12) & 0xf, crm = (insn >> 8) & 0xf, op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7;
        /* Data-cache maintenance by VA or set/way: memory here is coherent, so
           there is nothing to do. DC ZVA writes memory and AT translates, so
           those still go to the helper. */
        int dc_zva = op1 == 3 && crm == 4 && op2 == 1;
        int at = crm == 8 || crm == 9;
        if (crn == 7 && crm != 1 && crm != 5 && !dc_zva && !at) return 0;
        if (dc_zva && !e->slow_mem && host_zva_is_64()) {
            translate_dc_zva(e, insn, pc);
            return 0;
        }
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && !hv_ic_ivau_drops()) return 0; /* IC IVAU: nothing to do, see there */
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && (e->flags & HV_BLOCK_EL1) && !e->slow_mem && e->m->main_ram) {
            translate_ic_ivau(e, insn, pc);
            return 0;
        }
        put_helper(e, pc, insn, HV_OP_SYS);
        /* DC and AT continue, and so does IC IVAU: invalidating code sets exit_req,
           so the block leaves at its next exit if it mattered. So do TLBIs: the
           helper leaves itself when one may cover the page this block runs from
           (see hv_helper). IC IALLU leaves. */
        if (crn == 7 && ((crm != 1 && crm != 5) || (op1 == 3 && crm == 5 && op2 == 1))) return 0;
        static int tlbi_leaves = -1; /* HV_TLBI_LEAVES: every TLBI ends its block, as before */
        if (tlbi_leaves < 0) tlbi_leaves = getenv("HV_TLBI_LEAVES") != NULL;
        if (crn == 8 && !e->no_ijc && !tlbi_leaves) return 0;
        put_exit(e, pc + 4);
        return 1;
    }
    case HV_INSN_BARRIER: {
        uint32_t op2 = (insn >> 5) & 7;
        if (op2 == 2) {
            put_helper(e, pc, insn, HV_OP_CLREX);
            return 0;
        }
        if (op2 == 6) { /* ISB: later instructions must see earlier system register writes */
            /* Writes that change how blocks are translated already left. What is
               left to synchronise is code invalidation, which sets exit_req: the
               chainable exit checks it. */
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0);
            return 1;
        }
        if (op2 == 4 && e->m && e->m->tlbi_defer) {
            /* HV_TLBI_DEFER: a broadcast TLBI of this CPU's may not have been waited for yet: the helper waits (hv_tlbi_drain) */
            uint32_t used = 0;
            uint8_t s[1] = {pick(&used)};
            int A = s[0];
            spill(e, s, 1);
            put(e, 0xb9400000u | (HV_CPU_TLBI_PEND / 4) << 10 | 28u << 5 | (uint32_t)A); /* ldr wA, [x28, #tlbi_pend] */
            put(e, CBNZ_X(A) & ~(1u << 31));                                            /* cbnz wA */
            put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 1, .restore = {A}});
            uint32_t o = e->nool - 1;
            unspill(e, s, 1);
            e->ool[o].join = e->n;
        }
        put(e, insn); /* DSB, DMB, SB */
        return 0;
    }
    case HV_INSN_WAIT:
        if (((insn >> 5) & 7) == 3 || ((insn >> 12) & 0xf) == 1) put_helper(e, pc, insn, HV_OP_WFI); /* WFI, WFIT, WFET */
        else { /* WFE: waiting for another CPU; the helper waits for the monitored word, then the block goes on */
            put_helper(e, pc, insn, HV_OP_WFE);
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0); /* checks exit_req: the wait may have ended for a request */
            return 1;
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_EXCEPTION:
        put_helper(e, pc, insn, HV_OP_EXCEPTION | ((insn & 0xffe0001f) == 0xd4000001 && (hv_knob[HV_K_FASTEXC] & HV_FASTEXC_EXC) ? HV_OP_LIGHT : 0));
        if ((insn & 0xffe0001f) == 0xd4000002 && (e->flags & HV_BLOCK_EL1)) return 0; /* HVC returns like a call */
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_ERET:
        put_helper(e, pc, insn, HV_OP_ERET | (hv_knob[HV_K_FASTEXC] & HV_FASTEXC_EXC ? HV_OP_LIGHT : 0));
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_UNDEFINED:
        put_helper(e, pc, insn, HV_OP_UNDEF);
        put_exit(e, pc + 4);
        return 1;
    }
    return 1;
}

static void patch_branch(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000) == B_OP) *w = (op & 0xfc000000) | (off & 0x3ffffff);
    else if ((op & 0x7e000000) == 0x36000000) *w = (op & ~(0x3fffu << 5)) | (uint32_t)(off & 0x3fff) << 5;
    else *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5; /* B.cond, CBZ, LDR literal */
}

/* The hot-part branch at `at` to the next cold word. TBZ and TBNZ reach only 32 KB, so they
   go through one word at the end of the hot part. */
static uint32_t link_site(Emit *e, uint32_t at) {
    if (!e->flat && (e->hot[at] & 0x7e000000) == 0x36000000) {
        uint32_t v = e->other_n++;
        if (v < MAX_WORDS) e->hot[v] = B_OP;
        patch_branch(&e->hot[at], (int64_t)v - at);
        at = v;
    }
    link_here(e, at, 0);
    return at;
}

/* A branch in the cold part to a word there. */
static void link_cold(Emit *e, uint32_t at, uint32_t target) {
    if ((e->cold[at] & 0x7e000000) == 0x36000000 && target - at >= 1u << 13) e->overflow = 1; /* TBZ, TBNZ: 32 KB */
    else plink(e, at, 1, target, 1);
}

/* Written in the cold part; it branches back to the hot one, or into a region's plain copy. */
static void emit_ool(Emit *e) {
    for (uint32_t i = 0; i < e->nool; i++) {
        Ool *o = &e->ool[i];
        if (o->kind == OOL_COPY) {
            if (o->cold) /* a stack check's miss */ link_cold(e, o->at, e->cl_at[o->pc]);
            else plink(e, o->at, 0, e->cl_at[o->pc], !e->flat);
            continue;
        }
        o->start = e->n;
        int refill = (o->kind == OOL_SLOW && o->rflags) || (o->kind == OOL_GROUP && e->nocopy);
        uint32_t retry = o->retry;
        if (refill && !e->flat) { /* the refill's way back counts words, so a word near it to go on from */
            retry = e->n;
            put(e, B_OP);
            plink(e, retry, 1, o->retry, o->kind == OOL_GROUP ? 0 : o->cold); /* a group starts in the hot part, wherever its check failed (put_kstack_miss) */
        }
        uint32_t site_at = o->at;
        if (o->cold) link_cold(e, o->at, e->n);
        else site_at = link_site(e, o->at);
        if (o->recheck) { /* the fast check refuses a page's last 15 bytes: check exactly, and go back if it fits */
            put(e, LDR_X(o->u, o->t, o->tag_off));
            put(e, SUB_X(o->u, o->addr, o->u));
            put_add_imm(e, o->u, o->u, (int64_t)o->bytes - 1 - HV_TLB_ADJ);
            put(e, UBFM_X(o->u, o->u, HV_TLB_PAGE_BITS, 63));
            put(e, CBZ_X(o->u));
            plink(e, e->n - 1, 1, o->at + 1, o->cold);
        }
        if (o->kind == OOL_GROUP && e->nocopy) { /* nothing of the group has run: back to its start, or on in a block that starts there */
            const Group *g = &e->grp[o->pc];
            put(e, MOV_X(7, o->addr));
            unspill(e, o->restore, o->nrestore);
            put_group_refill(e, g, o->t, retry);
            e->cur_pc = o->site;
            e->to_plain = 1;
            put_branch_exit(e, o->site, 2);
            e->to_plain = 0;
            continue;
        }
        if (o->kind == OOL_GROUP) {
            unspill(e, o->restore, o->nrestore);
            put(e, B_OP);
            plink(e, e->n - 1, 1, e->grp[o->pc].copy_at, 0);
            continue;
        }
        if (refill) {
            /* A TLB miss: hv_helper_thunk tries the light refill first (x7 = the
               address; x7 is never a guest register) and, if it filled the TLB,
               comes back to run the access again; else it is the usual helper. */
            put(e, MOV_X(7, o->addr));
            unspill(e, o->restore, o->nrestore);
            put_helper_refill(e, o->pc, o->insn, o->rflags, retry);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, o->cold);
            continue;
        }
        unspill(e, o->restore, o->nrestore);
        if (o->kind == OOL_EXIT) {
            e->cur_pc = o->site;
            put_branch_exit(e, o->pc, o->plain); /* branches, and exits for interrupts let through */
            /* With nothing to do on the way, chaining can take the hot part's own branch there:
               a taken branch that goes where it means to, like the guest's, in place of two. */
            if (e->site_direct && !o->nrestore && !o->cold && (e->flat || (e->hot[site_at] & 0x7e000000) != 0x36000000)) {
                e->site[e->nsite - 1].has_cond = 1;
                e->site[e->nsite - 1].cond_at = site_at;
            }
        } else if (o->kind == OOL_MSR) {
            put_helper(e, o->pc, o->insn, HV_OP_MSR);
            put_exit(e, o->pc + 4);
        } else {
            put_helper(e, o->pc, o->insn, o->kind == OOL_SYS ? HV_OP_SYS : o->kind == OOL_MRS ? HV_OP_MRS : HV_OP_MEM);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, o->cold);
        }
    }
    for (uint32_t i = 0; i < e->nalias; i++) link_cold(e, e->alias[i].at, e->ool[e->alias[i].ool].start);
}

/* Find the groups (see Group) in the instructions a block may hold. Only
   instructions whose effect on general registers is plain are walked through:
   ALU and SIMD (writing at most Rd), PC-relative, PAC, prefetches and other
   loads and stores; anything else ends every group. */
static int group_op(const HvMemOp *op) {
    return (op->kind == HV_MEM_SINGLE || op->kind == HV_MEM_PAIR) && !op->align && !op->unpriv &&
           (op->mode == HV_ADDR_OFFSET || op->mode == HV_ADDR_PRE || op->mode == HV_ADDR_POST) &&
           (op->rn == 31 || !is_stolen(op->rn)) && op->bytes <= 64;
}

static void plan_groups(Emit *e, const uint32_t *code, uint32_t max, uint64_t va) {
    e->ngrp = 0;
    memset(e->gid, -1, sizeof e->gid);
    memset(e->cl_end, 0, sizeof e->cl_end);
    if (e->nogroup || e->slow_mem) return;
    int32_t span = e->region ? REGION_SPAN : GROUP_SPAN;
    int cur[32];
    int64_t delta[32];
    for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
#define KILL(r) (cur[(r) & 31] = -1)
    for (uint32_t i = 0; i < max && i < HV_MAX_BLOCK_INSNS; i++) {
        uint32_t insn = code[i];
        if (i > 0 && (va + 4ull * i == e->m->stop_pc || va + 4ull * i == e->m->stop_pc2)) break;
        HvInsnKind kind = hv_classify(insn);
        if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) break;
        if (kind == HV_INSN_COPY && (insn & 0xfffff01fu) == 0xd503201fu) continue; /* hints (NOP, BTI): no register */
        if (kind == HV_INSN_COPY || kind == HV_INSN_PCREL || kind == HV_INSN_LOAD_LITERAL) {
            KILL(insn);
            continue;
        }
        if (kind == HV_INSN_PAC) {
            KILL(insn), KILL(30), KILL(17), KILL(16);
            continue;
        }
        if (kind == HV_INSN_PREFETCH) continue;
        if (e->region && kind == HV_INSN_BRANCH && (insn & 0x7c000000) != 0x14000000 && !((insn & 0xff000000) == 0x54000000 && (insn & 0xf) >= 14)) {
            e->cur_i = i;
            if (!go_on(e, va + 4ull * i)) break; /* conditional: the block goes on past it, as translate_branch has it */
            continue;
        }
        if (kind != HV_INSN_MEMORY) break;
        HvMemOp op;
        if (hv_mem_decode(insn, &op) != 0) break;
        if (group_op(&op)) {
            int b = op.rn;
            int64_t off = delta[b] + (op.mode == HV_ADDR_POST ? 0 : op.imm);
            Group *g = cur[b] >= 0 ? &e->grp[cur[b]] : NULL;
            if (g) {
                int64_t lo = off < g->lo ? off : g->lo, hi = off + op.bytes > g->hi ? off + op.bytes : g->hi;
                if (hi - lo > span || i - g->first > GROUP_INSNS) g = NULL;
                else {
                    g->lo = (int32_t)lo, g->hi = (int32_t)hi, g->last = (uint16_t)i, g->store |= op.store;
                    e->gid[i] = (int8_t)cur[b], e->grole[i] = 2, e->goff[i] = (int32_t)off;
                }
            }
            if (!g && e->ngrp < MAX_GROUPS) {
                cur[b] = (int)e->ngrp;
                delta[b] = 0;
                off = op.mode == HV_ADDR_POST ? 0 : op.imm;
                e->grp[e->ngrp++] = (Group){.lo = (int32_t)off, .hi = (int32_t)(off + op.bytes), .store = op.store,
                                            .base = (uint8_t)b, .first = (uint16_t)i, .last = (uint16_t)i};
                e->gid[i] = (int8_t)cur[b], e->grole[i] = 1, e->goff[i] = (int32_t)off;
            } else if (!g) {
                cur[b] = -1;
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) delta[b] += op.imm;
            if (op.load && !op.vec) {
                KILL(op.rt);
                if (op.kind == HV_MEM_PAIR) KILL(op.rt2);
            }
            continue;
        }
        if (e->region && (op.kind == HV_MEM_EXCL || op.kind == HV_MEM_CASP)) { /* these may call a helper in line */
            for (int r = 0; r < 32; r++) cur[r] = -1;
            continue;
        }
        /* Another load or store: what it may write. */
        if (op.load && !op.vec) KILL(op.rt), KILL(op.rt2);
        KILL(op.rs);
        if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST || op.mode == HV_ADDR_REG) KILL(op.rn);
        if (op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE) KILL(op.rn);
    }
#undef KILL
    /* A group needs a second access; then a slot of its own while it lives. */
    uint16_t slot_free[GROUP_SLOTS] = {0};
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        g->live = 0;
        if (g->last == g->first) continue;
        for (int s = 0; s < GROUP_SLOTS; s++)
            if (slot_free[s] <= g->first) {
                g->slot = (uint8_t)s, g->live = 1;
                slot_free[s] = (uint16_t)(g->last + 1);
                break;
            }
    }
    if (e->region) { /* clusters */
        for (uint32_t k = 0; k < e->ngrp; k++) { /* in order of their first access */
            Group *g = &e->grp[k];
            if (!g->live) continue;
            uint32_t end = g->last + 1u;
            uint32_t from = g->first;
            if (e->cl_end[from]) { /* it starts in the one before: that goes on to its end if it is later */
                if (e->cl_end[from] >= end) continue;
                while (from && e->cl_end[from - 1] == e->cl_end[g->first]) from--;
            }
            for (uint32_t i = from; i < end; i++) e->cl_end[i] = (uint16_t)end;
        }
        return;
    }
    /* A failed group runs its instructions plain, through its last access and
       through every later-starting group that runs on past it (whose first
       access the plain copy then makes too). */
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live) continue;
        uint16_t end = g->last;
        for (int again = 1; again;) {
            again = 0;
            for (uint32_t j = 0; j < e->ngrp; j++) {
                Group *h = &e->grp[j];
                if (h->live && h->first > g->first && h->first <= end && h->last > end) end = h->last, again = 1;
            }
        }
        g->end = end;
    }
}

/* After the block: each live group's plain copy. Returns -1 if they do not fit. */
static int emit_group_copies(Emit *e, const uint32_t *code, uint64_t va, uint32_t ntrans) {
    e->nogroup = 1;
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live || g->first >= ntrans) continue;
        uint32_t end = g->end < ntrans ? g->end : ntrans - 1;
        g->copy_at = e->n;
        for (uint32_t i = g->first; i <= end; i++) {
            if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL) return -1;
            e->cur_pc = va + 4ull * i;
            e->cur_i = i;
            e->u_prev = e->u_live = 0;
            if (translate_one(e, code[i], va + 4ull * i)) return -1; /* cannot happen: groups hold no block ends */
        }
        put(e, B_OP);
        patch_branch(&e->w[e->n - 1], (int64_t)e->after[end] - (e->n - 1));
    }
    return 0;
}

/* The clusters' plain copies, in the cold part. */
static int emit_region_copies(Emit *e, const uint32_t *code, uint64_t va, uint32_t ntrans) {
    e->nogroup = e->copying = 1;
    cold_on(e);
    for (uint32_t i = 0; i < ntrans; i++) {
        uint32_t end = e->cl_end[i];
        if (!end) continue;
        if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL || e->nrel + 256 > MAX_RELS) return -1;
        e->cl_at[i] = e->n;
        e->cur_pc = va + 4ull * i;
        e->cur_i = i;
        if (translate_one(e, code[i], va + 4ull * i)) return -1; /* cannot happen: clusters hold no block ends */
        if (i + 1 < end && i + 1 < ntrans) continue;
        put(e, B_OP);
        plink(e, e->n - 1, 1, e->after[i], 0);
    }
    cold_off(e);
    e->copying = 0;
    return 0;
}

/* Did what was written for this instruction leave x15 alone? (Only the plain cases.) */
static int keeps_x15(const Emit *e, uint32_t insn, uint32_t words) {
    HvInsnKind k = hv_classify(insn);
    if (k == HV_INSN_COPY) return words == 1 && e->w[e->n - 1] == insn; /* no register it renames */
    if (k == HV_INSN_PCREL) return !is_stolen(insn & 31) && !(e->flags & HV_BLOCK_ANYVA);
    if (k == HV_INSN_BRANCH) return words == 1; /* B.cond, CBZ, TBZ */
    return words == 0;
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, int nogroup);

static int emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    Emit *e = &E;
    int all = !m->hot || e->again;
    e->m = m;
    e->sites = all ? m->sites : 0, e->gsites = all ? m->gsites : 0, e->regions = all ? m->regions : 0, e->stack = all ? m->stack : 0, e->site_stack = all ? m->site_stack : 0;
    if (!all && m->sites && (m->site_stack & (HV_SITE_STACK_SP | HV_SITE_STACK_FP))) /* HV_SITE_STACK with HV_HOT: the stack's sites in all code */
        e->sites = m->sites, e->gsites = m->gsites, e->site_stack = m->site_stack | HV_SITE_STACK_ONLY;
    /* HV_GROUPS=1: group accesses (off by default: measured no faster, and the
       plain copies make the code about 15% bigger, so the JIT region fills sooner). */
    if ((for_this(e, hv_knob[HV_K_GROUPS]) || e->regions > 0) && !m->memstat) {
        if (translate_emit(m, b, code, avail, 0) == 0) return 0;
        hv_translate_discard_slots(m);
        if (e->again) hv_hot_sites_drop(m, e->again);
    }
    if (translate_emit(m, b, code, avail, 1) == 0) return 0;
    hv_translate_discard_slots(m);
    return -1;
}

int hv_translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    E.again = 0;
    E.run_va = hv_self ? hv_self->pc : 0; /* the dispatcher translates for that */
    return emit(m, b, code, avail);
}

int hv_translate_again(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, uint32_t hot, uint32_t seg, uint64_t va) {
    E.again = hot;
    E.again_seg = seg;
    E.run_va = va;
    return emit(m, b, code, avail);
}

/* HV_HOT: could a second translation be any better? Else the block does without the NOP for it, which is one word of six or so. */
static int worth_again(const Emit *e, const uint32_t *code, uint32_t avail) {
    if (e->m->regions || hv_knob[HV_K_GROUPS] == 2 || hv_knob[HV_K_SUPERBLOCKS] == 2) return 1;
    if (e->flags & HV_BLOCK_EL1) return 0; /* no sites there, and no HV_STACK */
    for (uint32_t i = 0; i < avail && i < HV_MAX_BLOCK_INSNS; i++) {
        if ((code[i] & 0x0a000000) == 0x08000000) return 1;                                      /* a load or store */
        if ((code[i] & 0x7c000000) == 0x14000000 || (code[i] & 0xfe000000) == 0xd6000000) return 0; /* B, BL, BR, BLR, RET */
    }
    return 0;
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, int nogroup) {
    Emit *e = &E;
    e->n = e->other_n = e->npool = e->nfix = e->nool = e->nsite = e->nrel = 0;
    e->w = e->hot;
    e->in_cold = 0;
    e->flat = hv_knob[HV_K_TEST2];
    e->overflow = 0;
    nogroup |= (b->flags & HV_BLOCK_PLAIN) != 0;
    e->flags = b->flags & ~HV_BLOCK_PLAIN; /* where it goes from here is as ever */
    e->slow_mem = m->slow_mem || hv_knob[HV_K_PREDSTAT]; /* HV_PREDSTAT (measuring): every access through hv_mem_emulate */
    e->page = b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    e->start = b->va;
    e->no_ijc = !m->chain;
    e->m = m;
    e->nogroup = nogroup;
    e->u_live = e->u_prev = 0;
    e->region = nogroup || e->regions < 0 ? 0 : e->regions > HV_MAX_BLOCK_INSNS ? HV_MAX_BLOCK_INSNS : e->regions;
    e->copying = e->h_live = e->h_prev = 0;
    e->nocopy = hv_knob[HV_K_NOCOPIES] && m->chain && !e->region && !nogroup;
    e->to_plain = 0;
    e->short_exits = m->short_exits && !e->flat && !e->again; /* a second translation (HV_HOT) is in no chunk */
    e->nshared = 0;
    e->nalias = 0;
    memset(e->exit_ool, 0xff, sizeof e->exit_ool);

    /* No prologue: hv_enter, chained exits and the indirect-branch cache all
       enter with guest x0 and x1 live. */
    if (e->flags & HV_BLOCK_ANYVA) { /* HV_ANYVA_ENTRY words: from the branch cache, x15 = VA ^ salt */
        put(e, 0x92400000u | 50u << 16 | 33u << 10 | 15 << 5 | 15);       /* and x15, x15, #0x0000ffffffffc000 */
        put(e, STR_X(15, 28, HV_CPU_PAGE_VA));
    }
    if (m->hot && !e->again && worth_again(e, code, avail)) put(e, 0xd503201f); /* HV_HOT: a B to its second translation, once it has one */
    uint32_t max = avail < HV_MAX_BLOCK_INSNS ? avail : HV_MAX_BLOCK_INSNS;
    plan_groups(e, code, max, b->va);
    uint32_t i = 0;
    int ended = 0;
    while (i < max && !ended) {
        uint64_t pc = b->va + 4ull * i;
        if (i > 0 && (pc == m->stop_pc || pc == m->stop_pc2)) break; /* so the dispatcher sees stop_pc at a block start */
        e->cur_pc = pc;
        e->cur_i = i;
        e->u_prev = e->u_live, e->u_live = 0;
        e->h_prev = e->h_live, e->h_live = 0;
        uint32_t n0 = e->n;
        ended = translate_one(e, code[i], pc);
        if (!e->h_live && e->h_prev && !ended && keeps_x15(e, code[i], e->n - n0)) e->h_live = e->h_prev;
        if (m->stats_interval) {
            HvInsnKind k = hv_classify(code[i]);
            m->stats.kind_insns[k & 15]++;
            m->stats.kind_words[k & 15] += e->n - n0;
        }
        e->after[i] = e->n;
        i++;
        if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->other_n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL || e->nrel + 256 > MAX_RELS) break;
    }
    if (!ended) put_branch_exit(e, b->va + 4ull * i, 1);
    b->ninsns = (uint16_t)i;
    uint32_t inline_words = e->n;
    if (!e->nogroup && !e->nocopy && e->ngrp && (e->region ? emit_region_copies(e, code, b->va, i) : emit_group_copies(e, code, b->va, i)) != 0) return -1;
    cold_on(e);
    emit_ool(e);
    if (m->stats_interval) {
        m->stats.words_inline += inline_words;
        m->stats.words_ool += e->n - (e->flat ? inline_words : 0);
        m->stats.words_pool += e->npool * 2;
    }

    /* Pool after the cold code, 8-byte aligned; both parts start 8-byte aligned. */
    if (e->n & 1) put(e, 0xd503201f);
    uint32_t pool_at = e->n;
    uint32_t ncold = e->n + e->npool * 2;
    cold_off(e);
    if (e->n & 1) put(e, 0xd503201f);
    if (e->flat) e->ncold = 0, e->nhot = ncold;
    else e->ncold = ncold, e->nhot = e->n;
    if (e->nhot > MAX_WORDS || e->ncold > MAX_WORDS || e->overflow) return -1;

    for (uint32_t k = 0; k < e->nfix; k++) {
        LitFix *f = &e->fix[k];
        plink(e, f->at, f->cold, pool_at + f->idx * 2, !e->flat);
    }

    e->pool_at = pool_at;
    return 0;
}

uint32_t hv_translate_last_words(void) { return E.flat ? E.pool_at : E.nhot; } /* hot words (no pool) of this thread's last block */

/* The word that chains the exit B at site to code: that B, or 0 if code is out of its reach. A block is often placed
   right after the one that leads to it (translated next, from the same CPU's chunk), and then the B would go to the
   next word, or past the NOP that pads a hot part to 8 bytes: a NOP there falls through instead, with no taken branch
   (1.6% and 1.4% of translated-code samples on the iPad were such a B). B and NOP may replace each other while other
   CPUs run the word, and unchaining writes the B to the stub over either. HV_CHAIN_NOP=0: always the B. */
uint32_t hv_chain_insn(const uint32_t *site, const uint32_t *code) {
    static int nop = -1;
    if (nop < 0) nop = !getenv("HV_CHAIN_NOP") || atoi(getenv("HV_CHAIN_NOP")) != 0;
    int64_t off = code - site;
    if (off < -(1 << 25) || off >= (1 << 25)) return 0;
    if (nop && (off == 1 || (off == 2 && site[1] == 0xd503201fu))) return 0xd503201fu;
    return B_OP | (uint32_t)(off & 0x3ffffff);
}

/* A B, B.cond, CBZ, CBNZ, TBZ or TBNZ now going off words away, if it reaches. 1 if it does. */
uint64_t hv_site_fault_resume(uint64_t pc) {
    const uint32_t *w = (const uint32_t *)(uintptr_t)pc;
    /* eor P, P, addr, ror #14; and P, P, #mask; cbnz P, miss; ldr A, [x28, #addend]; then (HV_SITE_STAT) three words; then the access */
    for (int back = 1; back <= 5; back++) {
        const uint32_t *l = w - back;
        if ((l[0] & 0xffc003e0u) != (0xf9400000u | 28u << 5)) continue;   /* ldr xA, [x28, #imm] */
        uint32_t p = l[-1] & 31;
        if ((l[-1] & 0xff000000u) != 0xb5000000u) continue;               /* cbnz xP */
        if ((l[-2] & 0xffff0000u) != 0x92400000u || (l[-2] & 31) != p || (l[-2] >> 5 & 31) != p) continue; /* and xP, xP, #(1 << n) - 1 */
        if ((l[-3] & 0xffe0fc00u) != (0xcac00000u | (uint32_t)HV_TLB_PAGE_BITS << 10) || (l[-3] & 31) != p) continue; /* eor xP, ..., ror #14 */
        int64_t off = (int64_t)(int32_t)(l[-1] << 8) >> 13;
        return (uint64_t)(uintptr_t)(l - 1) + (uint64_t)(off * 4);
    }
    return 0;
}

int hv_branch_retarget(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000) == B_OP) {
        if (off < -(1 << 25) || off >= (1 << 25)) return 0;
        *w = (op & 0xfc000000) | (off & 0x3ffffff);
        return 1;
    }
    if ((op & 0x7e000000) == 0x36000000) { /* TBZ, TBNZ (HV_K2 has them branch to the exit itself): above imm14 is the bit tested */
        if (off < -(1 << 13) || off >= (1 << 13)) return 0;
        *w = (op & ~(0x3fffu << 5)) | (uint32_t)(off & 0x3fff) << 5;
        return 1;
    }
    if (off < -(1 << 18) || off >= (1 << 18)) return 0;
    *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5;
    return 1;
}

/* Each CPU places code in its own 1 MB at a time. */
static __thread struct {
    HvMachine *m;
    uint64_t gen;
    uint32_t *hot, *cold;
    uint32_t *exits;      /* HV_SHORT_EXITS: hv_exits_make; at its end */
    uint32_t seg, epoch;  /* the ring segment it is in, and that segment's epoch then (taken back since: gone) */
} chunk;

static int chunk_take(HvMachine *m, uint32_t hot, uint32_t cold, uint32_t **hot_at, uint32_t **cold_at) {
    uint64_t gen = __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST);
    if (chunk.m != m || chunk.gen != gen || !chunk.hot || (size_t)(chunk.cold - chunk.hot) < (size_t)hot + cold ||
        (m->jit.seg_words && m->jit.seg_epoch[chunk.seg] != chunk.epoch)) {
        size_t want = JIT_CHUNK_WORDS;
        if (want > m->jit.capacity) want = m->jit.capacity;
        if (m->jit.seg_words && want > m->jit.seg_words - m->jit.arena) want = m->jit.seg_words - m->jit.arena;
        uint32_t exits = m->short_exits ? hv_exits_words(want) : 0;
        if (want < (size_t)hot + cold + exits) want = (size_t)hot + cold + exits;
        uint32_t *p = hv_jit_reserve(&m->jit, want);
        if (!p) {
            chunk.hot = NULL;
            return -1;
        }
        chunk.m = m, chunk.gen = gen, chunk.hot = p, chunk.cold = p + ((want + 1) & ~(size_t)1) - exits;
        chunk.exits = exits ? chunk.cold : NULL;
        if (exits) hv_exits_make(m, chunk.exits, exits);
        if (m->jit.seg_words) {
            chunk.seg = (uint32_t)((size_t)(p - m->jit.base) / m->jit.seg_words);
            chunk.epoch = m->jit.seg_epoch[chunk.seg];
        }
    }
    *hot_at = chunk.hot;
    chunk.hot += hot;
    chunk.cold -= cold;
    *cold_at = chunk.cold;
    return 0;
}

int hv_translate_place(HvMachine *m, HvBlock *b) {
    Emit *e = &E;
    uint32_t pad = hv_knob[HV_K_TEST1] & ~1u; /* HV_K1: words of nothing after each block's hot part, to see what density is worth */
    uint32_t *dst, *cold;
    uint32_t entry = b->flags & HV_BLOCK_ANYVA ? HV_ANYVA_ENTRY : 0;
    if (e->again ? hv_hot_room(m, e->again_seg, e->nhot + pad, e->ncold, &dst, &cold) : chunk_take(m, e->nhot + pad, e->ncold, &dst, &cold)) return -1;
    e->place_seg = e->again ? e->again_seg : m->jit.seg_words ? chunk.seg : 0u;
    for (uint32_t k = 0; k < e->nrel; k++) {
        uint32_t at = e->rel[k].at, target = e->rel[k].target;
        if (e->rel[k].from_cold) patch_branch(&e->cold[at], (dst + target) - (cold + at));
        else patch_branch(&e->hot[at], (cold + target) - (dst + at));
    }
    for (uint32_t k = 0; k < e->nshared; k++) patch_branch(&e->cold[e->shared[k].at], (chunk.exits + e->shared[k].to) - (cold + e->shared[k].at));
    /* Exits in the page to blocks that exist already (or back to this one's
       start) are chained now, in the copy about to be written: no trip through
       the dispatcher to do it. As chain() does for the rest. */
    for (uint32_t k = 0; k < e->nsite && !m->trace; k++) { /* tracing logs every block entry */
        uint32_t slot = e->site[k].slot;
        uint64_t t = e->site[k].target;
        if (m->slot_xa[slot] || ((e->site[k].flags ^ b->flags) & ~HV_BLOCK_PLAIN) || t == m->stop_pc || t == m->stop_pc2) continue; /* the dispatcher stops there */
        const uint32_t *code = NULL;
        uint32_t to = e->site[k].flags; /* with HV_BLOCK_PLAIN: to that kind, from any */
        if (t == b->va && to == b->flags) code = dst + entry;
        else {
            uint64_t pa = (b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
            HvBlock *tb = hv_block_find(m, hv_block_hash(t, pa, to), t, pa, to, b->gen);
            /* Only to this CPU's own blocks: one another CPU just wrote must be
               entered through an isb first (the dispatcher, a light lookup). */
            if (tb && tb->maker == b->maker) code = tb->code;
        }
        if (!code) continue;
        m->slots[slot] = (uint64_t)(uintptr_t)code;
        uint32_t at = e->site[k].at;
        int64_t off = code - ((e->site[k].cold ? cold : dst) + at); /* out of reach: hv_translate_commit_slots */
        if (off >= -(1 << 25) && off < (1 << 25)) (e->site[k].cold ? e->cold : e->hot)[at] = B_OP | (uint32_t)(off & 0x3ffffff); /* never the next word: nothing is placed after this block yet */
        if (e->site[k].has_cond) hv_branch_retarget(&e->hot[e->site[k].cond_at], code - (dst + e->site[k].cond_at));
        if (m->stats_interval) m->stats.chained_early++;
    }
    if (e->flat) {
        hv_jit_write(&m->jit, dst, e->hot, e->pool_at * 4);
        hv_jit_write(&m->jit, dst + e->pool_at, e->pool, e->npool * 8);
    } else {
        hv_jit_write(&m->jit, dst, e->hot, e->nhot * 4);
        hv_jit_write(&m->jit, cold, e->cold, e->pool_at * 4);
        hv_jit_write(&m->jit, cold + e->pool_at, e->pool, e->npool * 8);
    }
    hv_jit_finish2(&m->jit, dst, e->nhot, e->flat ? NULL : cold, e->flat ? 0 : e->ncold); /* one wait for both parts */
    b->code = dst + entry;
    for (uint32_t k = 0; k < e->nsite; k++) {
        m->slot_site[e->site[k].slot] = hv_slot_enc(m, (e->site[k].cold ? cold : dst) + e->site[k].at);
        m->slot_stub[e->site[k].slot] = hv_slot_enc(m, (e->site[k].stub_cold ? cold : dst) + e->site[k].stub);
        m->slot_cond[e->site[k].slot] = e->site[k].has_cond ? hv_slot_enc(m, dst + e->site[k].cond_at) : 0u;
        if (!m->slot_xa[e->site[k].slot]) m->slot_xa[e->site[k].slot] = (b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | (e->site[k].flags & HV_BLOCK_PLAIN ? 3 : 1); /* chain() */
    }
    return 0;
}

uint32_t hv_translate_slots(uint32_t *slots, uint32_t max) {
    uint32_t n = E.nsite < max ? E.nsite : max;
    for (uint32_t k = 0; k < n; k++) slots[k] = E.site[k].slot;
    return n;
}

uint32_t hv_translate_placed_seg(void) { return E.place_seg; }

void hv_translate_discard_slots(HvMachine *m) {
    Emit *e = &E;
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t idx = e->site[k].slot;
        m->slots[idx] = 0;
        m->slot_site[idx] = 0;
        m->slot_stub[idx] = 0;
        m->slot_cond[idx] = 0;
        m->slot_xa[idx] = 0;
        m->slot_xpa[idx] = 0;
        m->slot_tseg[idx] = 0;
        hv_slot_trash_push(m, idx);
    }
    e->nsite = 0;
}

int hv_translate_commit_slots(HvMachine *m) {
    Emit *e = &E;
    if (!e->nsite) return 0;
    uint32_t seg = e->place_seg;
    if (m->seg_slots_len[seg] + e->nsite > m->seg_slots_cap[seg]) {
        uint32_t cap = m->seg_slots_cap[seg] ? m->seg_slots_cap[seg] * 2u : 4096u;
        while (cap < m->seg_slots_len[seg] + e->nsite) cap *= 2u;
        uint32_t *arr = realloc(m->seg_slots[seg], (size_t)cap * sizeof *arr);
        if (!arr) return -1;
        m->seg_slots[seg] = arr;
        m->seg_slots_cap[seg] = cap;
    }
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t idx = e->site[k].slot;
        m->seg_slots[seg][m->seg_slots_len[seg]++] = idx;
        if (m->slots[idx]) {
            uint32_t tseg = hv_jit_seg_of(m, (const uint32_t *)(uintptr_t)m->slots[idx]);
            hv_slot_tlist_insert(m, tseg, idx);
            /* Linked by hv_translate_place, which has no lock, to code out of reach: a jump of its own (chain()). Nothing leads here yet. */
            const uint32_t *code = (const uint32_t *)(uintptr_t)m->slots[idx];
            uint32_t *site = hv_slot_dec(m, m->slot_site[idx]), *cond = hv_slot_dec(m, m->slot_cond[idx]), *jump;
            if (e->short_exits && (code - site < -(1 << 25) || code - site >= 1 << 25) && (jump = hv_far_jump(m, hv_exits_of(hv_slot_dec(m, m->slot_stub[idx])), code))) {
                uint32_t insn = B_OP | (uint32_t)((jump - site) & 0x3ffffff);
                hv_jit_write(&m->jit, site, &insn, 4);
                hv_jit_finish(&m->jit, site, 1);
                if (cond && (insn = *cond, hv_branch_retarget(&insn, jump - cond))) hv_jit_write(&m->jit, cond, &insn, 4), hv_jit_finish(&m->jit, cond, 1);
            }
        }
    }
    e->nsite = 0;
    return 0;
}

int hv_translate_block(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    if (hv_translate_emit(m, b, code, avail) != 0) return -1;
    return hv_translate_place(m, b);
}
