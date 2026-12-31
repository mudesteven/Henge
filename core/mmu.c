#include "mmu.h"

#include <stdlib.h>
#include <string.h>

#include "exception.h"
#include "machine.h"
#include "memstat.h"

/* VMSAv8-64 stage 1 translation for the EL1&0 regime, 4 KB, 16 KB and 64 KB
   granules, 48-bit VA and PA. There is no stage 2: HengeVM is the hypervisor. */

#define PAGE_MASK ((1ull << HV_TLB_PAGE_BITS) - 1)
#define OA_MASK 0x0000ffffffffffffull

static int granule_bits(uint32_t tg, int ttbr1) {
    if (ttbr1) return tg == 1 ? 14 : tg == 3 ? 16 : 12; /* TG1: 01 16K, 10 4K, 11 64K */
    return tg == 2 ? 14 : tg == 1 ? 16 : 12;            /* TG0: 00 4K, 01 64K, 10 16K */
}

/* This file is built with -mgeneral-regs-only, and the walk and the TLB fill
   call nothing in libc: hv_tlb_refill runs them from translated code without
   saving the guest's SIMD registers, which libc's memory routines would use. */
static uint64_t ticks(void) { /* 24 MHz; not mach_absolute_time, a call out */
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}

static HvRam *ram_of(HvMachine *m, uint64_t pa) {
    for (int i = 0; i < m->nram; i++)
        if (pa - m->ram[i].pa < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* A descriptor: RAM, 8 bytes, aligned. Device memory as a page table is not supported. */
static int read_desc(HvMachine *m, uint64_t pa, uint64_t *out) {
    HvRam *r = ram_of(m, pa);
    if (!r || pa + 8 - r->pa > r->size) return -1;
    *out = __atomic_load_n((const uint64_t *)(const void *)(r->host + (pa - r->pa)), __ATOMIC_RELAXED);
    return 0;
}

/* The last-level tables a pass over many pages met (revalidation, below): one 16 KB table maps 32 MB, so most pages of
   a pass cost one descriptor read. Only good within the pass, under one set of registers. */
#define WALK_CACHE 16
typedef struct WalkCache {
    uint64_t chunk[WALK_CACHE]; /* (va >> 25) + 1, 0 empty */
    uint64_t base[WALK_CACHE];
    uint8_t perm[WALK_CACHE];   /* the upper levels' APTable, PXNTable << 2, UXNTable << 3 */
} WalkCache;

static void walk_cache_init(WalkCache *wc) {
    for (int k = 0; k < WALK_CACHE; k++) wc->chunk[k] = 0;
}

/* A page or block descriptor: where it points and who may do what (pan: PSTATE.PAN is set, for this access). */
static inline __attribute__((always_inline)) void leaf(const HvCpu *cpu, uint64_t va, HvAccess acc, int el, int pan_on, uint64_t desc, int level, int shift,
                                                       int ap_table, int pxn_table, int uxn_table, HvWalk *out) {
    uint64_t size = 1ull << shift;
    out->block_size = size;
    out->pa = (desc & OA_MASK & ~(size - 1)) | (va & (size - 1));
    out->attr = (cpu->mair_el1 >> (((desc >> 2) & 7) * 8)) & 0xff;
    if (!(desc & (1u << 10))) {
        out->fsc = HV_FSC_ACCESS(level);
        return;
    }
    out->ng = desc >> 11 & 1;
    int ap = (desc >> 6) & 3;
    int uxn = ((desc >> 54) & 1) | uxn_table;
    int pxn = ((desc >> 53) & 1) | pxn_table;
    int el0_access = (ap & 1) && !(ap_table & 1);
    int read_only = (ap & 2) || (ap_table & 2);
    if (el == 0) {
        out->r = el0_access;
        out->w = el0_access && !read_only;
        out->x = !uxn;
    } else {
        int pan = pan_on && el0_access;
        out->r = !pan;
        out->w = !pan && !read_only;
        /* EL1 never executes what EL0 can write. */
        out->x = !pxn && !(el0_access && !read_only);
    }
    if ((cpu->sctlr_el1 >> 19) & 1 && !read_only && (el == 0 ? el0_access : 1)) out->x = 0; /* WXN */
    int ok = acc == HV_ACC_READ ? out->r : acc == HV_ACC_WRITE ? out->w : out->x;
    if (!ok) out->fsc = HV_FSC_PERMISSION(level);
}

static inline __attribute__((always_inline)) void walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, int pan_on, HvWalk *out, WalkCache *wc) {
    *out = (HvWalk){0};
    uint64_t sctlr = cpu->sctlr_el1;
    if (!(sctlr & 1)) {
        /* MMU off: flat, everything allowed. Data is Device-nGnRnE, fetches Normal. */
        out->pa = va;
        out->r = out->w = out->x = out->ng = 1; /* not global: no TLB entry outlives the MMU coming on */
        out->block_size = 1ull << 30;
        out->attr = acc == HV_ACC_EXEC ? 0xff : 0x00;
        return;
    }

    uint64_t tcr = cpu->tcr_el1;
    int hi = (va >> 55) & 1;
    int tbi = hi ? (tcr >> 38) & 1 : (tcr >> 37) & 1;
    int tbid = hi ? (tcr >> 52) & 1 : (tcr >> 51) & 1;
    if (acc == HV_ACC_EXEC && tbid) tbi = 0;
    uint32_t tsz = hi ? (tcr >> 16) & 63 : tcr & 63;
    int epd = hi ? (tcr >> 23) & 1 : (tcr >> 7) & 1;
    int hpd = hi ? (tcr >> 42) & 1 : (tcr >> 41) & 1;
    int g = granule_bits(hi ? (tcr >> 30) & 3 : (tcr >> 14) & 3, hi);
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;

    /* Bits above the input size must all match bit 55 (or bit 63 without TBI). */
    int top = tbi ? 55 : 63;
    uint64_t mask = (top - inputsize + 1 >= 64 ? ~0ull : ((1ull << (top - inputsize + 1)) - 1)) << inputsize;
    if ((va & mask) != (hi ? mask : 0) || epd) {
        out->fsc = HV_FSC_TRANSLATION(0);
        return;
    }

    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    int level = 4 - levels;
    uint64_t base = (hi ? cpu->ttbr1_el1 : cpu->ttbr0_el1) & OA_MASK & ~1ull;
    int ap_table = 0, pxn_table = 0, uxn_table = 0;

    for (;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t idx = (va >> shift) & ((1ull << idx_bits) - 1);
        uint64_t desc;
        if (read_desc(cpu->m, base + idx * 8, &desc) != 0) {
            out->fsc = 0x14 + level; /* synchronous external abort on a table walk */
            out->s1ptw = 1;
            return;
        }
        if (!(desc & 1)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3 && (desc & 2)) { /* table */
            base = desc & OA_MASK & ~((1ull << g) - 1);
            if (!hpd) {
                pxn_table |= (desc >> 59) & 1;
                uxn_table |= (desc >> 60) & 1;
                ap_table |= (desc >> 61) & 3;
            }
            continue;
        }
        if (level == 3 && !(desc & 2)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3) { /* block: 4K at levels 1-2, 16K and 64K at level 2 */
            if (level == 0 || (g != 12 && level == 1)) {
                out->fsc = HV_FSC_TRANSLATION(level);
                return;
            }
        }
        leaf(cpu, va, acc, el, pan_on, desc, level, shift, ap_table, pxn_table, uxn_table, out);
        if (wc && level == 3 && g == 14) {
            uint32_t k = (uint32_t)(va >> 25) & (WALK_CACHE - 1);
            wc->chunk[k] = (va >> 25) + 1;
            wc->base[k] = base;
            wc->perm[k] = (uint8_t)(ap_table | pxn_table << 2 | uxn_table << 3);
        }
        return;
    }
}

void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out) {
    walk(cpu, va, acc, el, (cpu->pstate_extra & HV_PSTATE_PAN) != 0, out, NULL);
}

static void walk_cached(HvCpu *cpu, uint64_t va, HvAccess acc, int el, int pan_on, HvWalk *out, WalkCache *wc) {
    uint32_t k = (uint32_t)(va >> 25) & (WALK_CACHE - 1);
    uint64_t desc;
    if (wc->chunk[k] == (va >> 25) + 1 && read_desc(cpu->m, wc->base[k] + ((va >> 14) & 2047) * 8, &desc) == 0) {
        *out = (HvWalk){0};
        if ((desc & 3) != 3) out->fsc = HV_FSC_TRANSLATION(3);
        else leaf(cpu, va, acc, el, pan_on, desc, 3, 14, wc->perm[k] & 3, (wc->perm[k] >> 2) & 1, (wc->perm[k] >> 3) & 1, out);
        return;
    }
    walk(cpu, va, acc, el, pan_on, out, wc);
}

/* The VA of the page an entry maps, from whichever tag it has. */
static uint64_t entry_va(const HvTlbEntry *e) {
    return e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
}

static int entry_empty(const HvTlbEntry *e) {
    return e->read_tag == HV_TLB_INVALID && e->exec_tag == HV_TLB_INVALID && e->write_tag == HV_TLB_INVALID;
}

/* Does the entry at code map a user (TTBR0) page? */
static int user_entry(const HvCpu *cpu, uint32_t code) {
    HvTlbEntry e = hv_tlb_get(cpu, code);
    if (entry_empty(&e)) return 0;
    return !((entry_va(&e) >> 55) & 1);
}

/* ---- HV_KLINEAR (HvCpu.klinear) ----
   Each live slot is a cached translation of a whole 32 MB chunk of kernel VAs, as a real TLB keeps a block entry. So whatever drops
   the entry of any page in it drops it too: a TLBI by VA or range here (clear_va, hv_tlb_flush_kernel_range) or from another CPU
   (klinear_drop_remote), and everything that empties the TLB (tlb_empty, hv_tlb_flush_all). Only loads use it, never stores: no
   page in it may be read-only for them, nor code (settle_code_page). Filled by klinear_fill alone. */
#define KLINEAR_SIZE (1ull << HV_KLINEAR_BITS)
#define KLINEAR_LOW 0x00ffffffffffffffull /* tagged addresses: by the low 56 bits, as TLBIs name them */
#define KLINEAR_PATIENCE 8 /* refills in a chunk of small pages before it is looked at page by page (2048 of them) */

static void klinear_drop_all(HvCpu *cpu) {
    if (!cpu->klinear_used) return;
    for (uint32_t s = 0; s < HV_KLINEAR_SLOTS; s++) {
        __atomic_store_n(&cpu->klinear[s].tag, hv_klinear_empty(s), __ATOMIC_RELAXED);
        cpu->klinear_no[s] = 0;
        cpu->klinear_seen[s] = 0;
    }
    cpu->klinear_used = 0;
}

/* The chunks of the span from va, by the CPU itself. */
static void klinear_drop(HvCpu *cpu, uint64_t va, uint64_t len) {
    if (!cpu->klinear_used) return;
    uint64_t first = (va & KLINEAR_LOW) >> HV_KLINEAR_BITS, last = ((va & KLINEAR_LOW) + (len ? len - 1 : 0)) >> HV_KLINEAR_BITS;
    if (last - first >= HV_KLINEAR_SLOTS) {
        klinear_drop_all(cpu);
        return;
    }
    for (uint64_t c = first; c <= last; c++) {
        uint32_t s = (uint32_t)c & (HV_KLINEAR_SLOTS - 1);
        uint64_t tag = cpu->klinear[s].tag;
        if (((cpu->klinear_no[s] & KLINEAR_LOW) >> HV_KLINEAR_BITS) == c) cpu->klinear_no[s] = 0; /* may be linear now */
        if (!hv_klinear_live(tag) || ((tag + HV_TLB_ADJ) & KLINEAR_LOW) >> HV_KLINEAR_BITS != c) continue;
        __atomic_store_n(&cpu->klinear[s].tag, hv_klinear_empty(s), __ATOMIC_RELAXED);
        if (cpu->m) cpu->m->stats.klinear[3]++;
    }
}

static void tlb_empty(HvCpu *cpu);

void hv_tlb_flush(HvCpu *cpu) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* what this CPU did through the entries comes before they go, for others that look (drop_remote_slot) */
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    if (cpu->m) cpu->m->stats.reset_why[0]++;
    hv_ijc_reset(cpu, 0); /* mappings changed: branch targets cached by VA are no longer trusted */
    hv_ijc_reset(cpu, 1);
    tlb_empty(cpu);
    hv_tlb_stash_drop(cpu, -1);
}

static void tlb_empty(HvCpu *cpu) {
    /* Only the entries filled since the last flush can be valid (both logs, unless one ran over). */
    uint32_t nu = cpu->nuser_fills, nk = cpu->nkernel_fills;
    if (!hv_knob[HV_K_FLUSHALL] && nu <= HV_USER_FILLS && nk <= HV_KERNEL_FILLS) {
        for (uint32_t k = 0; k < nu; k++) hv_tlb_clear(cpu, cpu->user_fills[k]);
        for (uint32_t k = 0; k < nk; k++) hv_tlb_clear(cpu, cpu->kernel_fills[k]);
    } else {
        memset(cpu->tlb_r, 0x80, sizeof cpu->tlb_r);
        memset(cpu->tlb_w, 0x80, sizeof cpu->tlb_w);
        memset(cpu->tlb_x, 0x80, sizeof cpu->tlb_x);
        for (int t = 0; t < 3; t++)
            for (uint32_t k = 0; k < 8; k++) cpu->tlb_r[hv_tlb_code(HV_TLB_NEAR + k, t)].tag = cpu->tlb_w[hv_tlb_code(HV_TLB_NEAR + k, t)].tag = HV_TLB_INVALID2;
    }
    hv_stack_drop(cpu);
    hv_site_drop(cpu);
    klinear_drop_all(cpu);
    cpu->nuser_fills = 0;
    cpu->nkernel_fills = 0;
}

/* Clear the tables of one half (user tables are the even flags values, kernel ones odd). */
static uint32_t hint_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 52);
}

static void ijc_clear(HvCpu *cpu, int kernel) {
    if (!cpu->pc_state) return;
    memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    for (int t = kernel; t < HV_IJC_TABLES; t += 2)
        memset(cpu->pc_state->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8), 0, HV_IJC_TABLE_BYTES);
}

/* ASIDs live in TTBR0 unless TCR.A1 puts them in TTBR1; then every process looks alike to us. */
static int current_asid(HvCpu *cpu) {
    return (cpu->tcr_el1 >> 22) & 1 ? -1 : (int)(cpu->ttbr0_el1 >> 48);
}

/* ---- the (user id, page) set ---- */

static uint64_t ucode_key(uint32_t cid, uint64_t va) {
    return ((uint64_t)cid << 40 | ((va >> HV_TLB_PAGE_BITS) & 0xffffffffffull)) + 1; /* never 0, the empty slot */
}

static uint32_t ucode_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> (64 - HV_UCODE_BITS));
}

static void ijc_clear_page(HvCpu *cpu, uint64_t page, int kernel, uint64_t salt, int local);

static void ucode_clear(HvPerCpu *m) {
    if (m) m->last_fill[0] = 0, hv_fill_seen_clear(m, 0), hv_fill_seen_clear(m, 1); /* the set has the kernel's pages too */
    if (m && m->ucode) memset(m->ucode, 0, (sizeof *m->ucode) << HV_UCODE_BITS);
    if (m && m->cid_head) memset(m->cid_head, 0, 65536 * sizeof *m->cid_head);
    if (m && m->page_head) memset(m->page_head, 0, (1u << HV_PAGE_IDS_BITS) * sizeof *m->page_head);
    if (m) m->ucode_count = 0;
}

static int ucode_has(HvPerCpu *m, uint32_t cid, uint64_t va) {
    uint64_t key = ucode_key(cid, va);
    for (uint32_t i = ucode_slot(key);; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1)) {
        if (m->ucode[i] == key) return 1;
        if (!m->ucode[i]) return 0;
    }
}

static uint32_t *page_chain(HvPerCpu *m, uint64_t va) {
    return &m->page_head[(((va >> HV_TLB_PAGE_BITS) & 0xffffffffffull) * 0x9e3779b97f4a7c15ull) >> (64 - HV_PAGE_IDS_BITS)];
}

/* A target in va's page (user: of the current user id; kernel: id 0) is about to be cached, the page being at host now.
   If targets cached while it was somewhere else are still there, they go first: a page's targets are all from one mapping,
   which is what ijc_reval checks. The set filling up starts both halves over. */
int hv_ucode_add(HvCpu *cpu, uint64_t va, uint64_t host) {
    HvPerCpu *m = cpu->pc_state;
    int kernel = (va >> 55) & 1;
    if (!m) return -1;
    for (;;) {
        uint64_t salt = hv_ijc_salt_of(cpu, va, kernel); /* HV_IJC_GLOBAL: the shared id, for a target looked up under it */
        uint32_t cid = kernel ? 0 : (uint32_t)(salt >> 48);
        if (!kernel && !cid) return -1;
        uint64_t key = ucode_key(cid, va);
        uint32_t i = ucode_slot(key);
        for (; m->ucode[i]; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1))
            if (m->ucode[i] == key) {
                if (m->ucode_host[i] == host) return (int)i;
                if (m->ucode_host[i]) ijc_clear_page(cpu, va & ~PAGE_MASK, kernel, salt, 1);
                m->ucode_host[i] = host;
                return (int)i;
            }
        if (m->ucode_count >= (1u << HV_UCODE_BITS) / 2) { /* half full: start over */
            ucode_clear(m);
            hv_ijc_reset(cpu, 0);
            hv_ijc_reset(cpu, 1);
            continue;
        }
        m->ucode_host[i] = host;
        if (m->ucode_offs) for (int k = 0; k < 8; k++) m->ucode_offs[i][k] = 0;
        if (m->ucode_adopt) m->ucode_adopt[i] = 0;
        m->ucode_next[i] = m->cid_head[cid];
        m->cid_head[cid] = i + 1;
        if (!kernel) {
            uint32_t *head = page_chain(m, va);
            m->page_next[i] = *head;
            *head = i + 1;
        }
        __atomic_store_n(&m->ucode[i], key, __ATOMIC_RELEASE);
        m->ucode_count++;
        return (int)i;
    }
}

/* The set's slot of (cid, va's page), -1 if it has none. */
static int ucode_find(HvPerCpu *m, uint32_t cid, uint64_t va) {
    uint64_t key = ucode_key(cid, va);
    for (uint32_t i = ucode_slot(key);; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1)) {
        if (m->ucode[i] == key) return (int)i;
        if (!m->ucode[i]) return -1;
    }
}

/* A user id no tag in the tables uses yet; when they run out, empty the user tables and start over. */
static uint16_t fresh_cid(HvCpu *cpu) {
    if (cpu->next_cid == 0 || cpu->next_cid > 0xffff) {
        if (cpu->pc_state && cpu->pc_state->cid_chunks) memset(cpu->pc_state->cid_chunks, 0, 65536 * sizeof *cpu->pc_state->cid_chunks);
        if (cpu->pc_state) cpu->pc_state->last_fill[0] = cpu->pc_state->last_fill[1] = 0, hv_fill_seen_clear(cpu->pc_state, 0), hv_fill_seen_clear(cpu->pc_state, 1);
        ijc_clear(cpu, 0);
        ucode_clear(cpu->pc_state);
        hv_ijc_reset(cpu, 1); /* the set had the kernel's pages too: a target it does not list would escape ijc_reval */
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
        if (cpu->pc_state && cpu->pc_state->cid_prev) {
            memset(cpu->pc_state->cid_prev, 0, 65536 * sizeof *cpu->pc_state->cid_prev);
            memset(cpu->pc_state->asid_last, 0, 65536 * sizeof *cpu->pc_state->asid_last);
        }
        cpu->nasid_log = 0;
        cpu->next_cid = 1;
        /* HV_IJC_GLOBAL: the shared id went with the rest (ijc_salts_sync gives a new one) */
        if (cpu->pc_state) cpu->pc_state->gshadow_gen++;
        cpu->ijc_gcid = 0, cpu->ijc_gbad = 0;
        cpu->cid_wraps++;
    }
    if (cpu->pc_state && cpu->pc_state->cid_head) {
        cpu->pc_state->cid_head[cpu->next_cid] = 0;
        cpu->pc_state->cid_epoch[cpu->next_cid] = cpu->pc_state->ijc_epoch;
        cpu->pc_state->cid_vmall[cpu->next_cid] = cpu->pc_state->vmall_epoch;
    }
    if (cpu->pc_state && cpu->pc_state->cid_chunks) memset(cpu->pc_state->cid_chunks[cpu->next_cid], 0, sizeof cpu->pc_state->cid_chunks[0]);
    return (uint16_t)cpu->next_cid++;
}

/* ---- HV_IJC_GLOBAL: one salt for every process's targets in the shared region ----
   Every process maps macOS's shared region (0x180000000-0x27fffffff) at the same VA, with global pages (nG clear: xnu
   switches between two shared regions with a TLBI VMALLE1). Keyed by each process's own id, the same targets were cached
   again for each process on each CPU, and again after each drop of its id: on the iPad over 90% of the light fills,
   some 600K/s, were of the shared region. Lookups of VAs in the region's 512 MB pieces take the CPU's shared id instead
   (HvCpu.ijc_rsalt), and a target is cached under it only from a global page: as a global TLB entry is, it is good for
   every ASID until a TLBI of its page (by VA or range, whatever ASID it names) or of everything, or its code changes, and
   each of those drops it (ijc_drop_va, ijc_drop_range_cid, hv_ijc_drop_code_page, hv_ijc_global_drop). A target there in
   a page that is not global turns its piece off for this CPU until the shared id next starts over. */
static int cid_live(const HvCpu *cpu, uint32_t cid) {
    return cid && (cid == cpu->ijc_gcid || cpu->asid_cid[cpu->cid_asid[cid]] == cid);
}

static int is_gsalt(const HvCpu *cpu, uint64_t salt) {
    return cpu->ijc_gcid && salt == (uint64_t)cpu->ijc_gcid << 48;
}

extern void hv_xjump_thunk(void), hv_xjump_thunk_g(void), hv_short_xjump(void), hv_short_xjump_g(void);

/* HvCpu.ijc_rsalt from ijc_salt[0], the shared id and the pieces turned off: after any of them changes. Only the CPU's
   own thread. With the knob on, it gives out the shared id if there is none. */
/* Until the knob is first on, nothing reads the table (translated code has the plain lookup, C takes ijc_salt[0]), so a
   process switch costs nothing more. Code translated with it on before the first sync finds the table empty (salt 0,
   which no user entry has): it misses, and is right. */
static void ijc_salts_sync(HvCpu *cpu) {
    int on = hv_knob[HV_K_IJCGLOBAL] == 1;
    if (!on && !cpu->rsalt_on) {
        cpu->ijc_gcid = 0;
        return;
    }
    cpu->rsalt_on = 1;
    if (!on) cpu->ijc_gcid = 0;
    else if (!cpu->ijc_gcid && cpu->pc_state) {
        uint32_t wraps = cpu->cid_wraps;
        uint16_t c = fresh_cid(cpu);
        cpu->ijc_gcid = c;
        cpu->cid_asid[c] = 0;
        if (cpu->cid_wraps != wraps) { /* the ids ran out: the running process's went too */
            hv_ijc_switch(cpu); /* which comes back here, with a shared id */
            return;
        }
    }
    uint64_t u = cpu->ijc_salt[0], g = (uint64_t)cpu->ijc_gcid << 48;
    for (uint32_t i = 0; i < HV_IJC_RSALTS; i++) cpu->ijc_rsalt[i] = u;
    if (g)
        for (uint32_t i = 0; i < HV_IJC_GN; i++)
            if (!(cpu->ijc_gbad >> i & 1)) cpu->ijc_rsalt[HV_IJC_GLO + i] = g;
    /* The thunks with the same lookup as translated code (either is right: one that does not find the target asks C). */
    cpu->xjump_thunk = (uint64_t)(on ? hv_xjump_thunk_g : hv_xjump_thunk);
    cpu->short_xjump = (uint64_t)(on ? hv_short_xjump_g : hv_short_xjump);
}

/* Every shared target is dead from here: a new id when the table is next synced. */
static void global_forget(HvCpu *cpu) {
    if (cpu->pc_state) {
        cpu->pc_state->gshadow_gen++; /* --stats: what the knob would drop, on or off */
        if (cpu->ijc_gcid && cpu->m && cpu->m->stats_interval) cpu->pc_state->hot.gdrop[0]++;
    }
    cpu->ijc_gcid = 0, cpu->ijc_gbad = 0;
}

void hv_ijc_global_drop(HvCpu *cpu) {
    int had = cpu->ijc_gcid || cpu->ijc_gbad;
    global_forget(cpu);
    if (had || hv_knob[HV_K_IJCGLOBAL] == 1) ijc_salts_sync(cpu);
}

/* --stats: a user fill in the shared region. Would the shared salt have had it? By the last fill of the VA on this CPU:
   none since what would have dropped it (0), another process's (1), the same id's (2: a conflict, a page dropped), the
   same ASID's under an older id (3: its id was dropped). Page drops are not counted, so 1 and 3 are upper bounds. */
static void gshadow_note(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (va - 0x180000000ull >= 0x100000000ull) return;
    __typeof__(p->gshadow[0]) *s = &p->gshadow[(va >> 2) * 0x9e3779b97f4a7c15ull >> 50];
    int asid = (cpu->tcr_el1 >> 22) & 1 ? -1 : (int)(cpu->ttbr0_el1 >> 48);
    uint32_t cid = (uint32_t)(cpu->ijc_salt[0] >> 48);
    int k = s->va != va || s->gen != p->gshadow_gen ? 0 : s->cid == cid ? 2 : asid >= 0 && s->asid == (uint32_t)asid ? 3 : 1;
    p->hot.gshare[k]++;
    s->va = va, s->cid = cid, s->asid = (uint32_t)asid, s->gen = p->gshadow_gen;
}

/* Empty a half of the return tables by giving it a new salt. From the CPU's own thread;
   the salts run out here, and it is the only one that may clear the tables. */
static void ret_new(HvCpu *cpu, int kernel) {
    if (cpu->ret_salt[kernel] >> 48 >= 0xf000) {
        hv_ret_clear(cpu); /* both halves: nothing is left under any salt */
        return;
    }
    __atomic_add_fetch(&cpu->ret_salt[kernel], 1ull << 48, __ATOMIC_RELAXED);
}

/* The same from another CPU's thread. 0 if it is too near running out to do it here. */
static int ret_new_remote(HvCpu *cpu, int kernel) {
    if (__atomic_load_n(&cpu->ret_salt[kernel], __ATOMIC_RELAXED) >> 48 >= 0xff00) return 0;
    __atomic_add_fetch(&cpu->ret_salt[kernel], 1ull << 48, __ATOMIC_RELAXED);
    return 1;
}

static void ijc_reval(HvCpu *cpu, uint32_t cid);

/* ---- global user pages ----
   A TLBI by VA or range that names an ASID drops a global page's translation too, whatever the ASID. But what is kept per
   process (entries put aside, cached branch targets) is dropped for the ASID named only: enough for a page of its own. So
   note the global pages mapped, and drop those for every process. */
static uint64_t page_number(uint64_t va) { return (va & 0x00ffffffffffffffull) >> HV_TLB_PAGE_BITS; } /* tagged addresses: by the low 56 bits */

static void global_note(HvPerCpu *p, uint64_t va) { /* before the page's entry, inside its walk: a TLBI after sees it, one meanwhile races */
    uint64_t n = page_number(va), *w = &p->global_pages[n >> 6 & 4095], bit = 1ull << (n & 63);
    if (!(*w & bit)) __atomic_store_n(w, *w | bit, __ATOMIC_RELAXED);
    if (n < p->global_lo) __atomic_store_n(&p->global_lo, n, __ATOMIC_RELAXED);
    if (n > p->global_hi) __atomic_store_n(&p->global_hi, n, __ATOMIC_RELAXED);
}

/* ---- pages a CPU may run code from ----
   Its TLB need not have an entry for the page it runs: another page took the slot, and jumps within a page look at nothing.
   Nor for one that a cached target or a return prediction, already read, is about to lead to. But an entry for execution
   there once was, since the switch to this process; or a cached target was from before it (ijc_drop_va says). */
static uint64_t *ran_word(HvPerCpu *p, uint64_t va, uint64_t *bit) {
    uint64_t h = page_number(va) * 0x9e3779b97f4a7c15ull;
    int kernel = (va >> 55) & 1;
    h >>= kernel ? 46 : 48;
    *bit = 1ull << (h & 63);
    return (kernel ? p->ran_kernel : p->ran_user) + (h >> 6);
}
static void ran_note(HvPerCpu *p, uint64_t va) { /* like global_note */
    uint64_t bit, *w = ran_word(p, va, &bit);
    if (!(*w & bit)) __atomic_store_n(w, *w | bit, __ATOMIC_RELAXED);
}

static int ran_page(HvPerCpu *p, uint64_t va) {
    uint64_t bit, *w = p ? ran_word(p, va, &bit) : NULL;
    return !p || (__atomic_load_n(w, __ATOMIC_RELAXED) & bit) != 0;
}

static int page_global(HvPerCpu *p, uint64_t va, uint64_t npages);

/* What is kept because the page tables still have it (HV_REVAL) may be of a page that was the process's own when it was filled and
   is global now: a TLBI naming another ASID must find that out, as after a fill. Returns 1 if it was not known: the caller walks
   again, since such a TLBI may have come in between and not seen the note. */
static int global_now(HvPerCpu *p, uint64_t va, const HvWalk *w) {
    if ((w->fsc && (w->fsc & ~3u) != HV_FSC_PERMISSION(0)) || w->ng || (va >> 55) & 1 || page_global(p, va, 1)) return 0;
    global_note(p, va);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return 1;
}

/* May one of the npages user pages from va be one? */
static int page_global(HvPerCpu *p, uint64_t va, uint64_t npages) {
    if (!npages) return 0;
    uint64_t first = page_number(va), last = first + npages - 1;
    uint64_t lo = __atomic_load_n(&p->global_lo, __ATOMIC_RELAXED), hi = __atomic_load_n(&p->global_hi, __ATOMIC_RELAXED);
    if (first < lo) first = lo;
    if (last > hi) last = hi;
    if (first > last) return 0;
    if (last - first >= 1u << 18) return 1;
    for (uint64_t n = first; n <= last; n = (n | 63) + 1) {
        uint64_t bits = __atomic_load_n(&p->global_pages[n >> 6 & 4095], __ATOMIC_RELAXED) >> (n & 63);
        if ((n | 63) > last) bits &= ~0ull >> (63 - (last - n));
        if (bits) return 1;
    }
    return 0;
}

/* The ASIDs given ids since the user half was last reset, each once, and only those with an id now. Without resets at TLBIs
   of everything (HV_VMALL_KEEP) the log would run over, and then a code change would drop every process's targets. */
static void asid_log_compact(HvCpu *cpu) {
    uint64_t seen[65536 / 64];
    for (uint32_t i = 0; i < 65536 / 64; i++) seen[i] = 0;
    uint32_t n = 0;
    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
        uint16_t a = cpu->asid_log[k];
        if (!cpu->asid_cid[a] || seen[a >> 6] >> (a & 63) & 1) continue;
        seen[a >> 6] |= 1ull << (a & 63);
        cpu->asid_log[n++] = a;
    }
    cpu->nasid_log = n;
}

void hv_ijc_switch(HvCpu *cpu) {
    int asid = current_asid(cpu);
    ret_new(cpu, 0); /* a switch forgets the old process's returns: its frames miss once at worst */
    if (asid < 0) { /* no ASIDs to tell processes apart: a switch forgets the old one */
        if (cpu->m && cpu->m->stats_interval) cpu->m->stats.cid_why[2]++;
        cpu->ijc_salt[0] = (uint64_t)fresh_cid(cpu) << 48;
        ijc_salts_sync(cpu);
        return;
    }
    uint64_t base = cpu->ttbr0_el1 & OA_MASK & ~1ull;
    HvPerCpu *p = cpu->pc_state;
    int fresh = !cpu->asid_cid[asid] || cpu->asid_base[asid] != base;
    /* A local TLBI VMALLE1 left its targets alone (hv_tlb_flush_local). The first switch after it walks for them: xnu's
       switch between shared regions empties TTBR0, sends the TLBI, and then sets the new process's (ASID 0 is that empty
       table's). Any other is dropped; with HV_VMALL_KEEP=2 kept unchecked, since xnu flushes for a process at its own
       switch when something of it may be stale. Whatever the knob is now: one may have been left by it set before. */
    int vmall = !fresh && p && p->cid_vmall[cpu->asid_cid[asid]] != p->vmall_epoch;
    if (vmall && !p->vmall_next) {
        if (hv_knob[HV_K_VMALLKEEP] == 2) {
            p->cid_vmall[cpu->asid_cid[asid]] = p->vmall_epoch;
            vmall = 0;
            if (cpu->m && cpu->m->stats_interval) cpu->m->stats.vmall_unchecked++;
        } else {
            fresh = 2;
            if (cpu->m && cpu->m->stats_interval) cpu->m->stats.vmall_dropped++;
        }
    }
    if (fresh) {
        if (cpu->m && cpu->m->stats_interval && fresh == 1) cpu->m->stats.cid_why[cpu->asid_cid[asid] ? 1 : 0]++;
        if (cpu->nasid_log == HV_ASID_LOG && hv_knob[HV_K_VMALLKEEP]) asid_log_compact(cpu);
        /* The id this ASID had under the same table, whose targets the new one may bring back page by page (ijc_adopt). */
        uint16_t prev = p && p->asid_last && cpu->asid_base[asid] == base ? p->asid_last[asid] : 0;
        cpu->asid_cid[asid] = fresh_cid(cpu);
        if (cpu->asid_cid[asid] == 1) prev = 0; /* the ids started over */
        if (p && p->cid_prev) p->cid_prev[cpu->asid_cid[asid]] = prev, p->asid_last[asid] = cpu->asid_cid[asid];
        cpu->asid_base[asid] = base;
        cpu->cid_asid[cpu->asid_cid[asid]] = (uint16_t)asid;
        if (cpu->nasid_log < HV_ASID_LOG) cpu->asid_log[cpu->nasid_log] = (uint16_t)asid;
        if (cpu->nasid_log <= HV_ASID_LOG) cpu->nasid_log++;
    } else if (p && (vmall || p->cid_epoch[cpu->asid_cid[asid]] != p->ijc_epoch)) {
        if (vmall && cpu->m && cpu->m->stats_interval) cpu->m->stats.vmall_reval++;
        ijc_reval(cpu, cpu->asid_cid[asid]); /* a TLBI of everything came while it was not running (hv_tlb_flush_all) */
    }
    if (p && asid) p->vmall_next = 0;
    cpu->ijc_salt[0] = (uint64_t)cpu->asid_cid[asid] << 48;
    ijc_salts_sync(cpu);
}

/* ---- revalidation (HV_REVAL) ----
   A TLBI of everything asks that no translation read from the page tables before it be used after it. Instead of
   forgetting them all and taking a miss for each again, walk the tables for each: now for what is live, when its
   address space next runs for what is put aside. What the walk still finds is what a miss would fill; the rest goes.
   Entries only lose tags here, so another CPU dropping some meanwhile needs no care. */

/* e (in TLB table `table`) with just the tags the page tables still allow. */
static HvTlbEntry reval_entry(HvCpu *cpu, HvTlbEntry e, int table, WalkCache *wc) {
    const HvTlbEntry none = {HV_TLB_INVALID, HV_TLB_INVALID, HV_TLB_INVALID, (int64_t)HV_TLB_INVALID};
    uint64_t va = entry_va(&e);
    int data = e.read_tag != HV_TLB_INVALID || e.write_tag != HV_TLB_INVALID;
    HvWalk w;
    walk_cached(cpu, va, data ? HV_ACC_READ : HV_ACC_EXEC, table ? 1 : 0, table == 2, &w, wc);
    if (global_now(cpu->pc_state, va, &w)) walk(cpu, va, data ? HV_ACC_READ : HV_ACC_EXEC, table ? 1 : 0, table == 2, &w, NULL);
    if (w.fsc && (w.fsc & ~3u) != HV_FSC_PERMISSION(0)) return none; /* a permission fault: r, w and x say what is left */
    if (w.block_size < (1ull << HV_TLB_PAGE_BITS)) return none;
    HvRam *ram = ram_of(cpu->m, w.pa);
    if (!ram || (uint64_t)(uintptr_t)(ram->host + ((w.pa & ~PAGE_MASK) - ram->pa)) - va != (uint64_t)e.addend) return none; /* another page */
    if (!w.r) e.read_tag = HV_TLB_INVALID;
    if (!w.w) e.write_tag = HV_TLB_INVALID;
    if (!w.x) e.exec_tag = HV_TLB_INVALID;
    return e;
}

/* The live entry at code: 0 if nothing of it is left. */
static int reval_live(HvCpu *cpu, uint32_t code, WalkCache *wc) {
    HvTlbEntry e = hv_tlb_get(cpu, code);
    if (entry_empty(&e)) return 0;
    HvTlbEntry now = reval_entry(cpu, e, (int)(code >> HV_TLB_BITS), wc);
    if (entry_empty(&now)) {
        hv_tlb_clear(cpu, code);
        return 0;
    }
    /* Only ever "invalid" is stored: another CPU may be dropping a tag this very moment, which must not come back. */
    if (now.read_tag != e.read_tag) {
        __atomic_store_n(&cpu->tlb_r[code].tag, hv_tlb_empty(code), __ATOMIC_RELAXED);
        hv_site_drop(cpu);
    }
    if (now.write_tag != e.write_tag) {
        __atomic_store_n(&cpu->tlb_w[code].tag, hv_tlb_empty(code), __ATOMIC_RELAXED);
        hv_stack_drop(cpu);
        hv_site_drop(cpu);
    }
    if (now.exec_tag != e.exec_tag) __atomic_store_n(&cpu->tlb_x[code], HV_TLB_INVALID, __ATOMIC_RELAXED);
    return 1;
}

/* The cached branch targets of user id cid (0: the kernel's), page by page as its list has them: a page still mapped
   for execution where it was when they were cached keeps them. */
static void ijc_reval(HvCpu *cpu, uint32_t cid) {
    HvPerCpu *p = cpu->pc_state;
    WalkCache wc;
    walk_cache_init(&wc);
    uint64_t salt = cid ? (uint64_t)cid << 48 : cpu->ijc_salt[1];
    uint64_t n = 0, lost = 0;
    for (uint32_t k = p->cid_head[cid]; k; k = p->ucode_next[k - 1]) {
        uint64_t host = p->ucode_host[k - 1];
        if (!host) continue; /* none cached since it was dropped */
        uint64_t va = ((p->ucode[k - 1] - 1) & 0xffffffffffull) << HV_TLB_PAGE_BITS;
        if (!cid) va |= 0xffc0000000000000ull; /* the key keeps bits 53..14 */
        HvWalk w;
        walk_cached(cpu, va, HV_ACC_EXEC, cid ? 0 : 1, 0, &w, &wc);
        if (global_now(p, va, &w)) walk(cpu, va, HV_ACC_EXEC, 0, 0, &w, NULL);
        n++;
        if (!w.fsc && w.block_size >= (1ull << HV_TLB_PAGE_BITS)) {
            HvRam *ram = ram_of(cpu->m, w.pa);
            if (ram && (uint64_t)(uintptr_t)(ram->host + ((w.pa & ~PAGE_MASK) - ram->pa)) == host) continue;
        }
        ijc_clear_page(cpu, va, !cid, salt, 1);
        p->ucode_host[k - 1] = 0;
        lost++;
    }
    p->last_fill[cid ? 0 : 1] = 0;
    hv_fill_seen_clear(p, cid ? 0 : 1);
    p->cid_epoch[cid] = p->ijc_epoch;
    p->cid_vmall[cid] = p->vmall_epoch;
    if (cpu->m->stats_interval) {
        cpu->m->stats.reval_ids++;
        cpu->m->stats.reval_pages += n;
        cpu->m->stats.reval_lost += lost;
    }
}

/* TLBI of everything, for this CPU. */
void hv_tlb_flush_all(HvCpu *cpu) {
    if (cpu->sites_loose || cpu->ksites_loose) hv_site_drop(cpu);
    HvPerCpu *p = cpu->pc_state;
    if (!hv_knob[HV_K_REVAL] || !p || !cpu->m || current_asid(cpu) < 0 || !(cpu->sctlr_el1 & 1) || p->ijc_low) {
        if (p) p->ijc_low = 0;
        hv_tlb_flush(cpu);
        return;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* the walks come after whatever led to the TLBI */
    cpu->m->stats.tlb_flushes++;
    klinear_drop_all(cpu); /* not walked again: filled again by the refills that need it */
    uint64_t t0 = cpu->m->stats_interval ? ticks() : 0;
    WalkCache wc;
    walk_cache_init(&wc);
    uint32_t nu = cpu->nuser_fills, nk = cpu->nkernel_fills, ku = 0, kk = 0;
    if (hv_knob[HV_K_REVAL] == 2) {
        tlb_empty(cpu); /* what is used again is walked for then */
    } else if (nu <= HV_USER_FILLS && nk <= HV_KERNEL_FILLS) {
        /* The logs, written over as they are read, with each code once: a slot filled again is in them again, in the
           kernel's too if it went from a user page to a kernel one or back. */
        uint64_t seen[HV_TLB_CODES / 64];
        for (uint32_t i = 0; i < HV_TLB_CODES / 64; i++) seen[i] = 0;
        for (uint32_t i = 0; i < nu; i++) {
            uint16_t code = cpu->user_fills[i];
            if (seen[code >> 6] >> (code & 63) & 1 || !user_entry(cpu, code)) continue;
            seen[code >> 6] |= 1ull << (code & 63);
            if (reval_live(cpu, code, &wc)) cpu->user_fills[ku++] = code;
        }
        for (uint32_t i = 0; i < nk; i++) {
            uint16_t code = cpu->kernel_fills[i];
            if (seen[code >> 6] >> (code & 63) & 1) continue; /* done: here, or it holds a user page by now */
            seen[code >> 6] |= 1ull << (code & 63);
            if (reval_live(cpu, code, &wc)) cpu->kernel_fills[kk++] = code;
        }
    } else { /* a log ran over: every slot, and new logs from what is left */
        for (uint32_t c = 0; c < HV_TLB_CODES; c++) {
            if (!reval_live(cpu, c, &wc)) continue;
            if (user_entry(cpu, c)) {
                if (ku < HV_USER_FILLS) cpu->user_fills[ku] = (uint16_t)c;
                if (ku <= HV_USER_FILLS) ku++;
            } else {
                if (kk < HV_KERNEL_FILLS) cpu->kernel_fills[kk] = (uint16_t)c;
                if (kk <= HV_KERNEL_FILLS) kk++;
            }
        }
    }
    cpu->nuser_fills = ku;
    cpu->nkernel_fills = kk;
    hv_tlb_stash_drop(cpu, -1); /* those are walked when they are brought back */
    ret_new(cpu, 0);
    ret_new(cpu, 1);
    p->ijc_epoch++; /* so are the other processes' branch targets (hv_ijc_switch) */
    hv_ijc_global_drop(cpu); /* HV_IJC_GLOBAL: dropped, not walked for (they are of no one process's tables) */
    ijc_reval(cpu, 0);
    uint32_t cid = (uint32_t)(cpu->ijc_salt[0] >> 48);
    if (cid) ijc_reval(cpu, cid);
    if (cpu->m->stats_interval) {
        cpu->m->stats.reval_flushes++;
        cpu->m->stats.reval_kept += ku + kk;
        cpu->m->stats.reval_ticks += ticks() - t0;
    }
}

/* A local TLBI VMALLE1 (HV_VMALL_KEEP). xnu sends one at a process switch between two shared regions, for the old region's
   global entries (and the new process's ASID if another one had it): on the iPad most of them, up to ~900 a second, and each
   emptied both halves of the branch cache, whose refills were most of the fills. Here a process's targets are under its own
   id, so none of the old region's can be found anyway; what may be out of date is a target whose page was remapped without
   a TLBI of its own. So the TLB goes as before, but the kernel's cached targets and the running process's are walked for
   and kept where the page tables still have them (ijc_reval); every other process's are walked for at the first switch
   after this, or dropped at their next switch (hv_ijc_switch). */
void hv_tlb_flush_local(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    if (!hv_knob[HV_K_VMALLKEEP] || hv_knob[HV_K_VMALLKEEP] == 3 || hv_knob[HV_K_REVAL] || !p || !cpu->m || current_asid(cpu) < 0 || !(cpu->sctlr_el1 & 1) || p->ijc_low) {
        hv_tlb_flush_all(cpu);
        return;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* as in hv_tlb_flush; and the walks come after whatever led to the TLBI */
    cpu->m->stats.tlb_flushes++;
    uint64_t t0 = cpu->m->stats_interval ? ticks() : 0;
    tlb_empty(cpu);
    hv_tlb_stash_drop(cpu, -1);
    ret_new(cpu, 0);
    ret_new(cpu, 1);
    p->vmall_epoch++;
    ijc_reval(cpu, 0);
    uint32_t cid = (uint32_t)(cpu->ijc_salt[0] >> 48);
    if (cid) ijc_reval(cpu, cid);
    p->vmall_next = 1;
    if (cpu->m->stats_interval) {
        cpu->m->stats.vmall_kept++;
        cpu->m->stats.vmall_ticks += ticks() - t0;
    }
}

void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid) {
    if (cpu->m) cpu->m->stats.ijc_resets++;
    cpu->asid_cid[asid] = 0;
    int cur = current_asid(cpu);
    if (cur == asid || cur < 0) hv_ijc_switch(cpu); /* without ASIDs, any drop may be about the current process */
}

void hv_ijc_reset(HvCpu *cpu, int kernel) {
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.ijc_reset_kind[kernel ? 1 : 0]++;
    ret_new(cpu, kernel);
    if (cpu->pc_state) cpu->pc_state->last_fill[0] = cpu->pc_state->last_fill[1] = 0, hv_fill_seen_clear(cpu->pc_state, 0), hv_fill_seen_clear(cpu->pc_state, 1);
    /* Every entry of the half is dead now (new ids or kernel generation): so are their hints. */
    if (cpu->pc_state) memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    if (cpu->m) {
        cpu->m->stats.ijc_resets++;
        memset(cpu->pc_state->ijc_pages[kernel], 0, sizeof cpu->pc_state->ijc_pages[kernel]);
    }
    if (kernel) {
        /* Kernel VAs have 0xffff in bits 63..48, so the salt must not make that 0 (the empty tag). */
        if (++cpu->kernel_gen >= 0xffff) {
            ijc_clear(cpu, 1);
            cpu->kernel_gen = 1;
        }
        /* None of the kernel's pages has targets now: hv_tlb_flush_local walks for those cached after this only. */
        if (hv_knob[HV_K_VMALLKEEP] && cpu->pc_state && cpu->pc_state->cid_head)
            for (uint32_t k = cpu->pc_state->cid_head[0]; k; k = cpu->pc_state->ucode_next[k - 1]) cpu->pc_state->ucode_host[k - 1] = 0;
        cpu->ijc_salt[1] = (uint64_t)cpu->kernel_gen << 48;
        return;
    }
    /* Every process gets a new user id: clear the ids given since the last time (all, if the log ran over).
       The (id, page) set keeps the dead ids' pages (no live id matches them) until it is half full. */
    if (cpu->nasid_log <= HV_ASID_LOG)
        for (uint32_t k = 0; k < cpu->nasid_log; k++) cpu->asid_cid[cpu->asid_log[k]] = 0;
    else
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
    cpu->nasid_log = 0;
    if (cpu->pc_state) cpu->pc_state->last_fill[0] = 0, hv_fill_seen_clear(cpu->pc_state, 0);
    global_forget(cpu); /* the shared id too (the switch gives a new one) */
    hv_ijc_switch(cpu);
}

/* TTBR0 changed or an ASID was dropped: only user-half (TTBR0) translations go;
   the kernel's TTBR1 entries stay. */
void hv_tlb_flush_user(HvCpu *cpu) {
    hv_usite_drop(cpu); /* HV_KSITES have none of these */
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* what this CPU did through the entries comes before they go, for others that look (drop_remote_slot) */
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    uint32_t n = cpu->nuser_fills;
    cpu->nuser_fills = 0;
    if (n <= HV_USER_FILLS) {
        for (uint32_t k = 0; k < n; k++)
            if (user_entry(cpu, cpu->user_fills[k])) hv_tlb_clear(cpu, cpu->user_fills[k]); /* the slot may hold a kernel page by now */
        return;
    }
    for (uint32_t c = 0; c < HV_TLB_CODES; c++)
        if (user_entry(cpu, c)) hv_tlb_clear(cpu, c);
}

/* A TLBI for a big user range: only the user entries filled since the last
   flush that fall in it (all of them if there were too many to list). */
void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    if (cpu->sites_loose & hv_site_bits(va, len)) hv_usite_drop(cpu);
    uint32_t n = cpu->nuser_fills;
    if (n > HV_USER_FILLS) {
        hv_tlb_flush_user(cpu);
        return;
    }
    if (cpu->m) if (cpu->m->stats_interval) cpu->m->stats.tlb_range_flushes++;
    uint64_t lo = va & 0x00ffffffffffffffull;
    for (uint32_t k = 0; k < n; k++) {
        HvTlbEntry e = hv_tlb_get(cpu, cpu->user_fills[k]);
        if (e.read_tag == HV_TLB_INVALID && e.exec_tag == HV_TLB_INVALID && e.write_tag == HV_TLB_INVALID) continue;
        uint64_t tag = entry_va(&e);
        if ((tag >> 55) & 1) continue; /* the slot holds a kernel page by now */
        /* Any overlap (a 4 KB-granule range may start inside the page); tagged addresses: by the low 56 bits. */
        uint64_t pg = tag & 0x00ffffffffffffffull;
        if (pg < lo + len && pg + PAGE_MASK + 1 > lo) hv_tlb_clear(cpu, cpu->user_fills[k]);
    }
}

/* A big range of kernel VAs. A full flush here also dropped every process's entries and both halves of the branch
   caches, and macOS 27 sends ranges like this hundreds of times a second (a phone running it did 120-260 full flushes a
   second, Sequoia none). Up to 64 MB page by page, as small ranges are; past that, a scan for kernel entries in the range
   and the kernel half of the branch caches. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    if ((cpu->sites_loose | cpu->ksites_loose) & hv_site_bits(va, len)) hv_site_drop(cpu);
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.kernel_ranges++;
    uint64_t first = va & ~(uint64_t)PAGE_MASK;
    if (len <= (4096ull << HV_TLB_PAGE_BITS)) {
        for (uint64_t p = first; p < va + len; p += 1ull << HV_TLB_PAGE_BITS) hv_tlb_flush_va_asid(cpu, p, -1);
        return;
    }
    uint64_t lo = first & 0x00ffffffffffffffull, hi = (va + len) & 0x00ffffffffffffffull; /* tagged addresses: by the low 56 bits */
    for (uint32_t c = 0; c < HV_TLB_CODES; c++) {
        HvTlbEntry e = hv_tlb_get(cpu, c);
        if (e.read_tag == HV_TLB_INVALID && e.exec_tag == HV_TLB_INVALID && e.write_tag == HV_TLB_INVALID) continue;
        uint64_t tag = entry_va(&e);
        if (!((tag >> 55) & 1)) continue; /* a process's page */
        uint64_t pg = tag & 0x00ffffffffffffffull;
        if (pg < hi && pg + PAGE_MASK + 1 > lo) hv_tlb_clear(cpu, c);
    }
    klinear_drop(cpu, va, len);
    hv_ijc_reset(cpu, 1);
}

/* A page just got translated code: writes to it must take the slow path from now
   on, so drop just the write permission of the entries that map it. */
static int maps_writable(const HvTlbHalf *w, const uint8_t *host_page) {
    return w->tag != HV_TLB_INVALID && (const uint8_t *)(uintptr_t)(w->tag + HV_TLB_ADJ + w->addend) == host_page;
}

/* RAM page pg just became code: drop write permission from cpu's entries for it. */
/* Returns 0 if the CPU has had no write entry for the page since the last time. */
int hv_tlb_protect_code_page(HvCpu *cpu, HvRam *ram, uint64_t pg) {
    uint64_t *hint = &ram->whint[(size_t)cpu->index * ram->npages + pg];
    uint64_t h = __atomic_exchange_n(hint, 0, __ATOMIC_SEQ_CST);
    const uint8_t *host_page = ram->host + (pg << HV_TLB_PAGE_BITS);
    if (cpu->m) if (cpu->m->stats_interval) cpu->m->stats.protect_kind[h & HV_WHINT_MANY ? 2 : h ? 1 : 0]++;
    if (h & HV_WHINT_MANY) {
        hv_tlb_protect_code(cpu, host_page);
        return 1;
    }
    for (int k = 0; k < 3; k++) {
        uint64_t c = h >> (16 * k) & 0xffff;
        if (!c) continue;
        HvTlbHalf *w = &cpu->tlb_w[c - 1];
        if (maps_writable(w, host_page)) w->tag = hv_tlb_empty((uint32_t)c - 1);
    }
    if (h) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        hv_stack_drop(cpu);
    }
    return h != 0;
}

void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page) {
    for (uint32_t c = 0; c < HV_TLB_CODES; c++)
        if (maps_writable(&cpu->tlb_w[c], host_page)) cpu->tlb_w[c].tag = hv_tlb_empty(c);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    hv_stack_drop(cpu);
}

/* Forget one salt's cached targets in one 16 KB page. A page's 4096 possible
   targets have 4096 known slots in each table, so only those are looked at. */
/* local: cpu itself (it may empty the page's hint slot afterwards). */
static void ijc_clear_page(HvCpu *cpu, uint64_t page, int kernel, uint64_t salt, int local) {
    HvPerCpu *m = cpu->pc_state;
    uint64_t key = (page ^ salt) | 1;
    __typeof__(m->ijc_hint[0][0]) *h = &m->ijc_hint[kernel][hint_slot(key)];
    uint64_t hk = __atomic_load_n(&h->key, __ATOMIC_RELAXED);
    /* Another key's slot means this one has filled nothing since its own drop or the last reset. */
    uint64_t bits = hk == key ? __atomic_load_n(&h->bits, __ATOMIC_RELAXED) : hk == ~0ull ? ~0ull : 0;
    if (!bits) return;
    for (int t = kernel; t < HV_IJC_TABLES; t += 2) {
        if (!(m->ijc_tables_used >> t & 1)) continue;
        uint64_t *tab = m->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
        for (uint32_t piece = 0; piece < 64; piece++) {
            if (!(bits >> piece & 1)) continue;
            for (uint32_t o = piece * 64; o < piece * 64 + 64; o++) {
                uint64_t tag = (page | (uint64_t)o << 2) ^ salt;
                uint64_t *ent = tab + (size_t)hv_ijc_index(tag) * 2;
                if (ent[0] == tag) ent[0] = 0;
                if (ent[2] == tag) ent[2] = 0;
            }
        }
    }
    if (local && hk == key) h->key = 0, h->bits = 0;
}

/* One user page in every address space (TLBI VAAE1, a page's code changing): each live user id's targets in it, as the
   (id, page) set has them. HV_ALLASID=0, or ids given out that are not all known: the whole user half starts over. */
/* The same by the page's chain (HV_PAGE_IDS), whether or not the ids given out are all known. An id that is no process's any more
   never is again until the set is emptied (fresh_cid): it leaves the chain here. */
static void ijc_clear_page_ids(HvCpu *cpu, uint64_t page) {
    HvPerCpu *p = cpu->pc_state;
    uint64_t want = (page >> HV_TLB_PAGE_BITS) & 0xffffffffffull, n = 0;
    for (uint32_t *at = page_chain(p, page); *at;) {
        uint32_t i = *at - 1;
        uint64_t key = p->ucode[i] - 1;
        uint32_t cid = (uint32_t)(key >> 40);
        n++;
        if (!cid_live(cpu, cid)) {
            *at = p->page_next[i];
            continue;
        }
        if ((key & 0xffffffffffull) == want) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, 1);
        at = &p->page_next[i];
    }
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.page_drops++, cpu->m->stats.page_ids += n;
}

static void ijc_clear_page_all(HvCpu *cpu, uint64_t page) {
    uint32_t g = cpu->ijc_gcid;
    if (g && ucode_has(cpu->pc_state, g, page)) ijc_clear_page(cpu, page, 0, (uint64_t)g << 48, 1);
    if (hv_knob[HV_K_PAGEIDS]) {
        ijc_clear_page_ids(cpu, page);
        return;
    }
    if (!hv_knob[HV_K_ALLASID] || cpu->nasid_log > HV_ASID_LOG) {
        if (cpu->m) cpu->m->stats.reset_why[5]++;
        hv_ijc_reset(cpu, 0);
        return;
    }
    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
        uint32_t cid = cpu->asid_cid[cpu->asid_log[k]];
        if (cid && ucode_has(cpu->pc_state, cid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, 1);
    }
}

/* Something of p's TLB or cached targets goes, from outside: until this TLBI is over, others' of the page may not be either. */
static void drop_open(HvPerCpu *p, int *wait) {
    if (!(*wait & HV_DROP_OPEN)) __atomic_add_fetch(&p->drops_open, 1, __ATOMIC_SEQ_CST);
    *wait |= HV_DROP_OPEN | HV_DROP_WAIT;
}

/* The page may hold cached branch targets even if its TLB entry is gone: forget
   them, if the filters say it has any. */
/* wait: another CPU doing it (hv_tlbi_drop_remote_va; NULL: cpu itself): returns 0 instead of
   starting the user half over, which only cpu itself may do. 2: there may have been targets in the page. */
static int ijc_drop_va(HvCpu *cpu, uint64_t va, int asid, int *wait) {
    const int remote = wait != NULL;
    int kernel = (va >> 55) & 1;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (!kernel && asid >= 0 && m && p && page_global(p, va, 1)) { /* every process's, whichever is named */
        if (remote) return 0; /* the target does all of it, what it put aside too */
        m->stats.reset_why[2]++;
        hv_ijc_drop_code_page(cpu, va & ~(uint64_t)PAGE_MASK);
        return 1;
    }
    {   /* A return may lead into the page. For the kernel only if it is code the CPU has run;
           xnu remaps data all the time and its code hardly ever. For a process only if it is the
           one running: a switch forgets the returns of the others anyway. */
        uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
        int some = kernel ? ran_page(p, page) : asid < 0 || asid == current_asid(cpu) || current_asid(cpu) < 0;
        if (some) {
            if (!remote) ret_new(cpu, kernel);
            else if (!ret_new_remote(cpu, kernel)) return 0;
        }
    }
    if (m && p) {
        int drop = 0;
        if (kernel) {
            uint32_t k = hv_ijc_key(va, cpu->ijc_salt[1]);
            drop = p->ijc_keyed[k >> 6] >> (k & 63) & 1;
        } else if (asid < 0) { /* every address space: any process's targets in the page count */
            uint32_t h = (uint32_t)(va >> HV_TLB_PAGE_BITS) & 0xffff;
            drop = p->ijc_pages[0][h >> 6] >> (h & 63) & 1;
        } else {
            uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
            drop = (salt >> 48) && ucode_has(p, (uint32_t)(salt >> 48), va);
        }
        /* HV_IJC_GLOBAL: a TLBI by VA drops global entries whatever ASID it names, so the shared id's targets go too. */
        uint32_t g = kernel ? 0 : __atomic_load_n(&cpu->ijc_gcid, __ATOMIC_RELAXED);
        int gdrop = g && ucode_has(p, g, va);
        if (drop || gdrop) {
            if (remote && !kernel && asid < 0) return 0;
            if (remote) drop_open(p, wait); /* a third CPU's TLBI finds none now, but cpu may be on its way to one */
            m->stats.reset_why[kernel ? 3 : 2]++;
            uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            if (gdrop) {
                if (m->stats_interval) p->hot.gdrop[1]++;
                ijc_clear_page(cpu, page, 0, (uint64_t)g << 48, !remote);
            }
            if (!drop) return 2;
            if (kernel) ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], !remote);
            else if (asid < 0) ijc_clear_page_all(cpu, page);
            else ijc_clear_page(cpu, page, 0, current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48, !remote);
            return 2;
        }
    }
    return 1;
}

void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid) {
    ijc_drop_va(cpu, va, asid, NULL);
}

static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid);

/* Does the entry map va's page? By the low 56 bits: tagged addresses. */
static int entry_maps(const HvTlbEntry *e, uint64_t va) {
    return !entry_empty(e) && !((entry_va(e) ^ va) & 0x00ffffffffffc000ull);
}

/* This CPU's live entries for va's page. HV_TLBI_EXACT: only those, not whatever else is in their slots.
   Whichever address space the TLBI names: one by VA drops global pages too (the shared region's), and entries do not say
   whether they are. */
static void clear_va(HvCpu *cpu, uint64_t va, uint32_t idx) {
    klinear_drop(cpu, va, 1); /* a chunk holding the page */
    if ((cpu->sites_loose | (va >> 55 & 1 ? cpu->ksites_loose : 0)) & hv_site_bits(va, 1)) hv_site_drop(cpu); /* HV_KSITES: kernel pages alone */
    int exact = hv_knob[HV_K_TLBIEXACT];
    for (int el = 0; el < 3; el++) {
        uint32_t code = hv_tlb_code(idx, el);
        if (exact || (el ? cpu->ksites_used : cpu->sites_used)) { /* another page's entry gone would take every site with it (hv_tlb_set) */
            HvTlbEntry e = hv_tlb_get(cpu, code);
            if (!entry_maps(&e, va)) continue;
        }
        hv_tlb_clear(cpu, code);
    }
}

/* TLBI ASIDE1: are the live user entries another address space's? (It leaves global ones alone, unlike those by VA or range.) */
int hv_tlb_other_asid(HvCpu *cpu, int asid) {
    return hv_knob[HV_K_TLBIEXACT] && asid >= 0 && current_asid(cpu) >= 0 && asid != current_asid(cpu);
}

void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid) {
    /* Tagged addresses may sit in any slot's tag byte, so check by the low 56 bits. */
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    hv_ijc_drop_va(cpu, va, asid);
    if (!((va >> 55) & 1)) {
        hv_tlb_stash_drop(cpu, asid);
        if (cpu->pc_state && asid >= 0 && page_global(cpu->pc_state, va, 1)) stash_drop_va(cpu->pc_state, va, -1);
    }
    clear_va(cpu, va, idx);
}

/* One page (a TLBI by VA): as hv_tlb_flush_va_asid, but in the stashes only that page's entries go,
   not every entry of the address space (macOS 27 sends tens of thousands a second, and each made a
   process refill its whole TLB the next time it ran). */
void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid) {
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    hv_ijc_drop_va(cpu, va, asid);
    if (!((va >> 55) & 1) && cpu->pc_state) stash_drop_va(cpu->pc_state, va, asid);
    clear_va(cpu, va, idx);
}

/* A TLBI by range too big to do page by page in the TLB (which then drops its
   user half): forget cached branch targets only in the range's code pages. */
static int ijc_drop_range_cid(HvCpu *cpu, uint64_t va, uint64_t len, uint32_t cid);
static void drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid);

void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    if (!cpu->m) return;
    /* HV_IJC_GLOBAL: a range TLBI drops global entries in it whatever ASID it names. */
    if (cpu->ijc_gcid && !ijc_drop_range_cid(cpu, va, len, cpu->ijc_gcid)) hv_ijc_global_drop(cpu);
    drop_range(cpu, va, len, asid);
}

static void drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    HvMachine *m = cpu->m;
    if (asid < 0 && hv_knob[HV_K_ALLASID] && current_asid(cpu) >= 0 && cpu->nasid_log <= HV_ASID_LOG) { /* every address space with an id, one by one */
        uint32_t n = cpu->nasid_log;
        uint16_t which[HV_ASID_LOG]; /* dropping one whole may log its ASID again */
        for (uint32_t k = 0; k < n; k++) which[k] = cpu->asid_log[k];
        for (uint32_t k = 0; k < n; k++)
            if (cpu->asid_cid[which[k]]) drop_range(cpu, va, len, which[k]);
        return;
    }
    if (asid < 0) { /* every address space */
        m->stats.reset_why[5]++;
        hv_ijc_reset(cpu, 0);
        return;
    }
    HvPerCpu *pcs = cpu->pc_state;
    if (current_asid(cpu) >= 0 && page_global(pcs, va, ((va + len - 1) >> HV_TLB_PAGE_BITS) - (va >> HV_TLB_PAGE_BITS) + 1)) {
        /* Other processes' too: xnu sends one for the whole shared region, naming a dead process, whose pages are nearly all
           still mapped. So walk for what is cached (ijc_reval), the running process's now, the others' when they run next. */
        __atomic_thread_fence(__ATOMIC_SEQ_CST); /* the walks come after whatever led to the TLBI */
        ret_new(cpu, 0);
        pcs->ijc_epoch++;
        uint32_t cid = (uint32_t)(cpu->ijc_salt[0] >> 48);
        if (cid) ijc_reval(cpu, cid);
    }
    if (asid == current_asid(cpu) || current_asid(cpu) < 0) ret_new(cpu, 0);
    uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
    uint32_t cid = (uint32_t)(salt >> 48);
    if (!cid) return; /* nothing cached for it */
    if (!ijc_drop_range_cid(cpu, va, len, cid)) {
        if (m->stats_interval) m->stats.ijc_reset_kind[3]++;
        hv_ijc_drop_asid(cpu, (uint16_t)asid);
    }
}

/* One user id's cached targets in the range: 1 if done, 0 if that is more work than dropping the id whole (the caller does). */
static int ijc_drop_range_cid(HvCpu *cpu, uint64_t va, uint64_t len, uint32_t cid) {
    HvMachine *m = cpu->m;
    uint64_t salt = (uint64_t)cid << 48;
    uint64_t first = va >> HV_TLB_PAGE_BITS, last = (va + len - 1) >> HV_TLB_PAGE_BITS;
    {   /* nothing cached in the chunks the range covers: nothing to drop */
        uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25;
        int any = c1 - c0 >= 255;
        for (uint64_t c = c0; !any && c <= c1; c++)
            any = cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1;
        if (!any) {
            if (m->stats_interval) m->stats.range_spared++;
            return 1;
        }
    }
    /* Page by page, but only in the range's 32 MB chunks that hold cached targets (a big unmapping, a heap or a
       file, mostly holds none); past 4096 such pages, scanning costs more than the cold start: drop the address space. */
    uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25, n = 0;
    int wide = c1 - c0 >= 255; /* the chunk bits wrap at 8 GB */
    for (uint64_t c = c0; !wide && c <= c1 && n < 4096; c++)
        if (cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1) {
            uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
            n += b - a + 1;
        }
    if (wide || n >= 4096) return 0;
    for (uint64_t c = c0; c <= c1; c++) {
        if (!(cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
        uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
        for (uint64_t p = a; p <= b; p++)
            if (ucode_has(cpu->pc_state, cid, p << HV_TLB_PAGE_BITS)) {
                m->stats.reset_why[2]++;
                if (cid == cpu->ijc_gcid && m->stats_interval) cpu->pc_state->hot.gdrop[1]++;
                ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, salt, 1);
            }
    }
    return 1;
}

void hv_tlb_flush_va(HvCpu *cpu, uint64_t va) {
    hv_tlb_flush_va_asid(cpu, va, -1);
}

/* A writable entry just went into the TLB at code (slot << 2 | table) for RAM
   page pg. Another CPU may have just translated code from the page, setting
   code_pages and then dropping write tags in every TLB: if that came before
   this entry was there, it must not stay writable. */
static void stash_drop(HvPerCpu *p, int asid);

/* Say where, so that the page becoming code drops just this entry (or, if
   this CPU now maps it writable twice, makes the protector scan). The check
   that must follow, after a full fence, is write_guard's last two lines. */
static void write_hint(HvCpu *cpu, HvRam *ram, uint64_t pg, uint32_t code) {
    uint64_t *hint = &ram->whint[(size_t)cpu->index * ram->npages + pg];
    uint64_t mine = code + 1, old = __atomic_load_n(hint, __ATOMIC_RELAXED), now = old;
    const uint8_t *host_page = ram->host + (pg << HV_TLB_PAGE_BITS);
    if (!(old & HV_WHINT_MANY)) {
        /* Up to three entries: this one, in a free place or one whose entry maps
           something else by now; beyond that the protector scans. */
        int have = 0, place = -1;
        for (int k = 0; k < 3; k++) {
            uint64_t c = old >> (16 * k) & 0xffff;
            if (c == mine) have = 1;
            else if (place < 0 && (!c || !maps_writable(&cpu->tlb_w[c - 1], host_page))) place = k;
        }
        if (!have) now = place >= 0 ? (old & ~(0xffffull << (16 * place))) | mine << (16 * place) : HV_WHINT_MANY;
        if (now != old) __atomic_store_n(hint, now, __ATOMIC_RELAXED);
    }
}

static void write_guard(HvCpu *cpu, HvRam *ram, uint64_t pg, uint32_t code) {
    write_hint(cpu, ram, pg, code);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) {
        cpu->tlb_w[code].tag = hv_tlb_empty(code);
        hv_stack_drop(cpu);
    }
}

/* HV_KVA_HIST (measuring, for a kernel fastmem window): which kernel VAs get TLB fills, per GB from the bottom of xnu's
   kernel VA space, and how many distinct 16 KB pages. hv_kva_hist_dump writes it out. */
#define KVA_GBS 2048 /* buckets: 2048 of 1 GB from 0xfffffe0000000000 by default; HV_KVA_BASE (hex) and HV_KVA_SHIFT move and widen them */
static uint64_t KVA_BASE = 0xfffffe0000000000ull;
static int kva_shift = 30;
static uint64_t kva_fills[KVA_GBS], kva_pages_n[KVA_GBS], kva_below, kva_above;
static uint8_t *kva_seen; /* one bit per page */
static int kva_on = -1;
static void kva_note(uint64_t va) {
    if (kva_on < 0) {
        kva_on = getenv("HV_KVA_HIST") != NULL;
        if (getenv("HV_KVA_BASE")) KVA_BASE = strtoull(getenv("HV_KVA_BASE"), NULL, 16);
        if (getenv("HV_KVA_SHIFT")) kva_shift = atoi(getenv("HV_KVA_SHIFT"));
    }
    if (!kva_on) return;
    if (!kva_seen) kva_seen = calloc((size_t)KVA_GBS << (kva_shift - HV_TLB_PAGE_BITS - 3), 1);
    if (va < KVA_BASE) { __atomic_add_fetch(&kva_below, 1, __ATOMIC_RELAXED); return; }
    uint64_t off = va - KVA_BASE, gb = off >> kva_shift;
    if (gb >= KVA_GBS) { __atomic_add_fetch(&kva_above, 1, __ATOMIC_RELAXED); return; }
    __atomic_add_fetch(&kva_fills[gb], 1, __ATOMIC_RELAXED);
    uint64_t pg = off >> HV_TLB_PAGE_BITS;
    uint8_t bit = (uint8_t)(1u << (pg & 7));
    if (!(__atomic_fetch_or(&kva_seen[pg >> 3], bit, __ATOMIC_RELAXED) & bit)) __atomic_add_fetch(&kva_pages_n[gb], 1, __ATOMIC_RELAXED);
}

void hv_kva_hist_dump(FILE *f) {
    if (kva_on <= 0) return;
    fprintf(f, "kva below %llu above %llu (outside %d buckets of 2^%d bytes from %llx)\n", (unsigned long long)kva_below, (unsigned long long)kva_above, KVA_GBS, kva_shift, (unsigned long long)KVA_BASE);
    for (int g = 0; g < KVA_GBS; g++)
        if (kva_fills[g]) fprintf(f, "kva gb %d fills %llu pages %llu\n", g, (unsigned long long)kva_fills[g], (unsigned long long)kva_pages_n[g]);
}

static void tlb_fill(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if (cpu->pc_state) { /* also a small guest page, that gets no entry */
        if (w->x) ran_note(cpu->pc_state, va);
        if (!w->ng && !((va >> 55) & 1)) global_note(cpu->pc_state, va);
    }
    if ((va >> 55) & 1) kva_note(va & ~(uint64_t)PAGE_MASK);
    if (w->block_size < (1ull << HV_TLB_PAGE_BITS)) return; /* smaller guest pages: slow path only */
    HvRam *ram = ram_of(cpu->m, w->pa);
    if (!ram) return;
    uint64_t page_pa = w->pa & ~PAGE_MASK;
    if (page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return;
    uint64_t pg = (page_pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint64_t page_va = va & ~PAGE_MASK;
    int table = hv_tlb_table(cpu, el);
    uint32_t slot = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    uint32_t code = hv_tlb_code(slot, table);
    if (!((page_va >> 55) & 1)) {
        if (cpu->nuser_fills < HV_USER_FILLS) cpu->user_fills[cpu->nuser_fills] = (uint16_t)code;
        if (cpu->nuser_fills <= HV_USER_FILLS) cpu->nuser_fills++;
    } else {
        if (cpu->nkernel_fills < HV_KERNEL_FILLS) cpu->kernel_fills[cpu->nkernel_fills] = (uint16_t)code;
        if (cpu->nkernel_fills <= HV_KERNEL_FILLS) cpu->nkernel_fills++;
    }
    HvTlbEntry e;
    e.addend = (int64_t)((uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - page_va);
    e.read_tag = w->r ? page_va - HV_TLB_ADJ : HV_TLB_INVALID;
    /* Writes to ROM or to pages we translated from take the slow path. */
    e.write_tag = w->w && !ram->readonly && !ram->code_pages[pg] ? page_va - HV_TLB_ADJ : HV_TLB_INVALID;
    /* A watched page takes the slow path for every write. */
    if (cpu->m->watch_va && (cpu->m->watch_va & ~PAGE_MASK & 0x00ffffffffffffffull) == (page_va & 0x00ffffffffffffffull))
        e.write_tag = HV_TLB_INVALID;
    if (cpu->m->watch_pa && (cpu->m->watch_pa & ~PAGE_MASK) == page_pa) e.write_tag = HV_TLB_INVALID;
    e.exec_tag = w->x ? hv_exec_key(page_va, e.addend) : HV_TLB_INVALID;
    hv_tlb_set(cpu, code, e);
    if (cpu->m->memstat) hv_memstat_fill(cpu, code, va, w->pa, w->w, w->x, w->ng);
    if (e.write_tag != HV_TLB_INVALID) write_guard(cpu, ram, pg, code);
}

/* Walks that may fill the TLB are bracketed by the CPU's walk_seq (odd while
   one runs), so another CPU's TLBI can drop entries here itself and know no
   fill from an old page table raced it (hv_tlbi_drop_remote_va).
   Each walk logs the page it may fill first (walk_page), so a TLBI of another page need not count it as a race.
   HV_WALK_ANY: a process switch, which saves and restores many entries and the stashes. */
#define HV_WALK_ANY (~0ull)
#define WALK_LOG 8
#define WALK_PAGE_BITS 0x00ffffffffffc000ull /* by the low 56 bits, as drops compare tagged addresses */

static void walk_begin(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    uint32_t k = p->walk_seq >> 1; /* only this CPU moves it */
    /* The entry is walk k - WALK_LOG's too: a reader that sees it rewritten must also see walk_seq at 2k or past it.
       A release store (walks_elsewhere's acquire fence pairs with it; walk_end's release does not order a later store). */
    __atomic_store_n(&p->walk_page[k & (WALK_LOG - 1)], va == HV_WALK_ANY ? HV_WALK_ANY : va & WALK_PAGE_BITS, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->walk_seq, 1, __ATOMIC_SEQ_CST); /* after the log entry, as its release */
}

static void walk_end(HvCpu *cpu) {
    if (cpu->pc_state) __atomic_add_fetch(&cpu->pc_state->walk_seq, 1, __ATOMIC_RELEASE);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host);

uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa) {
    /* The TLB entry first, as translated code trusts it: slow paths that are slow for another reason (a page's
       last bytes, the access kind) need no walk (macOS 27: 100-250K a second). */
    if (acc != HV_ACC_EXEC && cpu->m) {
        uint32_t code = hv_tlb_code((uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, el));
        const HvTlbHalf *e = acc == HV_ACC_WRITE ? &cpu->tlb_w[code] : &cpu->tlb_r[code];
        uint64_t tag = e->tag;
        if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == (va & ~(uint64_t)PAGE_MASK)) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
            HvRam *ram = ram_of_host(cpu->m, host);
            if (ram) {
                *pa = ram->pa + (uint64_t)(host - ram->host);
                return 0;
            }
        }
    }
    HvWalk w;
    walk_begin(cpu, va);
    hv_mmu_walk(cpu, va, acc, el, &w);
    if (!w.fsc) tlb_fill(cpu, va, el, &w);
    walk_end(cpu);
    if (w.fsc) return w.fsc;
    *pa = w.pa;
    return 0;
}

/* HV_WALK_LOG: whether target's walks that ran (or were running) while walk_seq went from s1 to s2 all filled pages
   outside the npages from va, so none can have refilled one of them from the old page tables. By its log of the last
   WALK_LOG walks (a process switch counts as every page). Without the knob, only "no walk at all" passes. */
static int walks_elsewhere(HvCpu *target, uint32_t s1, uint32_t s2, uint64_t va, uint64_t npages) {
    if (s1 == s2 && !(s1 & 1)) return 1;
    if (!hv_knob[HV_K_WALKLOG]) return 0;
    HvPerCpu *p = target->pc_state;
    uint32_t k1 = s1 >> 1, k2 = (s2 + 1) >> 1; /* walks k1 .. k2 - 1 */
    if (k2 - k1 > WALK_LOG) return 0;
    uint64_t lo = va & WALK_PAGE_BITS, span = npages << HV_TLB_PAGE_BITS;
    for (uint32_t k = k1; k != k2; k++) {
        uint64_t pg = __atomic_load_n(&p->walk_page[k & (WALK_LOG - 1)], __ATOMIC_RELAXED);
        if (pg == HV_WALK_ANY || ((pg - lo) & 0x00ffffffffffffffull) < span) return 0;
    }
    /* and no later walk wrote over an entry while it was read: walk k1 + WALK_LOG writes k1's entry once walk_seq is
       2 (k1 + WALK_LOG), before it goes odd */
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t s3 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s3 >> 1) - k1 >= WALK_LOG) return 0;
    if (target->m->stats_interval) target->m->stats.race_other_page++;
    return 1;
}

/* A CPU past its check of an entry (or of a walk, in C) may still be about to load or store there, however long it is off
   its core, and the TLBI is not over before it has: it must be seen to leave its block (hv_cpu_post, hv_cpu_sync). Only a CPU
   that has an entry for the page can be there, or had one until
   - it put something else in the entry's place itself: it was done with the old one by then, and the walk's walk_seq orders
     the two for a CPU that sees the new one;
   - another CPU dropped it, for a TLBI of its own. That one waits; drops_open, up before the tags go, says so until it is over.
   An access that fills no entry (not RAM, a small guest page) is found by the log of walks.
   *wait: 0, or HV_DROP_WAIT once target must be waited for, | HV_DROP_OPEN once this CPU counts in drops_open: both stay
   over a drop tried again, which finds the entries gone. HV_TLBI_ACK: 1, this; 2, always wait; 0, never (wrong: to compare). */
static void drop_tag(HvPerCpu *p, uint64_t *tag, uint64_t have, uint64_t empty, int *wait) {
    drop_open(p, wait);
    __atomic_compare_exchange_n(tag, &have, empty, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED); /* else target just put another there: a walk of its */
}

/* HV_KLINEAR: target's chunks that hold pages of the span from va (by the low 56 bits), as drop_remote_slot does its entries:
   it may be past its check of one, so it must be seen to leave its block (drop_tag says so). A chunk it fills meanwhile is filled in
   a walk of every page (klinear_fill), which the TLBI finds raced. */
static void klinear_drop_remote(HvCpu *target, uint64_t va, uint64_t span, int *wait) {
    uint64_t first = (va & KLINEAR_LOW) >> HV_KLINEAR_BITS, last = ((va & KLINEAR_LOW) + (span ? span - 1 : 0)) >> HV_KLINEAR_BITS;
    uint64_t n = last - first >= HV_KLINEAR_SLOTS ? HV_KLINEAR_SLOTS : last - first + 1; /* the slots those name: each once */
    for (uint64_t i = 0; i < n; i++) {
        uint32_t s = (uint32_t)(first + i) & (HV_KLINEAR_SLOTS - 1);
        uint64_t have = __atomic_load_n(&target->klinear[s].tag, __ATOMIC_RELAXED);
        if (!hv_klinear_live(have)) continue;
        uint64_t c = ((have + HV_TLB_ADJ) & KLINEAR_LOW) >> HV_KLINEAR_BITS;
        if (c < first || c > last) continue;
        drop_tag(target->pc_state, &target->klinear[s].tag, have, hv_klinear_empty(s), wait);
        if (target->m) target->m->stats.klinear[3]++;
    }
}

/* HV_KSITES: may target have copies of its kernel entries? Once the knob is off no code fills them, but what was filled before stays
   until the CPU drops it; the knob may come back on before. */
static int ksites_on(const HvCpu *target) { return target->m->ksites || __atomic_load_n(&target->ksites_used, __ATOMIC_RELAXED); }

/* target's entries in slot idx for pages that lie in the span from va (by the low 56 bits). Returns whether one was for execution. */
static int drop_remote_slot(HvCpu *target, uint32_t idx, uint64_t va, uint64_t span, int *wait) {
    HvPerCpu *p = target->pc_state;
    const uint64_t low = 0x00ffffffffffc000ull;
    int fetched = 0;
    for (int t = 0; t < 3; t++) {
        uint32_t code = hv_tlb_code(idx, t);
        uint64_t *tag[3] = {&target->tlb_r[code].tag, &target->tlb_w[code].tag, &target->tlb_x[code]};
        for (int k = 0; k < 3; k++) {
            uint64_t have = __atomic_load_n(tag[k], __ATOMIC_RELAXED);
            uint64_t empty = k < 2 ? hv_tlb_empty(code) : HV_TLB_INVALID;
            if (have == empty) continue;
            uint64_t page = k < 2 ? have + HV_TLB_ADJ : hv_exec_key(have, __atomic_load_n(&target->tlb_r[code].addend, __ATOMIC_RELAXED));
            if ((((page & low) - (va & low)) & 0x00ffffffffffffffull) >= span) continue;
            drop_tag(p, tag[k], have, empty, wait);
            if (k < 2 && !t) *wait |= HV_DROP_SITES;
            else if (k < 2 && (page >> 55 & 1) && ksites_on(target)) *wait |= HV_DROP_KSITES; /* only kernel pages are copied there */
            fetched |= k == 2;
        }
    }
    return fetched;
}

/* After the drops and a full fence. */
static int others_open(HvPerCpu *p, int wait) { return __atomic_load_n(&p->drops_open, __ATOMIC_SEQ_CST) > (wait & HV_DROP_OPEN ? 1u : 0u); }

static void drop_others(HvCpu *target, uint64_t va, uint64_t span, int *wait) {
    HvPerCpu *p = target->pc_state;
    int ks = ksites_on(target) ? HV_DROP_KSITES : 0;
    if (others_open(p, *wait)) *wait |= HV_DROP_WAIT | HV_DROP_SITES | ks;
    if (__atomic_load_n(&target->sites_loose, __ATOMIC_ACQUIRE) & hv_site_bits(va, span)) *wait |= HV_DROP_WAIT | HV_DROP_SITES;
    if ((va >> 55 & 1) && __atomic_load_n(&target->ksites_loose, __ATOMIC_ACQUIRE) & hv_site_bits(va, span)) *wait |= HV_DROP_WAIT | HV_DROP_KSITES;
    for (int k = 0; k < WALK_LOG; k++) {
        uint64_t pg = __atomic_load_n(&p->walk_page[k], __ATOMIC_RELAXED);
        if (pg != HV_WALK_ANY && ((pg - (va & WALK_PAGE_BITS)) & 0x00ffffffffffffffull) < span) *wait |= HV_DROP_WAIT;
    }
}

/* The TLBI that *wait is about is over for target (it was waited for, if it had to be). */
void hv_tlbi_drop_over(HvCpu *target, int wait) {
    if (wait & HV_DROP_OPEN) __atomic_sub_fetch(&target->pc_state->drops_open, 1, __ATOMIC_SEQ_CST);
}

/* May target be running code from va's page, or be about to (its cached targets and return predictions there are gone)?
   had: it had such targets. Then it must be seen to leave its block, as for an entry; and only then are the predictions gone
   for good, since a call from the page until then makes another one back into it (HV_DROP_RET). */
static int may_run(HvCpu *target, uint64_t va, int asid, int had) {
    int ran = ran_page(target->pc_state, va);
    if ((va >> 55) & 1) return ran;
    int now = current_asid(target);
    return (ran || had) && (asid < 0 || now < 0 || asid == now);
}

int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid, int *wait) {
    HvPerCpu *p = target->pc_state;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    /* mid-walk: it may be about to fill from the old table, unless the walk is of another page (and not a switch's) */
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, 1)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if (c1 & 1) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; } /* caching a block it may have looked up through the old mapping */
    if (!((va >> 55) & 1)) stash_drop_va(p, va, asid);
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    /* fetched: the target may be running code from the page: it must leave and look again */
    int fetched = drop_remote_slot(target, idx, va, 1ull << HV_TLB_PAGE_BITS, wait);
    klinear_drop_remote(target, va, 1ull << HV_TLB_PAGE_BITS, wait);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (*wait & HV_DROP_OPEN) { /* the stack's page is a copy of an entry (hv_stack_drop) */
        hv_stack_drop(target);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    drop_others(target, va, 1ull << HV_TLB_PAGE_BITS, wait);
    /* Its cached branch targets in the page too: a cache fill checks the TLB
       entry first (hv_ijc_fill_checked), so one after this sees it gone, and one
       during it changed ijc_seq. */
    int had = ijc_drop_va(target, va, asid, wait);
    if (!had) return -1; /* only target can do it: no use trying again */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (may_run(target, va, asid, had == 2) || others_open(p, *wait)) *wait |= HV_DROP_WAIT | HV_DROP_RET, fetched = 1;
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, 1) && /* no fill of it in between */
             __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST) == c1;
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

/* hv_tlbi_drop_remote_va for npages pages from va at once (big range TLBIs, HV_RANGE_DROP): one pass over the
   stashes instead of one per page, then each page's TLB slots and cached branch targets, all inside one
   walk_seq/ijc_seq window. Same answers: 1 done, 0 raced (try again), -1 only the target can do it. */
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid);

int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid, int *wait) {
    HvPerCpu *p = target->pc_state;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, npages)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if (c1 & 1) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; }
    if (!((va >> 55) & 1)) stash_drop_range(p, va, npages, asid);
    int fetched = 0;
    for (uint64_t i = 0; i < npages && i < HV_TLB_SIZE; i++) /* past HV_TLB_SIZE pages the slots come round again */
        fetched |= drop_remote_slot(target, (uint32_t)((va >> HV_TLB_PAGE_BITS) + i) & (HV_TLB_SIZE - 1), va, npages << HV_TLB_PAGE_BITS, wait);
    klinear_drop_remote(target, va, npages << HV_TLB_PAGE_BITS, wait);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (*wait & HV_DROP_OPEN) { /* the stack's page is a copy of an entry (hv_stack_drop) */
        hv_stack_drop(target);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    drop_others(target, va, npages << HV_TLB_PAGE_BITS, wait);
    uint64_t had[4] = {0}; /* by page, folded */
    for (uint64_t i = 0; i < npages; i++) {
        int r = ijc_drop_va(target, va + (i << HV_TLB_PAGE_BITS), asid, wait);
        if (!r) return -1;
        if (r == 2) had[(i & 255) >> 6] |= 1ull << (i & 63);
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (others_open(p, *wait)) *wait |= HV_DROP_WAIT | HV_DROP_RET, fetched = 1;
    for (uint64_t i = 0; i < npages; i++)
        if (may_run(target, va + (i << HV_TLB_PAGE_BITS), asid, had[(i & 255) >> 6] >> (i & 63) & 1)) *wait |= HV_DROP_WAIT | HV_DROP_RET, fetched = 1;
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, npages) &&
             __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST) == c1;
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail) {
    if (va & 3) {
        hv_raise_sync(cpu, HV_EC_PC_ALIGN, 0, va, va);
        return NULL;
    }
    HvTlbEntry t = hv_tlb_at(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, cpu->el));
    if (t.exec_tag == hv_exec_key(va & ~PAGE_MASK, t.addend)) {
        uint8_t *host = (uint8_t *)(uintptr_t)(va + t.addend);
        for (int i = 0; i < cpu->m->nram; i++) {
            HvRam *r = &cpu->m->ram[i];
            if ((uint64_t)(host - r->host) < r->size) {
                *pa = r->pa + (uint64_t)(host - r->host);
                *avail = (uint32_t)(((1ull << HV_TLB_PAGE_BITS) - (va & PAGE_MASK)) / 4);
                return (const uint32_t *)host;
            }
        }
    }
    HvWalk w;
    cpu->pc_state->hot.fetch_walks++;
    walk_begin(cpu, va);
    hv_mmu_walk(cpu, va, HV_ACC_EXEC, cpu->el, &w);
    if (!w.fsc) tlb_fill(cpu, va, cpu->el, &w);
    walk_end(cpu);
    if (w.fsc) {
        hv_raise_abort(cpu, 1, va, w.fsc, 0, w.s1ptw, va);
        return NULL;
    }
    uint64_t chunk = w.block_size < (1ull << HV_TLB_PAGE_BITS) ? w.block_size : 1ull << HV_TLB_PAGE_BITS;
    uint64_t left = chunk - (va & (chunk - 1));
    const uint32_t *p = hv_phys_ptr(cpu->m, w.pa, 4);
    if (!p) {
        hv_raise_abort(cpu, 1, va, HV_FSC_EXTERNAL, 0, 0, va);
        return NULL;
    }
    HvRam *ram = hv_ram_lookup(cpu->m, w.pa);
    uint64_t ram_left = ram->size - (w.pa - ram->pa);
    if (left > ram_left) left = ram_left;
    *pa = w.pa;
    *avail = (uint32_t)(left / 4);
    return p;
}

/* HV_KLINEAR: is the chunk from va (32 MB) mapped linearly onto one RAM region, by valid global entries of 16 KB or more that EL1
   may read with PAN set (so whatever PAN is: EL0 has no access to any of it)? Then *addend is what translated code adds. */
static int klinear_verify(HvCpu *cpu, uint64_t chunk, int64_t *addend, int *paged) {
    WalkCache wc;
    walk_cache_init(&wc);
    uint64_t pa0 = 0;
    for (uint64_t o = 0; o < KLINEAR_SIZE;) {
        HvWalk w;
        walk_cached(cpu, chunk + o, HV_ACC_READ, 1, 1, &w, &wc);
        if (w.fsc || !w.r || w.ng || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 0;
        if (!o) pa0 = w.pa;
        else if (w.pa != pa0 + o) return 0;
        if (w.block_size < KLINEAR_SIZE) *paged = 1;
        o += w.block_size - ((chunk + o) & (w.block_size - 1)); /* to the next entry */
    }
    HvRam *ram = ram_of(cpu->m, pa0);
    if (!ram || pa0 + KLINEAR_SIZE - ram->pa > ram->size) return 0;
    *addend = (int64_t)((uint64_t)(uintptr_t)(ram->host + (pa0 - ram->pa)) - chunk);
    return 1;
}

/* After a refill at EL1 of va, a kernel VA (w: its walk): its chunk, if it is linear and not known to be otherwise. A chunk of small
   pages only once it has had a few refills (it takes 2048 looks). In a walk of every page, so that another CPU's TLBI of any of them
   meanwhile finds it raced (hv_tlbi_drop_remote_va) and is tried again, or left to this CPU. */
static void klinear_fill(HvCpu *cpu, uint64_t va, const HvWalk *w) {
    uint32_t s = hv_klinear_slot(va);
    uint64_t chunk = va & ~(KLINEAR_SIZE - 1);
    if (cpu->klinear[s].tag == chunk - HV_TLB_ADJ || cpu->klinear_no[s] == chunk + 1) return;
    cpu->klinear_used = 1;
    if (w->ng || w->block_size < (1ull << HV_TLB_PAGE_BITS)) {
        cpu->klinear_no[s] = chunk + 1;
        return;
    }
    if (w->block_size < KLINEAR_SIZE) {
        if (cpu->klinear_no[s] != chunk + 2) cpu->klinear_no[s] = chunk + 2, cpu->klinear_seen[s] = 0;
        if (++cpu->klinear_seen[s] < KLINEAR_PATIENCE) return;
    }
    int64_t addend = 0;
    int paged = 0;
    walk_begin(cpu, HV_WALK_ANY);
    int ok = klinear_verify(cpu, chunk, &addend, &paged);
    if (ok) {
        __atomic_store_n(&cpu->klinear[s].tag, hv_klinear_empty(s), __ATOMIC_RELAXED); /* another chunk's, until both halves are this one's */
        cpu->klinear[s].addend = addend;
        __atomic_store_n(&cpu->klinear[s].tag, chunk - HV_TLB_ADJ, __ATOMIC_RELEASE);
        cpu->klinear_no[s] = 0;
    } else {
        cpu->klinear_no[s] = chunk + 1;
    }
    walk_end(cpu);
    cpu->m->stats.klinear[ok ? 0 : 1]++;
    if (paged) cpu->m->stats.klinear[2]++;
}

/* A TLB miss in translated code, before the full helper: walk and fill, and
   say whether the fast path will now succeed (0) or the helper must do the
   access (a fault, device memory, a write to a code page, an unusual spot in
   the page). Called by hv_helper_thunk with the guest's SIMD registers live,
   so nothing here may use them (see read_desc). flags: bit 0 write, bits 2..1
   the TLB table (0 EL0 or unprivileged, 1 EL1, 2 EL1 with PAN), bits 8..3 bytes - 1,
   bit 10 the address must be a multiple of the bytes. */
int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags) {
    int write = flags & 1, table = (flags >> 1) & 3;
    uint32_t bytes = ((flags >> 3) & 63) + 1;
    int el = table ? 1 : 0;
    uint64_t off = va & PAGE_MASK;
    if (off + bytes > PAGE_MASK + 1) return 1; /* crosses into the next page: the helper */
    if ((flags >> 10 & 1) && (off & (bytes - 1))) return 1; /* the fast check refuses it whatever the TLB has: the helper raises the fault */
    /* In the page, but where the fast check cannot pass (it allows HV_TLB_ADJ bytes of every access, so a small one in a
       page's last HV_TLB_ADJ bytes misses): a refill would come straight back here. */
    if (bytes <= HV_TLB_ADJ + 1 && off + HV_TLB_ADJ > PAGE_MASK) return 1;
    cpu->fill_seq++;
    HvWalk w;
    walk_begin(cpu, va);
    hv_mmu_walk(cpu, va, write ? HV_ACC_WRITE : HV_ACC_READ, el, &w);
    if (!w.fsc) tlb_fill(cpu, va, el, &w);
    walk_end(cpu);
    if (w.fsc) return 1;
    if (table && (va >> 55 & 1) && cpu->m->klinear) klinear_fill(cpu, va, &w);
    uint32_t code = hv_tlb_code((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t tag = write ? cpu->tlb_w[code].tag : cpu->tlb_r[code].tag;
    if (cpu->m->stats_interval) cpu->pc_state->hot.refills++;
    return tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == (va & ~(uint64_t)PAGE_MASK) ? 0 : 1;
}

/* HV_NO_COPIES: the check of a group failed at va, its first byte; the range is within a page (hv_group_thunk looked). Refills
   the TLB for it, once: the check again with nothing else filled in between means that whatever took the entry away (it may
   also have been good for a while, which nobody notes) may do so for ever (another CPU's TLBI, a page that is code by now), and
   the block without groups has a way for every access. What refused the refill (a device, a code page, a fault) is remembered in
   the key, for the thunk to see. Both are only hints: that block is right for any group at any time. SIMD registers are the
   guest's, as in hv_tlb_refill. */
int hv_group_refill(HvCpu *cpu, uint64_t va, const uint32_t *info) {
    __typeof__(cpu->group_try[0]) *t = &cpu->group_try[((uintptr_t)info >> 4) & (HV_GROUP_TRIES - 1)];
    uint64_t key = ((uint64_t)(uintptr_t)info ^ va >> HV_TLB_PAGE_BITS) & ~(1ull << 63);
    if (t->key == key && t->seq == cpu->fill_seq) {
        cpu->group_stat[1]++;
        t->key = 0; /* the next failure is a new one */
        return 1;
    }
    t->key = key;
    int no = hv_tlb_refill(cpu, va, info[3] >> 8 & 0x7ff);
    t->seq = cpu->fill_seq;
    if (no) t->key |= 1ull << 63;
    cpu->group_stat[no ? 2 : 0]++;
    return no;
}

/* HvPerCpu.fill_seen's slot of a key (page ^ salt ^ 1). */
static inline uint32_t fill_seen_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 58);
}
_Static_assert(HV_FILL_SEEN == 64, "fill_seen_slot gives 6 bits");

/* Is a user hint slot's key (page ^ salt | 1) of an id no ASID has now? Then no lookup can match its targets, nothing of
   them needs dropping, and the slot can be another page's. A reset of the user half empties the hints, and with
   HV_VMALL_KEEP there are few: without this they would fill with ~0, and every drop of a page would look at all of it.
   (User code VAs have nothing in bits 63..48, as everywhere hints are keyed; the kernel's hints all have the generation
   now, as a new one empties them.) */
static int hint_dead(const HvCpu *cpu, uint64_t key, int kernel) {
    uint32_t c = (uint32_t)(key >> 48);
    if (kernel || key == ~0ull || !c) return 0;
    return cpu->asid_cid[cpu->cid_asid[c]] != c;
}

/* The lines a fill of va will touch, asked for early so that their misses overlap each other and the block lookup
   instead of coming one after the other: the page's hint, and, unless fill_seen says the page's bookkeeping is done,
   its slot in the (id, page) set and its word of the keyed filter (all tables of 128 KB to 2 MB a CPU, mostly not in
   the cache by the time a fill comes back to a page); --stats: the shared-region shadow. Hints only: nothing changes. */
static inline __attribute__((always_inline)) void fill_prefetch(HvCpu *cpu, HvPerCpu *p, uint64_t va, int kernel) {
    uint64_t salt = hv_ijc_salt_of(cpu, va, kernel), page = va & ~(uint64_t)PAGE_MASK, fkey = page ^ salt ^ 1;
    __builtin_prefetch(&p->ijc_hint[kernel][hint_slot((page ^ salt) | 1)], 1, 3);
    if (p->fill_seen[kernel][fill_seen_slot(fkey)].key != fkey && p->ucode) {
        uint32_t i = ucode_slot(ucode_key(kernel ? 0 : (uint32_t)(salt >> 48), va)), k = hv_ijc_key(va, salt);
        __builtin_prefetch(&p->ucode[i], 0, 3);
        __builtin_prefetch(&p->ucode_host[i], 0, 3);
        __builtin_prefetch(&p->ijc_keyed[k >> 6], 1, 3);
    }
    if (!kernel && cpu->m && cpu->m->stats_interval && va - 0x180000000ull < 0x100000000ull)
        __builtin_prefetch(&p->gshadow[(va >> 2) * 0x9e3779b97f4a7c15ull >> 50], 1, 3);
}

/* The front cache's slot for a block at va under flags (the dispatcher's lookup and ijc_resolve use the same). */
static inline uint32_t jc_slot(uint64_t va, uint32_t flags) {
    return (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
}

/* The dispatcher, as soon as it knows the PC and the CPU's state: what its lookup and the fill after it will touch.
   The branch-cache set above all: for an entry that was no lookup miss (an exception, a return, a kick) it is in a
   64 MB table and nowhere near the cache, and the dispatcher reads it for every block it enters. */
void hv_ijc_prefetch(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    int kernel = flags & HV_BLOCK_EL1;
    if (!p || !m || (int)((va >> 55) & 1) != kernel) return;
    if (hv_anyva(m, va, flags)) flags |= HV_BLOCK_ANYVA;
    __builtin_prefetch(&p->jc[jc_slot(va, flags)], 0, 3);
    uint64_t tag = va ^ hv_ijc_salt_of(cpu, va, kernel);
    __builtin_prefetch(p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2, 1, 3);
    fill_prefetch(cpu, p, va, kernel);
}

/* Put block b in this CPU's indirect-branch cache under its VA (b->va must be in
   the half its flags say: kernel blocks, kernel VAs). */
/* global_ok: HV_IJC_GLOBAL, b's page is known to be global (ijc_global_check), if its VA is looked up under the shared salt;
   else it is not cached there. */
/* Inlined into each of its callers: the light path (ijc_resolve) runs it with nothing called in between. */
static inline __attribute__((always_inline)) void ijc_fill(HvCpu *cpu, HvBlock *b, int global_ok) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    int kernel = b->flags & HV_BLOCK_EL1;
    uint64_t page = b->va & ~(uint64_t)PAGE_MASK;
    uint64_t host = b->ram ? (uint64_t)(uintptr_t)(b->ram->host + ((b->pa & ~(uint64_t)PAGE_MASK) - b->ram->pa)) : 1; /* tests: no RAM */
    uint64_t salt = hv_ijc_salt_of(cpu, b->va, kernel);
    if (!kernel && !global_ok && is_gsalt(cpu, salt)) return;
    /* The filters are per page, and the next fill is mostly in the same one. They come first: they may start a half over
       (a new salt), or drop the page's targets of another mapping. */
    int adopt = hv_knob[HV_K_VMALLKEEP] >= 3 && (int)((b->va >> 55) & 1) == kernel;
    /* Done already for this page, salt and host since the filters were last emptied (fill_seen): the same work again
       would change nothing. With HV_VMALL_KEEP=3, 4 a change of page from the last fill also means bringing the page's
       targets back (adopt_page), so there only the last fill counts, as it always did. */
    uint64_t fkey = page ^ salt ^ 1;
    int fresh = adopt ? pcs->last_fill[kernel] != fkey || pcs->last_host[kernel] != host
                      : pcs->fill_seen[kernel][fill_seen_slot(fkey)].key != fkey || pcs->fill_seen[kernel][fill_seen_slot(fkey)].host != host;
    if (m && m->stats_interval) pcs->hot.fill_page[fresh]++;
    if (fresh) {
        pcs->last_slot[kernel] = hv_ucode_add(cpu, b->va, host);
        salt = hv_ijc_salt_of(cpu, b->va, kernel); /* new ids if it started a half over */
        if (!kernel && !global_ok && is_gsalt(cpu, salt)) return;
        uint32_t k = hv_ijc_key(b->va, salt);
        if (!(pcs->ijc_keyed[k >> 6] >> (k & 63) & 1)) {
            if (++pcs->ijc_keyed_count > (1u << 17)) { /* an eighth full: start the cache and the filter over */
                m->stats.reset_why[6]++;
                hv_ijc_reset(cpu, 0);
                hv_ijc_reset(cpu, 1);
                memset(pcs->ijc_keyed, 0, sizeof pcs->ijc_keyed);
                pcs->ijc_keyed_count = 1;
                pcs->last_slot[kernel] = hv_ucode_add(cpu, b->va, host);
                salt = hv_ijc_salt_of(cpu, b->va, kernel);
                if (!kernel && !global_ok && is_gsalt(cpu, salt)) return;
                k = hv_ijc_key(b->va, salt);
            }
            pcs->ijc_keyed[k >> 6] |= 1ull << (k & 63);
        }
        if (!kernel) {
            uint32_t h = (uint32_t)(b->va >> HV_TLB_PAGE_BITS) & 0xffff;
            pcs->ijc_pages[0][h >> 6] |= 1ull << (h & 63);
            uint32_t ch = (uint32_t)(b->va >> 25) & 255, cid = (uint32_t)(salt >> 48); /* the id after any reset above */
            pcs->cid_chunks[cid][ch >> 6] |= 1ull << (ch & 63);
        }
        fkey = page ^ salt ^ 1; /* the salt after any reset above */
        pcs->last_fill[kernel] = fkey;
        pcs->last_host[kernel] = host;
        pcs->fill_seen[kernel][fill_seen_slot(fkey)].key = fkey, pcs->fill_seen[kernel][fill_seen_slot(fkey)].host = host;
        if (adopt && !pcs->adopting && (kernel || !is_gsalt(cpu, salt))) pcs->adopt_page = page | 1 | (uint64_t)kernel << 1; /* bring back its others after this one */
    }
    if (adopt && !kernel && is_gsalt(cpu, salt)) adopt = 0; /* HV_IJC_GLOBAL's shared id: no process's to bring back */
    if (adopt) { /* the page's targets, for a new id or generation to bring back */
        int32_t i = pcs->last_slot[kernel];
        uint32_t cid = kernel ? 0 : (uint32_t)(salt >> 48);
        if (i >= 0 && pcs->ucode[i] == ucode_key(cid, b->va)) {
            uint16_t v = (uint16_t)(((b->va >> 2 & 0xfff) << 3 | (b->flags & (HV_IJC_TABLES - 1)) >> 1) + 1), *o = pcs->ucode_offs[i];
            int k = 0;
            while (k < 8 && o[k] && o[k] != v) k++;
            if (k == 8) k = (int)((b->va >> 2) & 7); /* full: in place of one */
            o[k] = v;
        }
    }
    {   /* the page's hint: which piece has a target now */
        uint64_t key = (page ^ salt) | 1, bit = 1ull << ((b->va >> 8) & 63);
        __typeof__(pcs->ijc_hint[0][0]) *h = &pcs->ijc_hint[kernel][hint_slot(key)];
        if (h->key == key) {
            if (!(h->bits & bit)) h->bits |= bit; /* no store when it is there: the line stays clean */
        }
        else if (!h->key || (hv_knob[HV_K_VMALLKEEP] && hint_dead(cpu, h->key, kernel))) h->bits = bit, __atomic_store_n(&h->key, key, __ATOMIC_RELEASE);
        else if (h->key != ~0ull) h->bits = ~0ull, __atomic_store_n(&h->key, ~0ull, __ATOMIC_RELEASE);
    }
    if (m && m->stats_interval && !kernel) {
        gshadow_note(cpu, b->va);
        if (is_gsalt(cpu, salt)) pcs->hot.gfill[pcs->gfill_light ? 0 : 1]++;
    }
    uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    uint64_t tag = b->va ^ salt;
    uint64_t *ent = t + (size_t)hv_ijc_index(tag) * 2;
    if (ent[0] != tag && ent[0]) ent[2] = ent[0], ent[3] = ent[1]; /* way 0's goes to way 1 (over this one's, if there) */
    ent[0] = tag;
    ent[1] = (uint64_t)(uintptr_t)b->code;
    pcs->ijc_tables_used |= 1u << (b->flags & (HV_IJC_TABLES - 1));
    if (kernel && !((b->va >> 55) & 1)) pcs->ijc_low = 1;
}

void hv_ijc_fill(HvCpu *cpu, HvBlock *b) {
    ijc_fill(cpu, b, 0);
}

/* HV_IJC_GLOBAL: is b, if looked up under the shared salt, in a global page? Walked for (but just after a walk of the
   page: ijc_resolve's). Not global: its piece is turned off, so b goes under the process's own salt. Before the fill's
   ijc_seq: a TLBI that changes the mapping meanwhile drops the TLB entry, and hv_tlb_maps_block then says no. */
static int ijc_global_check(HvCpu *cpu, const HvBlock *b) {
    HvPerCpu *p = cpu->pc_state;
    if ((b->flags & HV_BLOCK_EL1) || !is_gsalt(cpu, hv_ijc_salt_of(cpu, b->va, 0))) return 0;
    uint64_t page = b->va & ~(uint64_t)PAGE_MASK, pa = b->pa & ~(uint64_t)PAGE_MASK;
    int global;
    if (p->gwalk_va == (page | 1)) {
        global = p->gwalk_pa == (pa | 1);
    } else {
        HvWalk w;
        hv_mmu_walk(cpu, b->va, HV_ACC_EXEC, 0, &w);
        if (cpu->m->stats_interval) p->hot.gfill[3]++;
        global = !w.fsc && !w.ng && (w.pa & ~(uint64_t)PAGE_MASK) == pa;
    }
    if (global) return 1;
    if (cpu->m->stats_interval) p->hot.gfill[2]++;
    cpu->ijc_gbad |= 1u << (((b->va >> HV_IJC_RSALT_SHIFT) & (HV_IJC_RSALTS - 1)) - HV_IJC_GLO);
    ijc_salts_sync(cpu);
    return 0;
}

/* An indirect-branch cache miss in translated code, before the dispatcher: if
   the target's block already exists (found through this CPU's TLB and the
   block hash), cache it and return its code for the thunk to jump to; else 0
   and the dispatcher does it. Called by hv_ijc_thunk with the guest's SIMD
   registers live (see read_desc), so nothing that could reach libc runs: a
   fill that would reset the cache's filters goes to the dispatcher instead.
   flags: the block flags the branch was translated under (the target's too). */
/* Does this CPU's TLB (the table for flags) map b's page where b came from? */
int hv_tlb_maps_block(HvCpu *cpu, const HvBlock *b) {
    int table = !(b->flags & HV_BLOCK_EL1) ? 0 : (b->flags & HV_BLOCK_PAN) ? 2 : 1;
    uint32_t code = hv_tlb_code((b->va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t page_va = b->va & ~(uint64_t)PAGE_MASK, page_pa = b->pa & ~(uint64_t)PAGE_MASK;
    int64_t addend = cpu->tlb_r[code].addend;
    return __atomic_load_n(&cpu->tlb_x[code], __ATOMIC_RELAXED) == hv_exec_key(page_va, addend) &&
           (uint64_t)addend == (uint64_t)(uintptr_t)(b->ram->host + (page_pa - b->ram->pa)) - page_va;
}

/* The dispatcher caching a block it found for va: only while the TLB still
   says va is there, inside ijc_seq, so another CPU's TLBI can drop this CPU's
   cached targets itself (hv_tlbi_drop_remote_va). */
/* Note on b's physical page the VA page it is cached under (the page's code changing then drops just those targets,
   hv_invalidate_code), then check b is still current. Both read-modify-writes and the load are sequentially
   consistent, against the generation bump and the note's exchange there: either the change sees this note, or this
   sees the new generation and caches nothing. */
static int ijc_note_page(const HvBlock *b) {
    HvRam *r = b->ram;
    if (!r || !r->ijc_va) return 1;
    uint64_t pg = (b->pa - r->pa) >> HV_TLB_PAGE_BITS, v = (b->va & ~(uint64_t)PAGE_MASK) | 2;
    uint64_t *slot = &r->ijc_va[pg];
    uint64_t old = __atomic_load_n(slot, __ATOMIC_RELAXED);
    /* Noted already (v, or ~0): what this read saw is what the next change's exchange sees first, so that change
       drops this target too (its request reaches this CPU after the fill). Else noted here, in the order. */
    while (old != v && old != ~0ull)
        if (__atomic_compare_exchange_n(slot, &old, old ? ~0ull : v, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
    return __atomic_load_n(&r->page_gen[pg], __ATOMIC_SEQ_CST) == b->gen;
}

void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v) {
    ret_new(cpu, 0);
    ret_new(cpu, 1);
    if (v == 1 || !cpu->pc_state) return;
    uint64_t page = v & ~(uint64_t)PAGE_MASK;
    int kernel = (page >> 55) & 1;
    if (kernel) {
        ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], 1);
        return;
    }
    if (cpu->ijc_gcid && ucode_has(cpu->pc_state, cpu->ijc_gcid, page)) { /* HV_IJC_GLOBAL: the shared id's */
        if (cpu->m && cpu->m->stats_interval) cpu->pc_state->hot.gdrop[1]++;
        ijc_clear_page(cpu, page, 0, (uint64_t)cpu->ijc_gcid << 48, 1);
    }
    if (current_asid(cpu) < 0) {
        ijc_clear_page(cpu, page, 0, cpu->ijc_salt[0], 1);
        return;
    }
    if (hv_knob[HV_K_PAGEIDS]) {
        ijc_clear_page_ids(cpu, page);
        return;
    }
    if (cpu->nasid_log > HV_ASID_LOG) { /* the ids given out are not all known: start the user half over */
        hv_ijc_reset(cpu, 0);
        return;
    }
    /* Every live process id that cached a target in the page (the (id, page) set says which). */
    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
        uint32_t cid = cpu->asid_cid[cpu->asid_log[k]];
        if (cid && ucode_has(cpu->pc_state, cid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, 1);
    }
}

static inline __attribute__((always_inline)) int fill_checked(HvCpu *cpu, HvBlock *b) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) {
        hv_ijc_fill(cpu, b);
        return 1;
    }
    if (!ijc_note_page(b)) return 0;
    int global_ok = ijc_global_check(cpu, b);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_SEQ_CST);
    int ok = hv_tlb_maps_block(cpu, b);
    if (ok) ijc_fill(cpu, b, global_ok);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_RELEASE);
    return ok;
}

int hv_ijc_fill_checked(HvCpu *cpu, HvBlock *b) {
    return fill_checked(cpu, b);
}

static void ijc_adopt(HvCpu *cpu);

/* The dispatcher's fill of the block it enters (hv_ijc_fill_at otherwise). It enters one every time, often one that is
   cached already (it came back after an exception, a return or a kick). In way 0 under this salt, for this code: filling
   it again would write the same entry and find every filter, hint and note as it is (they go only with the entry, or
   after it: see ijc_note_page), so nothing is done. Not with HV_VMALL_KEEP=3, 4, where a fill may also bring a page's
   targets back, nor under HV_IJC_GLOBAL's shared salt, whose fill looks at the page again. */
int hv_ijc_fill_entered(HvCpu *cpu, HvBlock *b, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (p && hv_knob[HV_K_VMALLKEEP] < 3) {
        int kernel = b->flags & HV_BLOCK_EL1;
        uint64_t salt = hv_ijc_salt_of(cpu, va, kernel), tag = va ^ salt;
        const uint64_t *ent = p->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
        const uint32_t *code = b->flags & HV_BLOCK_ANYVA ? b->code - HV_ANYVA_ENTRY : b->code;
        if (ent[0] == tag && ent[1] == (uint64_t)(uintptr_t)code && (kernel || !is_gsalt(cpu, salt)) && (int)((va >> 55) & 1) == kernel) {
            if (cpu->m && cpu->m->stats_interval) p->hot.fill_page[2]++;
            return 1;
        }
    }
    return hv_ijc_fill_at(cpu, b, va);
}

static inline __attribute__((always_inline)) int fill_at(HvCpu *cpu, HvBlock *b, uint64_t va) {
    int ok;
    if (!(b->flags & HV_BLOCK_ANYVA)) ok = fill_checked(cpu, b);
    else {
        HvBlock at; /* what the fill reads of it (field by field: no memcpy here) */
        at.va = va, at.pa = b->pa, at.flags = b->flags, at.gen = b->gen, at.ram = b->ram, at.pg = b->pg, at.code = b->code - HV_ANYVA_ENTRY;
        ok = fill_checked(cpu, &at);
    }
    if (cpu->pc_state && cpu->pc_state->adopt_page && !cpu->pc_state->adopting) ijc_adopt(cpu);
    return ok;
}

int hv_ijc_fill_at(HvCpu *cpu, HvBlock *b, uint64_t va) {
    return fill_at(cpu, b, va);
}

static void *ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags);

void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags) {
    return ijc_resolve(cpu, va, flags);
}

static void *ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    uint32_t site = flags & HV_IJC_SITE_MASK; /* --stats: which kind of branch missed (the thunks and translated code say) */
    flags &= ~HV_IJC_SITE_MASK;
    int kernel = flags & HV_BLOCK_EL1;
    uint64_t gwalk_va = 0, gwalk_pa = 0;
    flags &= ~HV_BLOCK_ANYVA; /* the branch's block; the target's own kind: */
    if (hv_anyva(m, va, flags)) flags |= HV_BLOCK_ANYVA;
    uint64_t key = flags & HV_BLOCK_ANYVA ? va & HV_PAGE_OFF : va;
#define FAIL(k) do { if (m->stats_interval && !pcs->adopting) cpu->pc_state->hot.light_fail[k]++; return 0; } while (0)
    if (!m->chain || va == m->stop_pc || va == m->stop_pc2 || (int)((va >> 55) & 1) != kernel || (va & 3)) FAIL(0);
    if (pcs->ijc_keyed_count >= (1u << 17) || pcs->ucode_count + 1 >= (1u << HV_UCODE_BITS) / 2) FAIL(1);
    /* What the lookup and the fill will touch, all at once (see fill_prefetch): the front cache's slot first. */
    uint32_t j = jc_slot(va, flags);
    __builtin_prefetch(&pcs->jc[j], 0, 3);
    fill_prefetch(cpu, pcs, va, kernel);
    int table = !kernel ? 0 : (flags & HV_BLOCK_PAN) ? 2 : 1;
    uint32_t code = hv_tlb_code((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    if (cpu->tlb_x[code] != hv_exec_key(va & ~(uint64_t)PAGE_MASK, cpu->tlb_r[code].addend)) {
        /* Not in the TLB (a process switch, or another page took the slot):
           walk for it here, as hv_tlb_refill does for data. A fault is for the
           dispatcher to take. */
        HvWalk w;
        walk_begin(cpu, va);
        hv_mmu_walk(cpu, va, HV_ACC_EXEC, kernel ? 1 : 0, &w);
        if (!w.fsc) tlb_fill(cpu, va, kernel ? 1 : 0, &w);
        walk_end(cpu);
        if (w.fsc || cpu->tlb_x[code] != hv_exec_key(va & ~(uint64_t)PAGE_MASK, cpu->tlb_r[code].addend)) FAIL(2);
        if (m->stats_interval) cpu->pc_state->hot.light_walks++;
        if (!kernel) gwalk_va = (va & ~(uint64_t)PAGE_MASK) | 1, gwalk_pa = w.ng ? 0 : (w.pa & ~(uint64_t)PAGE_MASK) | 1; /* for ijc_global_check */
    }
    const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)cpu->tlb_r[code].addend);
    HvRam *ram = NULL;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) ram = &m->ram[i];
    if (!ram) return 0;
    uint64_t pa = ram->pa + (uint64_t)(host - ram->host);
    if (ram->ijc_va) __builtin_prefetch(&ram->ijc_va[(pa - ram->pa) >> HV_TLB_PAGE_BITS], 0, 3); /* ijc_note_page's */
    uint32_t gen = __atomic_load_n(&ram->page_gen[(pa - ram->pa) >> HV_TLB_PAGE_BITS], __ATOMIC_ACQUIRE);
    /* This CPU's small cache in front of the block hash first (as the dispatcher's lookup). */
    HvBlock *b = pcs->jc[j].va == va ? pcs->jc[j].b : NULL;
    if (!(b && b->pa == pa && b->flags == flags && b->gen == gen)) {
        b = hv_block_find(m, hv_block_hash(key, pa, flags), key, pa, flags, gen);
        if (!b) FAIL(3);
#undef FAIL
        pcs->jc[j].va = va, pcs->jc[j].b = b;
    }
    if (m->stats_interval && !pcs->adopting) { /* what the fill replaces, as the dispatcher counts it */
        uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
        uint64_t tag = va ^ hv_ijc_salt_of(cpu, va, kernel);
        uint64_t old = t[(size_t)hv_ijc_index(tag) * 2];
        int k = !old ? 0 : (old >> 48) != (tag >> 48) ? 1 : 2;
        if (k == 1) {
            uint32_t c = (uint32_t)(old >> 48);
            if (!(kernel ? (c ^ 0xffff) == cpu->kernel_gen : cid_live(cpu, c))) k = 3;
        }
        cpu->pc_state->hot.light_kind[k]++;
        cpu->pc_state->hot.ijc_light++;
        if (site) cpu->pc_state->hot.light_site[site == HV_IJC_SITE_RET ? 0 : site == HV_IJC_SITE_BR ? 1 : 2]++;
        if (!kernel) cpu->pc_state->hot.light_region[(va - 0x180000000ull) < 0x100000000ull ? 0 : 1]++;
    }
    /* Cached only while the TLB still maps it, inside ijc_seq (see hv_ijc_fill_checked). */
    pcs->gfill_light = 1, pcs->gwalk_va = gwalk_va, pcs->gwalk_pa = gwalk_pa;
    int filled = fill_at(cpu, b, va);
    pcs->gfill_light = 0, pcs->gwalk_va = 0;
    if (!filled) return 0;
    cpu->page_va = va & ~HV_PAGE_OFF; /* it runs next, entered at its code */
    return b->code;
}

/* A fill just entered a page (adopt_page) under a user id or kernel generation that has not had the page's targets of before
   brought back: the same page's under the id before it (cid_prev; the kernel's are all under id 0), as many as were noted.
   Each goes the way a miss does (ijc_resolve): the TLB, walked for if need be, must map its block's page, and the block be of
   the code there now. So nothing that a miss would not cache is cached, and the targets come back for one miss a page. */
static void ijc_adopt(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    uint64_t page = p->adopt_page & ~(uint64_t)3;
    int kernel = (int)(p->adopt_page >> 1 & 1);
    p->adopt_page = 0;
    uint32_t from, stamp;
    if (kernel) from = 0, stamp = cpu->kernel_gen;
    else {
        stamp = (uint32_t)(cpu->ijc_salt[0] >> 48);
        from = stamp ? p->cid_prev[stamp] : 0;
        if (!from) return;
    }
    int i = ucode_find(p, from, page);
    if (i < 0 || p->ucode_adopt[i] == stamp) return;
    p->ucode_adopt[i] = stamp;
    uint16_t offs[8];
    for (int k = 0; k < 8; k++) offs[k] = p->ucode_offs[i][k];
    uint64_t page_va = cpu->page_va, salt = cpu->ijc_salt[kernel];
    uint32_t tries = 0, fills = 0;
    p->adopting = 1;
    for (int k = 0; k < 8; k++) {
        if (!offs[k]) continue;
        uint32_t v = offs[k] - 1u, flags = (v & 7) << 1 | (uint32_t)kernel;
        uint64_t va = page | (uint64_t)(v >> 3) << 2, tag = va ^ salt;
        const uint64_t *ent = p->ijc + (size_t)flags * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
        if (ent[0] == tag || ent[2] == tag) continue; /* there already (the fill that led here) */
        tries++;
        if (ijc_resolve(cpu, va, flags)) fills++;
        if (cpu->ijc_salt[kernel] != salt) break; /* a fill started the half over */
    }
    p->adopting = 0;
    cpu->page_va = page_va;
    if (cpu->m->stats_interval) cpu->m->stats.adopt_pages++, cpu->m->stats.adopt_tries += tries, cpu->m->stats.adopt_fills += fills;
}

/* ---- user TLB entries kept across process switches (HvTlbStash) ---- */

/* Forget the stashed entries of address space asid (-1: all). Other CPUs call
   this on the target's stashes too, between reading and rechecking its
   walk_seq: saves and restores run inside walk_begin/walk_end, so a TLBI that
   races one of them falls back to waiting for the target. */
static void stash_drop(HvPerCpu *p, int asid) {
    if (asid < 0) { /* every one at once: they are compared with this too */
        __atomic_add_fetch(&p->stash_all_gen, 1, __ATOMIC_SEQ_CST);
        return;
    }
    for (int i = 0; i < HV_STASHES; i++) {
        uint64_t t = __atomic_load_n(&p->stash[i].ttbr0, __ATOMIC_SEQ_CST);
        if (t && (int)(t >> 48) == asid) __atomic_add_fetch(&p->stash[i].gen, 1, __ATOMIC_SEQ_CST);
    }
}

/* Forget the stashed entries for va's page in address space asid (-1: all). Other CPUs do this to
   the target's stashes too, under the same walk_seq check as stash_drop; they only ever write tags
   (never an addend), so a restore racing it reads each entry whole or with a tag gone. */
static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid) {
    if (asid >= 0 && page_global(p, va, 1)) asid = -1;
    if (asid < 0 && hv_knob[HV_K_REVAL]) { /* every address space: walked again when brought back, not searched now */
        stash_drop(p, -1);
        return;
    }
    uint64_t pg = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK; /* tagged addresses: by the low 56 bits */
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_SEQ_CST);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        for (uint32_t k = 0; k < n; k++) {
            HvTlbEntry *e = &s->ent[k];
            uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                     xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
            if ((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) != pg) continue;
            __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        }
    }
}

/* stash_drop_va for npages pages from va, in one pass. */
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid) {
    if (asid < 0 && hv_knob[HV_K_REVAL]) { /* every address space: walked again when brought back, not searched now */
        stash_drop(p, -1);
        return;
    }
    uint64_t lo = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK, span = npages << HV_TLB_PAGE_BITS;
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_SEQ_CST);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        for (uint32_t k = 0; k < n; k++) {
            HvTlbEntry *e = &s->ent[k];
            uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                     xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
            if ((((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) - lo) & 0x00ffffffffffffffull) >= span) continue;
            __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        }
    }
}

void hv_tlb_stash_drop(HvCpu *cpu, int asid) {
    if (cpu->pc_state) stash_drop(cpu->pc_state, asid);
}

void hv_tlb_stash_drop_global(HvCpu *cpu, uint64_t va, uint64_t len) {
    uint64_t npages = ((va + len - 1) >> HV_TLB_PAGE_BITS) - (va >> HV_TLB_PAGE_BITS) + 1;
    if (cpu->pc_state && page_global(cpu->pc_state, va, npages)) stash_drop_range(cpu->pc_state, va, npages, -1);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host) {
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* HV_SWITCH_FLUSH=2 (checking): every entry this CPU holds, in its TLB and in the stashes it would bring back, walked again
   in its own address space. Returns how many no longer match the page tables (a walk fault, or another page), so that
   a whole-TLB flush that is left out would have dropped something the guest expects gone. A cleared access flag alone
   is counted apart (stats) and not as out of date: xnu ages pages with its own TLBIs. */
int hv_tlb_check_all(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    uint64_t ttbr0 = cpu->ttbr0_el1;
    int bad = 0;
    static int told;
    for (int pass = -1; pass < (p ? HV_STASHES : 0); pass++) {
        /* The stash passes walk with cpu->ttbr0_el1 set to the stash's: inside a walk of any page, so another CPU's
           TLBI meanwhile (which reads it for the running ASID, ijc_drop_va) counts as raced and is left to this CPU. */
        if (pass == 0) walk_begin(cpu, HV_WALK_ANY);
        uint32_t n = 3 * HV_TLB_SIZE;
        const HvTlbStash *s = NULL;
        if (pass >= 0) {
            s = &p->stash[pass];
            uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_ACQUIRE);
            if (!t || __atomic_load_n(&s->gen, __ATOMIC_ACQUIRE) != s->saved_gen || __atomic_load_n(&p->stash_all_gen, __ATOMIC_ACQUIRE) != s->saved_all_gen)
                continue; /* would not be brought back as it is */
            n = s->n > HV_STASH_CAP ? HV_STASH_CAP : s->n;
            cpu->ttbr0_el1 = t;
        }
        for (uint32_t k = 0; k < n; k++) {
            HvTlbEntry live;
            const HvTlbEntry *e;
            int table;
            if (!s) table = (int)(k >> HV_TLB_BITS), live = hv_tlb_get(cpu, k), e = &live;
            else table = s->slot[k] >> HV_TLB_BITS, e = &s->ent[k];
            uint64_t rt = e->read_tag, wt = e->write_tag, xt = e->exec_tag;
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t va = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : wt != HV_TLB_INVALID ? wt + HV_TLB_ADJ : hv_exec_key(xt, e->addend);
            if (s && (va >> 55) & 1) continue; /* stashes hold the user half only */
            HvWalk w;
            hv_mmu_walk(cpu, va, rt != HV_TLB_INVALID || wt != HV_TLB_INVALID ? HV_ACC_READ : HV_ACC_EXEC, table ? 1 : 0, &w);
            if (m->stats_interval) m->stats.flush_check_entries++;
            const char *why = NULL;
            if (w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) {
                if (m->stats_interval) m->stats.flush_check_af++;
                continue;
            }
            if (w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3)) continue; /* PAN or EL: not about where the page is */
            if (w.fsc) why = "no mapping";
            else {
                uint64_t page_pa = w.pa & ~(uint64_t)PAGE_MASK;
                const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *ram = ram_of_host(m, host);
                if (!ram || ram->pa + (uint64_t)(host - ram->host) != page_pa) why = "another page";
            }
            if (why) {
                bad++;
                if (told++ < 16)
                    fprintf(stderr, "hengevm: switch-flush check: %s entry (table %d, va %llx, ttbr0 %llx) is out of date: %s (fsc %x)\n",
                            s ? "stashed" : "live", table, (unsigned long long)va, (unsigned long long)cpu->ttbr0_el1, why, w.fsc);
            }
        }
        cpu->ttbr0_el1 = ttbr0;
    }
    cpu->ttbr0_el1 = ttbr0;
    if (p) walk_end(cpu);
    if (m->stats_interval) {
        m->stats.flush_checked++;
        if (bad) m->stats.flush_check_bad++;
    }
    return bad;
}

/* TTBR0 went from old to now (a process switch): keep old's user entries
   aside, drop them from the TLB, and bring back now's if they were kept and no
   TLBI touched them since. */
void hv_tlb_switch_user(HvCpu *cpu, uint64_t old, uint64_t now) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    if (old == now) return; /* the same address space: a TLB tagged by ASID would keep everything too */
    if (cpu->sites_used) cpu->site_stat.switches++; /* HV_SITE_STAT */
    hv_usite_drop(cpu); /* HV_KSITES have kernel pages alone */
    if (p) memset(p->ran_user, 0, sizeof p->ran_user); /* in the kernel now: no user page's code runs */
    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* TTBR0 is now's before anything of now's is read: against may_run's */
    static int no_stash = -1; /* HV_NO_STASH: a switch just drops the user entries */
    if (no_stash < 0) no_stash = getenv("HV_NO_STASH") != NULL;
    if (!p || current_asid(cpu) < 0 || m->watch_va || m->watch_pa || no_stash) {
        hv_tlb_flush_user(cpu);
        return;
    }
    walk_begin(cpu, HV_WALK_ANY);
    m->stats.tlb_flushes++;
    uint32_t n = cpu->nuser_fills;
    cpu->nuser_fills = 0;
    HvTlbStash *s = NULL;
    int nst = hv_knob[HV_K_STASHN]; /* how many to use */
    if (nst < 1) nst = 1;
    if (nst > HV_STASHES) nst = HV_STASHES;
    if (old) {
        for (int i = 0; i < nst && !s; i++)
            if (p->stash[i].ttbr0 == old) s = &p->stash[i];
        for (int i = 0; i < nst && !s; i++)
            if (!p->stash[i].ttbr0) s = &p->stash[i];
        if (!s) {
            s = &p->stash[0];
            for (int i = 1; i < nst; i++)
                if (p->stash[i].used < s->used) s = &p->stash[i];
            if (m->stats_interval) m->stats.stash_why[1]++;
        }
        __atomic_store_n(&s->ttbr0, old, __ATOMIC_SEQ_CST);
        s->saved_gen = __atomic_load_n(&s->gen, __ATOMIC_SEQ_CST);
        s->saved_all_gen = __atomic_load_n(&p->stash_all_gen, __ATOMIC_SEQ_CST);
        s->used = ++p->stash_clock;
        if (m->stats_interval) m->stats.stash_saves++;
    }
    /* What was filled, as the log has it, or every slot if that ran over. As much as fits is kept. */
    uint32_t k = 0, all = n > HV_USER_FILLS;
    if (all) n = HV_TLB_CODES;
    for (uint32_t i = 0; i < n; i++) {
        uint16_t code = all ? (uint16_t)i : cpu->user_fills[i];
        if (!user_entry(cpu, code)) continue; /* the slot may hold a kernel page by now, or be in the log twice */
        if (s && k < HV_STASH_CAP) {
            s->slot[k] = code;
            s->ent[k++] = hv_tlb_get(cpu, code);
        }
        hv_tlb_clear(cpu, code);
    }
    if (s) s->n = k;
    if (m->stats_interval) {
        m->stats.stash_why[3] += k;
        if (k == HV_STASH_CAP) m->stats.stash_why[0]++;
    }

    int kept = 0;
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *r = &p->stash[i];
        if (r->ttbr0 != now) continue;
        kept = 1;
        int fresh = __atomic_load_n(&r->gen, __ATOMIC_SEQ_CST) == r->saved_gen && __atomic_load_n(&p->stash_all_gen, __ATOMIC_SEQ_CST) == r->saved_all_gen;
        __atomic_store_n(&r->ttbr0, 0, __ATOMIC_SEQ_CST); /* used up either way: the live TLB has them now */
        if (!fresh) {
            if (m->stats_interval) m->stats.stash_stale++;
            if (!hv_knob[HV_K_REVAL]) break;
        }
        WalkCache wc; /* a TLBI may have been about these entries: bring back what a walk says still holds (HV_REVAL) */
        walk_cache_init(&wc);
        /* Writable entries: all their hints, one fence, then each page's code check (write_guard, batched: one fence per
           switch instead of one per entry; every entry is in place before the fence and checked after it). */
        uint16_t pend[HV_STASH_CAP];
        uint32_t npend = 0;
        for (uint32_t j = 0; j < r->n; j++) {
            HvTlbEntry *from = &r->ent[j];
            uint16_t code = r->slot[j];
            if (entry_empty(from)) continue; /* its page had a TLBI while it was put aside (stash_drop_va) */
            if (!fresh) {
                *from = reval_entry(cpu, *from, code >> HV_TLB_BITS, &wc);
                if (entry_empty(from)) continue;
            }
            if (from->exec_tag != HV_TLB_INVALID) ran_note(p, entry_va(from));
            hv_tlb_set(cpu, code, *from);
            if (m->memstat) hv_memstat_restore(cpu, code, entry_va(from));
            cpu->user_fills[cpu->nuser_fills++] = code;
            if (from->write_tag != HV_TLB_INVALID) {
                const uint8_t *host = (const uint8_t *)(uintptr_t)(from->write_tag + HV_TLB_ADJ + from->addend);
                HvRam *ram = ram_of_host(m, host);
                if (!ram) cpu->tlb_w[code].tag = hv_tlb_empty(code);
                else write_hint(cpu, ram, (uint64_t)(host - ram->host) >> HV_TLB_PAGE_BITS, r->slot[j]), pend[npend++] = (uint16_t)j;
            }
        }
        if (npend) __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (uint32_t q = 0; q < npend; q++) {
            const HvTlbEntry *from = &r->ent[pend[q]];
            const uint8_t *host = (const uint8_t *)(uintptr_t)(from->write_tag + HV_TLB_ADJ + from->addend);
            HvRam *ram = ram_of_host(m, host);
            if (ram && __atomic_load_n(&ram->code_pages[(uint64_t)(host - ram->host) >> HV_TLB_PAGE_BITS], __ATOMIC_RELAXED))
                cpu->tlb_w[r->slot[pend[q]]].tag = hv_tlb_empty(r->slot[pend[q]]);
        }
        if (m->stats_interval) m->stats.stash_hits++;
        if (m->stats_interval) m->stats.stash_entries += r->n;
        break;
    }
    if (!kept && m->stats_interval) m->stats.stash_why[2]++;
    walk_end(cpu);
}
