#ifndef HENGEVM_MMU_H
#define HENGEVM_MMU_H

#include <stdint.h>
#include <stdio.h>

#include "cpu.h"

struct HvRam;

typedef enum { HV_ACC_READ = 0, HV_ACC_WRITE = 1, HV_ACC_EXEC = 2 } HvAccess;

/* Result of a stage 1 translation for the EL1&0 regime. */
typedef struct HvWalk {
    uint64_t pa;
    uint32_t fsc;        /* 0 on success, otherwise the abort's fault status code */
    int s1ptw;           /* the fault happened reading a table */
    uint64_t block_size; /* size of the mapping that was found */
    uint8_t r, w, x;     /* permissions at the EL that was asked about */
    uint8_t attr;        /* MAIR attribute byte */
    uint8_t ng;          /* the mapping is one address space's (nG), not every one's */
} HvWalk;

/* Fault status codes (ESR ISS DFSC/IFSC). */
#define HV_FSC_ADDR_SIZE(l)   (0x00 + (l))
#define HV_FSC_TRANSLATION(l) (0x04 + (l))
#define HV_FSC_ACCESS(l)      (0x08 + (l))
#define HV_FSC_PERMISSION(l)  (0x0c + (l))
#define HV_FSC_EXTERNAL       0x10
#define HV_FSC_ALIGNMENT      0x21

/* el is the EL whose permissions apply (0 for LDTR/STTR at EL1). */
void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out);

void hv_tlb_flush(HvCpu *cpu);
void hv_tlb_flush_all(HvCpu *cpu); /* a TLBI of everything: what the page tables still say may stay (HV_REVAL) */
void hv_tlb_flush_local(HvCpu *cpu); /* a TLBI VMALLE1 of this CPU's own: the branch caches are checked, not emptied (HV_VMALL_KEEP) */
int hv_tlb_other_asid(HvCpu *cpu, int asid); /* TLBI ASIDE1 of asid leaves the live user entries alone (HV_TLBI_EXACT) */
void hv_tlb_flush_va(HvCpu *cpu, uint64_t va);
void hv_tlb_flush_user(HvCpu *cpu);
void hv_kva_hist_dump(FILE *f); /* HV_KVA_HIST, see mmu.c */
/* A big range of kernel VAs: its kernel entries and cached branch targets, not every process's entries. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_switch_user(HvCpu *cpu, uint64_t old_ttbr0, uint64_t new_ttbr0); /* a process switch */
void hv_tlb_stash_drop(HvCpu *cpu, int asid); /* asid -1: all */
void hv_tlb_stash_drop_global(HvCpu *cpu, uint64_t va, uint64_t len); /* of a range, for every process: if a global page may be in it */
/* Empty the indirect-branch cache for all user (0) or for kernel (1) VAs. */
void hv_ijc_reset(HvCpu *cpu, int kernel);
/* The indirect-branch cache slot of a tag (VA ^ salt); translated code computes the same. */
/* The cache is two-way: a tag's set is two entries, this one (way 0, the one
   filled last) and the next. */
static inline uint32_t hv_ijc_index(uint64_t tag) {
    return (uint32_t)(((tag ^ tag >> 16 ^ tag >> 46) >> 2) & ((1u << (HV_IJC_BITS - 1)) - 1)) << 1;
}
static inline uint32_t hv_ijc_key(uint64_t va, uint64_t salt) {
    return (uint32_t)(((va >> 14) * 0x9e3779b97f4a7c15ull ^ (salt >> 48) * 0xc2b2ae3d27d4eb4full) >> 44);
}
/* The salt a lookup of va uses (translated code computes the same): the kernel's, or the user one of va's piece, which is
   the process's own or, HV_IJC_GLOBAL, the CPU's shared one (HvCpu.ijc_rsalt). */
static inline uint64_t hv_ijc_salt_of(const HvCpu *cpu, uint64_t va, int kernel) {
    return kernel ? cpu->ijc_salt[1] : cpu->rsalt_on ? cpu->ijc_rsalt[(va >> HV_IJC_RSALT_SHIFT) & (HV_IJC_RSALTS - 1)] : cpu->ijc_salt[0];
}
/* HV_IJC_GLOBAL: forget every target cached under the shared salt (a TLBI of everything, or one left out). */
void hv_ijc_global_drop(HvCpu *cpu);
/* Forget one address space's cached user targets. */
void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid);
/* TTBR0 changed: use the new address space's user entries. */
void hv_ijc_switch(HvCpu *cpu);
void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid); /* asid -1: every address space */
void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid);
int hv_tlb_check_all(HvCpu *cpu); /* one page: stashes lose only its entries */
void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid);
/* Translated code's TLB miss: walk and fill without the full helper (see mmu.c). */
int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags);
int hv_group_refill(HvCpu *cpu, uint64_t va, const uint32_t *info); /* a group's check failed (hv_group_thunk): 0, try it again; 1, no use */
struct HvBlock;
void hv_ijc_fill(HvCpu *cpu, struct HvBlock *b);
int hv_ijc_fill_at(HvCpu *cpu, struct HvBlock *b, uint64_t va); /* hv_ijc_fill_checked for the VA b runs at (HV_BLOCK_ANYVA) */
int hv_ijc_fill_entered(HvCpu *cpu, struct HvBlock *b, uint64_t va); /* the dispatcher's: hv_ijc_fill_at, unless b is in way 0 already */
int hv_ijc_fill_checked(HvCpu *cpu, struct HvBlock *b); /* only if the TLB still maps it (0: not cached) */
void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags);
/* Hints only (prefetches): the dispatcher, before its lookup of the block at va under flags and the fill after it. */
void hv_ijc_prefetch(HvCpu *cpu, uint64_t va, uint32_t flags);
/* Another CPU's TLBI of one page: drop target's entries for it from here. 1 if
   that is enough (no page walk of target's raced it), 0 if target must do it
   itself and be waited for. Its branch cache is still target's own business. */
/* asid -1: all. 1: done; 0: raced the target's own page walk or cache fill
   (try again); -1: the target has to do it itself. */
int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid, int *wait);       /* just the cached branch targets in the page */
/* The same for npages pages from va in one go (big range TLBIs; HV_RANGE_DROP sets how big). */
int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid, int *wait);
/* *wait, 0 at first: whether the TLBI is over only once target has left its block, and what hv_tlbi_drop_over must undo then. */
enum { HV_DROP_WAIT = 1, HV_DROP_OPEN = 2, HV_DROP_SITES = 4, HV_DROP_RET = 8, HV_DROP_KSITES = 16 }; /* KSITES: HvCpu.ksites, as SITES */ /* target must drop its load sites (SITES: HvCpu.sites), and once it has left its block forget its return predictions (RET), before it is over */
void hv_tlbi_drop_over(HvCpu *target, int wait);
void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid);
int hv_ucode_add(HvCpu *cpu, uint64_t va, uint64_t host); /* (its slot in the set, -1 if none) a target is about to be cached in this page (current address space, or the kernel), now at host */
void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page);
int hv_tlb_protect_code_page(HvCpu *cpu, struct HvRam *ram, uint64_t pg); /* the same, through the page's write hints */

/* Translates for a C access of `len` bytes that stays inside one 16 KB page,
   filling the TLB when the page is ordinary RAM. Returns 0 and sets *pa, or the
   fault status code. */
uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa);

/* For the dispatcher: host pointer to the guest instructions at va and how many
   can be read before the page ends. On a fault, the instruction abort is taken
   and NULL is returned. */
const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail);

/* Does this CPU's TLB have b's page mapped, to run, at b->va? */
int hv_tlb_maps_block(HvCpu *cpu, const struct HvBlock *b);

#endif
