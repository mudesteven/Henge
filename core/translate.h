#ifndef HENGEVM_TRANSLATE_H
#define HENGEVM_TRANSLATE_H

#include <stdint.h>

#include "machine.h"

/* What a block passes to hv_helper. Lives in the block's literal pool. */
typedef struct HvHelperInfo {
    uint64_t pc;
    uint32_t insn;
    uint32_t op;
} HvHelperInfo;

#define HV_OP_ANYVA 0x40u /* in op: pc is relative to cpu->page_va */
enum {
    HV_OP_MEM = 1,     /* a load or store the fast path did not handle: emulate it whole */
    HV_OP_MRS,
    HV_OP_MSR,         /* MSR (register) or MSR (immediate); always leaves the block */
    HV_OP_SYS,         /* DC, IC, TLBI, AT */
    HV_OP_EXCEPTION,   /* SVC, HVC, SMC, BRK, HLT */
    HV_OP_ERET,
    HV_OP_UNDEF,
    HV_OP_FPTRAP,      /* FP/SIMD while CPACR_EL1.FPEN traps it */
    HV_OP_CLREX,
    HV_OP_WFI,
    HV_OP_COMPAT,      /* the verified account-compatibility instruction */
    HV_OP_WFE,         /* waits for the exclusive monitor's word to change (or a request); the block carries on */
};

/* In the op word's low byte with one of the above: hv_helper_thunk tries hv_light first (light.c), which answers with
   one of these, or the code to go on in. */
#define HV_OP_LIGHT 0x80u
#define HV_OP_MASK 0x3fu
enum { HV_LIGHT_DONE, HV_LIGHT_FULL /* not done: the full helper */, HV_LIGHT_LEAVE /* to the dispatcher, at cpu->pc */ };

#define HV_MAX_BLOCK_INSNS 128

/* Translates guest code starting at b->va (b->pa, b->flags filled in) into the
   machine's JIT region. `code` is the host copy of the guest instructions and
   `avail` how many may be read before the end of the guest page.
   Returns -1 if the JIT region is full. */
int hv_translate_block(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail);
/* The same in two steps, so CPUs translate in parallel: emit into this
   thread's buffer (no lock needed), then place it in the JIT region (under the
   translation lock). place returns -1 if the region is full. */
int hv_translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail);
int hv_translate_place(HvMachine *m, HvBlock *b);
uint32_t hv_translate_placed_seg(void);
void hv_translate_discard_slots(HvMachine *m);
int hv_translate_commit_slots(HvMachine *m);
uint32_t hv_translate_last_words(void);
/* HV_HOT (hot.c): b once more, as code that runs a lot: for HvHot hot - 1, into the arena of segment seg (hv_translate_place,
   tr_mu held), with this CPU having it mapped at va. */
int hv_translate_again(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, uint32_t hot, uint32_t seg, uint64_t va);
uint32_t hv_translate_slots(uint32_t *slots, uint32_t max); /* its exits', before they are committed */
int hv_hot_room(HvMachine *m, uint32_t seg, uint32_t hot, uint32_t cold, uint32_t **hot_at, uint32_t **cold_at);
uint32_t hv_hot_site(HvMachine *m, uint32_t hot, int store); /* an entry of HvCpu.sites for it, or ~0 */
void hv_hot_sites_drop(HvMachine *m, uint32_t hot);

int hv_branch_retarget(uint32_t *w, int64_t off);
/* HV_SITE_ROT: a host fault at pc in translated code, just after a rotated site check (put_site_check_rot) that an address
   matched an empty site with (such a site's addend, HV_TLB_INVALID, leaves no host address there). Returns where to go on
   instead: the check's lookup out of line, which is exact; 0 if pc is not there. For a signal handler: reads code only. */
uint64_t hv_site_fault_resume(uint64_t pc);
uint32_t hv_chain_insn(const uint32_t *site, const uint32_t *code);

#endif
