// Entering and leaving translated code.
//
// hv_enter(HvCpu *cpu, void *block) saves the host's callee-saved registers,
// loads the guest registers, and jumps to the block. Blocks have no prologue:
// x0 and x1 are already guest values, so a chained block can jump straight in.
// The block leaves through cpu->exit_routine, which is hv_exit below: by then
// the block has stored guest x0, x1 and pc into the HvCpu.
//
// Host x6, x7 and x15 are free scratch: guest x6, x7 and x15 live in the HvCpu
// (they are the least used guest registers), so the translator never spills
// them and hv_exit does not save them.
//
// hv_helper_entry is how a block calls C without leaving: the block stores
// guest x0, x1 and x30, puts a HvHelperInfo pointer in x0 and does `blr` to it.
// Everything else is saved here, hv_helper(cpu, info) runs on the host stack,
// and either every guest register is reloaded and the block resumes (it then
// reloads x0 itself), or the helper asked to leave and we go out through hv_exit.

#define CPU_NZCV 0x108
#define CPU_V 0x140
#define CPU_FPCR 0x340
#define CPU_FPSR 0x348
#define CPU_HELPER_RET 0x358
#define CPU_HELPER_FROM 0x510
#define CPU_SP 0xf8
#define CPU_HOST_SP 0x410
#define CPU_PC 0x100
#define CPU_EXIT 0x110
#define CPU_EXIT_REQ 0x3c0
#define CPU_LAST_STUB 0x3c8
#define CPU_REFILL_RET 0x438
#define CPU_IJC_SALT 0x3d8
#define CPU_IJC_TAB 0x440
#define CPU_IJC_RSALT 0x1f0000 // HV_CPU_IJC_RSALT
#define HV_IJC_SITE_B 0x30000000
#define CPU_MISS_SITE 0x3e8
#define CPU_PAGE_VA 0x518
#define IJC_BITS 18
#define CPU_SLOTS 0x5e0
#define CPU_GROUP_PAGES 0x405 // group_try, in 4 KB; group_skips is 0x100 on

    .text
    .p2align 2
    .globl _hv_enter
    .globl _hv_exit
    .globl _hv_helper_entry
    .globl _hv_helper_thunk
    .globl _hv_chain_thunk
    .globl _hv_ijc_thunk
    .globl _hv_xjump_thunk
    .globl _hv_xjump_thunk_g
    .globl _hv_group_thunk
    .globl _hv_short_chain
    .globl _hv_short_xjump
    .globl _hv_short_xjump_g
    .globl _hv_fp_enter
    .globl _hv_fp_leave

// Not x6, x7, x15: guest x6, x7 and x15 live in the HvCpu, the host registers are scratch.
.macro SAVE_X2_X29
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    stp x19, x20, [x28, #152]
    stp x21, x22, [x28, #168]
    stp x23, x24, [x28, #184]
    stp x25, x26, [x28, #200]
    str x27, [x28, #216]
    str x29, [x28, #232]
.endm

// Uses x0 as a temporary, so x0 must already be saved.
.macro SAVE_FLAGS_FP
    mrs x0, nzcv
    str x0, [x28, #CPU_NZCV]
    stp q0, q1, [x28, #320]
    stp q2, q3, [x28, #352]
    stp q4, q5, [x28, #384]
    stp q6, q7, [x28, #416]
    stp q8, q9, [x28, #448]
    stp q10, q11, [x28, #480]
    stp q12, q13, [x28, #512]
    stp q14, q15, [x28, #544]
    stp q16, q17, [x28, #576]
    stp q18, q19, [x28, #608]
    stp q20, q21, [x28, #640]
    stp q22, q23, [x28, #672]
    stp q24, q25, [x28, #704]
    stp q26, q27, [x28, #736]
    stp q28, q29, [x28, #768]
    stp q30, q31, [x28, #800]
.endm

// Uses x0 and x1 as temporaries. FPCR and FPSR are not here: reading or writing
// them stalls the pipeline, so the guest's values simply stay in the host
// registers for as long as hv_run runs (see hv_fp_enter/hv_fp_leave).
.macro LOAD_FLAGS_FP
    ldp q0, q1, [x28, #320]
    ldp q2, q3, [x28, #352]
    ldp q4, q5, [x28, #384]
    ldp q6, q7, [x28, #416]
    ldp q8, q9, [x28, #448]
    ldp q10, q11, [x28, #480]
    ldp q12, q13, [x28, #512]
    ldp q14, q15, [x28, #544]
    ldp q16, q17, [x28, #576]
    ldp q18, q19, [x28, #608]
    ldp q20, q21, [x28, #640]
    ldp q22, q23, [x28, #672]
    ldp q24, q25, [x28, #704]
    ldp q26, q27, [x28, #736]
    ldp q28, q29, [x28, #768]
    ldp q30, q31, [x28, #800]
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
.endm

.macro LOAD_X1_X30
    ldr x1, [x28, #8]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldp x19, x20, [x28, #152]
    ldp x21, x22, [x28, #168]
    ldp x23, x24, [x28, #184]
    ldp x25, x26, [x28, #200]
    ldr x27, [x28, #216]
    ldp x29, x30, [x28, #232]
.endm

_hv_enter:
    stp x29, x30, [sp, #-176]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    str x1, [sp, #160]

    mov x28, x0
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x15, [sp, #160]
    // From here the SP register holds the guest's SP (a guest address: nothing
    // may push onto it). The host's is kept in the HvCpu until the block leaves.
    mov x0, sp
    str x0, [x28, #CPU_HOST_SP]
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #0]
    // Another CPU may have just written the block: its writes and cache
    // invalidation are done, but this core must not run what it fetched before.
    isb
    br x15

_hv_exit:
    // x0, x1 and pc are already in the HvCpu. Back to the host's stack first.
    mov x0, sp
    str x0, [x28, #CPU_SP]
    ldr x0, [x28, #CPU_HOST_SP]
    mov sp, x0
    SAVE_X2_X29
    str x30, [x28, #240]
    SAVE_FLAGS_FP
Lrestore_host:
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #176
    ret

_hv_helper_entry:
    // Guest x0, x1 and x30 are saved; x0 = HvHelperInfo *, x30 = resume address.
    str x30, [x28, #CPU_HELPER_RET]
    str x30, [x28, #CPU_HELPER_FROM]
    mov x1, x0
    SAVE_X2_X29
    // The guest's SP into the HvCpu (C reads and changes it: exceptions, SPSel), the host's stack back.
    mov x2, sp
    str x2, [x28, #CPU_SP]
    ldr x2, [x28, #CPU_HOST_SP]
    mov sp, x2
    SAVE_FLAGS_FP
    mov x0, x28
    bl _hv_helper
    cbnz w0, Lrestore_host
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28, #CPU_HELPER_FROM]
    eor x15, x15, x0
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    // Back into the block, or (after an SVC or ERET) to the start of the next
    // one, which wants guest x0 live as well; host x15 is scratch.
    cbnz x15, 1f
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]
    ret x15
1:  ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]                 // (hv_fast_resume did the ISB the next block may need)
    ret x15

// Shared tails of translated code, so each call site is a few words (the
// stub's data follows its blr; blocks reach these through HvCpu, not BL, since
// the JIT region may be further away than a BL goes).
//
// hv_helper_thunk: a helper call. The site did `str x30, [x28, #x30]`, `adr x6, info`
// and `blr`; x6 is its HvHelperInfo, x30 where the block resumes (`ldr x0, [x28]` there
// reloads guest x0). Everything that goes back to the block goes by RET, popping what
// the BLR pushed on the CPU's own stack of return addresses.
_hv_helper_thunk:
    // A memory access whose op word names refill flags (bits 18..8): try the
    // light TLB refill (hv_tlb_refill) with x7 = the address before the helper.
    ldr w15, [x6, #12]
    tbnz w15, #7, Llight
    ubfx w15, w15, #8, #11
    cbz w15, 3f
    str x30, [x28, #CPU_REFILL_RET]
    str x6, [x28, #0x130]         // spill[3]: free in a slow path, its registers are back
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mov w2, w15
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x7
    bl _hv_tlb_refill
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #CPU_REFILL_RET]
    ldr x6, [x28, #0x130]
    cbnz x7, 3f
    // Filled: back to the start of the access, (op >> 19) words before where the helper would resume.
    ldr w15, [x6, #12]
    lsr w15, w15, #19
    sub x6, x30, x15, lsl #2
    ldr x30, [x28, #240]
    ret x6
3:  stp x0, x1, [x28]
    mov x0, x6
    b _hv_helper_entry

Llight:
    // An op marked HV_OP_LIGHT: hv_light (light.c) with the guest's SIMD registers left where they are, and all its
    // general registers in the HvCpu. It answers 0: done, on with the block; 1: not done, the full helper; 2: leave;
    // else where to go on, in another block.
    str x30, [x28, #CPU_REFILL_RET]
    str x6, [x28, #0x130]         // spill[3], as above
    stp x0, x1, [x28, #0]
    SAVE_X2_X29
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x6
    bl _hv_light
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    LOAD_X1_X30
    ldr x0, [x28]
    cbz x7, 1f
    tbnz x7, #0, 2f               // code is 4-byte aligned: bits 0 and 1 are only ever the answers' own
    tbnz x7, #1, 3f
    br x7
1:  ldr x15, [x28, #CPU_REFILL_RET]
    ret x15
2:  ldr x30, [x28, #CPU_REFILL_RET]
    ldr x0, [x28, #0x130]
    b _hv_helper_entry
3:  ldr x15, [x28, #CPU_EXIT]     // x0, x1 and pc are in the HvCpu
    br x15

// hv_group_thunk: the check of a group of accesses failed (HV_NO_COPIES). x7 = the address of its first byte, x6 = its
// HvHelperInfo (first word: the last offset in a page at which the check can pass; the op word's bits 18..8: the refill's
// flags, 31..19: how many words before the site's return address the check starts), x30 = the site's return address, guest
// x30 saved. Back to the check once the TLB has the page (hv_group_refill); else on after the site, where the exit to the
// block without groups is. What cannot pass (a range across pages), or did not when it was last tried, goes there at once.
_hv_group_thunk:
    str x30, [x28, #CPU_REFILL_RET]
    ldr w15, [x6]
    and x30, x7, #0x3fff
    sub x15, x15, x30
    tbnz x15, #63, 8f
    eor x15, x6, x7, lsr #14
    orr x15, x15, #0x8000000000000000
    ubfx x30, x6, #4, #4
    add x30, x28, x30, lsl #4
    add x30, x30, #CPU_GROUP_PAGES, lsl #12
    ldr x30, [x30]
    sub x30, x30, x15
    cbz x30, 8f
    str x6, [x28, #0x130]         // spill[3], as in hv_helper_thunk
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x7
    mov x2, x6
    bl _hv_group_refill
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x6, [x28, #0x130]
    cbnz w7, 9f
    ldr w15, [x6, #12]
    lsr w15, w15, #19
    ldr x6, [x28, #CPU_REFILL_RET]
    sub x6, x6, x15, lsl #2
    ldr x30, [x28, #240]
    ret x6
8:  add x30, x28, #CPU_GROUP_PAGES, lsl #12
    ldr x15, [x30, #0x100]
    add x15, x15, #1
    str x15, [x30, #0x100]
9:  ldr x6, [x28, #CPU_REFILL_RET]
    ldr x30, [x28, #240]
    ret x6

// hv_chain_thunk: a chainable exit's slow side. The site did `str x30, [x28, #x30]`
// and `blr`; x30 points at {slot address, target VA}. Follows the slot when
// chained beyond the stub's B (out of range), else leaves for the dispatcher,
// naming the slot (last_stub) unless an exit was asked for.
_hv_chain_thunk:
    mov x7, x30
    ldr x30, [x28, #240]
    ldr w15, [x28, #CPU_EXIT_REQ]
    cbnz w15, 1f
    ldr x6, [x7]
    ldr x15, [x6]
    cbz x15, 2f
    ret x15
2:  str x6, [x28, #CPU_LAST_STUB]
1:  stp x0, x1, [x28]
    ldr x0, [x7, #8]
    tbz x0, #0, 3f                // bit 0: relative to where the block's page is mapped (hv_anyva)
    ldr x1, [x28, #CPU_PAGE_VA]
    add x0, x0, x1
    sub x0, x0, #1
3:  str x0, [x28, #CPU_PC]
    ldr x1, [x28, #CPU_EXIT]
    br x1

// hv_ijc_thunk: an indirect-branch cache miss, before the dispatcher. x7 = the
// target VA, x30 = the site's flags word (guest x30 already saved). Jumps to
// the target block if hv_ijc_resolve found it; else returns after the word,
// with x7 still the VA. Saves only what C may clobber, as the refill does.
_hv_ijc_thunk:
    str x30, [x28, #CPU_REFILL_RET]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    str x7, [x28, #0x130]   // spill[3]: free at a block's end, where these lookups are
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x7
    ldr w2, [x30]
    bl _hv_ijc_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x7, [x28, #0x130]
    ldr x30, [x28, #240]
    cbz x6, 1f
    isb                           // a block found in the hash may be one another CPU just wrote
    ret x6
1:  ldr x15, [x28, #CPU_REFILL_RET]
    add x15, x15, #4
    ret x15

// hv_xjump_thunk: a direct branch to another page that is not chained, looked
// up in the indirect-branch cache here instead of in the block (one copy of the
// lookup for all of them). x7 = the site's data: .word flags (bit 31: check
// exit_req first), .word 0, .quad the target VA. x30 is still the guest's. A
// cache miss tries hv_ijc_resolve, then leaves for the dispatcher.
// The _g one (HV_IJC_GLOBAL, through HvCpu.xjump_thunk) takes a user target's salt from its piece of VA.
.macro XJUMP_THUNK g
    ldr w15, [x7]
    tbz w15, #31, 2f
    ldr w6, [x28, #CPU_EXIT_REQ]
    cbnz w6, 3f
2:  str x7, [x28, #CPU_REFILL_RET]
    and x6, x15, #1
    add x6, x28, x6, lsl #3
    ldr x6, [x6, #CPU_IJC_SALT]
.if \g
    tbnz w15, #0, 4f              // HV_IJC_GLOBAL, a user block: the salt of the target's 512 MB piece (HvCpu.ijc_rsalt)
    ldr x6, [x7, #8]
    ubfx x6, x6, #29, #7
    add x6, x28, x6, lsl #3
    add x6, x6, #(CPU_IJC_RSALT >> 12), lsl #12
    ldr x6, [x6]
4:
.endif
    and x15, x15, #15
    add x15, x28, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]  // this flags value's table
    ldr x7, [x7, #8]
    eor x7, x7, x6                // the tag
    eor x6, x7, x7, lsr #16
    eor x6, x6, x7, lsr #46
    ubfx x6, x6, #2, #(IJC_BITS - 1)
    add x6, x15, x6, lsl #5       // the set: two entries
    ldr x15, [x6]
    eor x15, x15, x7
    cbnz x15, 6f
    ldr x6, [x6, #8]
    mov x15, x7                   // the tag, as an inline lookup leaves it (hv_anyva)
    br x6
6:  ldr x15, [x6, #16]
    eor x15, x15, x7
    cbnz x15, 1f
    ldr x6, [x6, #24]
    mov x15, x7
    br x6
1:  // a miss: as hv_ijc_thunk, then leave if the block is not made yet
    ldr x7, [x28, #CPU_REFILL_RET]
    str x30, [x28, #240]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    ldr x1, [x7, #8]
    ldr w2, [x7]
    and w2, w2, #0x7fffffff
    orr w2, w2, #HV_IJC_SITE_B    // for --stats
    bl _hv_ijc_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    ldr x7, [x28, #CPU_REFILL_RET]
    cbz x6, 3f
    isb                           // as in hv_ijc_thunk
    br x6
3:  stp x0, x1, [x28]             // leave with pc = the target (and the guest's x30: hv_exit saves it)
    ldr x0, [x7, #8]
    str x0, [x28, #CPU_PC]
    str xzr, [x28, #CPU_MISS_SITE]
    ldr x1, [x28, #CPU_EXIT]
    br x1
.endm
_hv_xjump_thunk:
    XJUMP_THUNK 0
_hv_xjump_thunk_g:
    XJUMP_THUNK 1

// hv_short_chain: an exit that is not chained, or out of its B's reach with no jump of its own, or whose CPU was asked to
// leave (HV_SHORT_EXITS; the stub is in machine.h). x7 = its data: the slot and flags, then the target's VA. Every guest
// register but x6, x7 and x15 is live, x30 too: no BL or RET here, which the CPU's return prediction would pay for.
_hv_short_chain:
    ldr w15, [x28, #CPU_EXIT_REQ]
    cbnz w15, 1f
    ldr w6, [x7]
    ldr x15, [x28, #CPU_SLOTS]
    and x6, x6, #0xffffff
    add x6, x15, x6, lsl #3
    ldr x15, [x6]
    cbz x15, 2f
    br x15
2:  str x6, [x28, #CPU_LAST_STUB]
1:  stp x0, x1, [x28]
    ldur x0, [x7, #4]
    ldr w1, [x7]
    tbz w1, #31, 3f               // HV_SHORT_ANYVA
    ldr x1, [x28, #CPU_PAGE_VA]
    add x0, x0, x1
3:  str x0, [x28, #CPU_PC]
    ldr x1, [x28, #CPU_EXIT]
    br x1

// hv_short_xjump: as hv_xjump_thunk, with x7 = that data: the target's page is not mapped as it was when the block was made.
.macro SHORT_XJUMP g
    ldr w15, [x7]
    ubfx w15, w15, #24, #4        // the block's flags (HV_SHORT_TABLE)
    str x7, [x28, #CPU_REFILL_RET]
    and x6, x15, #1
    add x6, x28, x6, lsl #3
    ldr x6, [x6, #CPU_IJC_SALT]
.if \g
    tbnz w15, #0, 4f              // as in hv_xjump_thunk_g
    ldur x6, [x7, #4]
    ubfx x6, x6, #29, #7
    add x6, x28, x6, lsl #3
    add x6, x6, #(CPU_IJC_RSALT >> 12), lsl #12
    ldr x6, [x6]
4:
.endif
    add x15, x28, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]  // this flags value's table
    ldur x7, [x7, #4]
    eor x7, x7, x6                // the tag
    eor x6, x7, x7, lsr #16
    eor x6, x6, x7, lsr #46
    ubfx x6, x6, #2, #(IJC_BITS - 1)
    add x6, x15, x6, lsl #5       // the set: two entries
    ldr x15, [x6]
    eor x15, x15, x7
    cbnz x15, 6f
    ldr x6, [x6, #8]
    mov x15, x7                   // the tag, as an inline lookup leaves it (hv_anyva)
    br x6
6:  ldr x15, [x6, #16]
    eor x15, x15, x7
    cbnz x15, 1f
    ldr x6, [x6, #24]
    mov x15, x7
    br x6
1:  // a miss: as hv_ijc_thunk, then leave if the block is not made yet
    ldr x7, [x28, #CPU_REFILL_RET]
    str x30, [x28, #240]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    ldur x1, [x7, #4]
    ldr w2, [x7]
    ubfx w2, w2, #24, #4
    orr w2, w2, #HV_IJC_SITE_B
    bl _hv_ijc_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    ldr x7, [x28, #CPU_REFILL_RET]
    cbz x6, 3f
    isb                           // as in hv_ijc_thunk
    br x6
3:  stp x0, x1, [x28]             // leave with pc = the target (and the guest's x30: hv_exit saves it)
    ldur x0, [x7, #4]
    str x0, [x28, #CPU_PC]
    str xzr, [x28, #CPU_MISS_SITE]
    ldr x1, [x28, #CPU_EXIT]
    br x1
.endm
_hv_short_xjump:
    SHORT_XJUMP 0
_hv_short_xjump_g:
    SHORT_XJUMP 1

// hv_fp_enter(cpu): the guest's FPCR and FPSR into the host registers.
_hv_fp_enter:
    ldr x1, [x0, #CPU_FPCR]
    msr fpcr, x1
    ldr x1, [x0, #CPU_FPSR]
    msr fpsr, x1
    ret

// hv_fp_leave(cpu): and back into the HvCpu.
_hv_fp_leave:
    mrs x1, fpcr
    str x1, [x0, #CPU_FPCR]
    mrs x1, fpsr
    str x1, [x0, #CPU_FPSR]
    ret
