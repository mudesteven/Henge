// Guest code for test_anyva.c: three pages run at EL0 at several addresses, and an EL1 vector page.
// x0: where results go; x19: the second page's `other` at another mapping of the same pages; x20: the stop address;
// x22: an address nothing is mapped at. Every address the code can learn about itself is stored.
.macro OUT r
    str \r, [x0], #8
.endm
    .text
    .p2align 14
    .globl _anyva_far, _anyva_code, _anyva_other, _anyva_code_end, _anyva_vectors, _anyva_vectors_end
_anyva_code:
    mov x24, #3
Louter:
    adr x1, .
    OUT x1
    adr x6, Lmid                // registers that live in the HvCpu
    OUT x6
    adr x18, Lmid
    OUT x18
    adrp x2, _anyva_other@PAGE
    OUT x2
    .long 0x90010003            // adrp x3, 32 MB ahead
    OUT x3
    .long 0x90ff0004            // adrp x4, 32 MB back
    OUT x4
    .long 0x90010007            // adrp x7, 32 MB ahead
    OUT x7
    ldr x5, Llit
    OUT x5
    ldr x5, Lfarlit             // a literal in the next page
    OUT x5
    bl Lnear
    OUT x30
    adr x8, .
    OUT x8
    bl Lfar                     // another page and back
    OUT x30
    adr x8, .                   // is this page's address right again?
    OUT x8
    blr x19                     // the same code at the other address
    OUT x30
    adr x8, .
    OUT x8
    adr x15, Lnear              // the target in a register put_call must keep
    blr x15
    OUT x30
    b Lmid
    .p2align 3
Llit: .quad 0x1122334455667788
Lnear:
    adr x9, .
    OUT x9
    OUT x30
    ret
Lmid:
    mov x10, #4                 // a loop back in the page
1:  adr x11, 1b
    eor x12, x12, x11
    add x12, x12, x10
    subs x10, x10, #1
    b.ne 1b
    OUT x12
    svc #7
    OUT x21                     // ELR of the SVC
    adr x8, .
    OUT x8
    ldr x13, [x22]              // a fault: skipped by the handler
    OUT x21
    brk #1
    OUT x21
    cbz x24, Lafter             // not taken
    tbz x24, #40, Lafter        // taken, to another page
    brk #9
    // The last word of the page is a call: its return address is in the next page.
    .org _anyva_code + 0x3ff8
Llastcall:
    nop
    bl Lnear
_anyva_page1:
    OUT x30
    adr x8, .
    OUT x8
    subs x24, x24, #1
    b.ne Lback
    br x20
Lback:
    b Louter
Lafter:
    adr x8, .
    OUT x8
    b Llastcall
_anyva_far:
Lfar:
    adr x9, .
    OUT x9
    mov x14, x30
    bl Lfar2
    OUT x30
    mov x30, x14
    ret
Lfar2:
    ldr x9, Lfarlit
    OUT x9
    ret
    .p2align 3
Lfarlit: .quad 0x99aabbccddeeff00
    .p2align 4
_anyva_other:
    mov x14, x30
    adr x9, .
    OUT x9
    bl Lfar2
    OUT x30
    bl Lpage0fn                 // back into the first page, at this mapping
    OUT x30
    mov x30, x14
    ret
    .p2align 14
_anyva_page2:
Lpage0fn:
    adr x9, .
    OUT x9
    b Lpage0tail
Lpage0tail:
    ret
    .p2align 14
_anyva_code_end:

// EL1: note ELR in x21; after a fault or BRK, go on past the instruction.
_anyva_vectors:
    .org _anyva_vectors + 0x400
    mrs x21, elr_el1
    mrs x23, esr_el1
    lsr x23, x23, #26
    cmp x23, #0x15              // SVC: ELR is past it already
    b.eq 1f
    add x23, x21, #4
    msr elr_el1, x23
1:  eret
    .p2align 14
_anyva_vectors_end:
