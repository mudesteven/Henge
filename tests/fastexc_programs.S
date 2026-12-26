// A little kernel and its user code, run through the JIT with the MMU on: the kernel half at a TTBR1 address, the
// user half at a TTBR0 one (same pages), so exceptions and returns go through the branch cache as macOS's do.
// x27 = kernel VA - user VA of this code, x19 = kernel VA of the "interrupt acknowledge" device, x17 = kernel VA of
// a data page. The handlers log to x20..x26. Everything ends at fe_end (the stop PC).
#include "harness.h"

    .arch armv8.4-a
    .text
    .p2align 14
    .globl _fe_begin
    .globl _fe_finish
    .globl _fe_end
_fe_begin:

.macro VEC target
    .p2align 7
    b \target
.endm

    .p2align 11
fe_vectors:
    VEC fe_sync      // EL1t
    VEC fe_bad
    VEC fe_bad
    VEC fe_bad
    VEC fe_sync      // EL1h
    VEC fe_irq
    VEC fe_fiq
    VEC fe_bad
    VEC fe_sync      // EL0
    VEC fe_irq
    VEC fe_fiq
    VEC fe_bad
    VEC fe_bad
    VEC fe_bad
    VEC fe_bad
    VEC fe_bad

fe_bad:
    mov x24, #-1
    b _fe_end

// SVC #1 ends the program, any other goes back. The log: ESR, ELR, SPSR, PSTATE.PAN, a count, and a running mix of
// all of them and SP, so that one difference anywhere in a run shows at the end.
fe_sync:
    mrs x20, esr_el1
    mrs x21, elr_el1
    mrs x22, spsr_el1
    mrs x23, pan
    add x24, x24, #1
    mov x25, sp
    eor x26, x26, x20
    ror x26, x26, #7
    eor x26, x26, x21
    ror x26, x26, #7
    eor x26, x26, x22
    ror x26, x26, #7
    eor x26, x26, x23
    eor x26, x26, x25
    and x20, x20, #0xffff
    cmp x20, #1
    b.eq 1f
    eret
1:  mrs x20, esr_el1
    b _fe_end

fe_irq:
    mrs x21, elr_el1
    mrs x22, spsr_el1
    add x24, x24, #0x100
    str wzr, [x19]
    eret

fe_fiq:
    mrs x21, elr_el1
    mrs x22, spsr_el1
    mrs x13, cntvct_el0
    msr cntv_ctl_el0, xzr
    add x24, x24, #0x10000
    eret

.macro KSETUP
    adr x9, fe_vectors
    msr vbar_el1, x9
    mov x24, #0
    mov x26, #0
.endm

// ERET to the user address of `label` with SPSR = spsr
.macro TO_USER label, spsr
    adr x9, \label
    sub x9, x9, x27
    msr elr_el1, x9
    ldr x9, =\spsr
    msr spsr_el1, x9
    eret
.endm

.macro FE name
    .globl _\name
_\name:
.endm

// x0 system calls that do nothing, from EL0.
FE fe_syscalls
    KSETUP
    TO_USER 1f, 0
1:  svc #0x80
    subs x0, x0, #1
    b.ne 1b
    svc #1

// The same from EL1h: exceptions taken from, and returned to, the EL it runs at.
FE fe_ksvc
    KSETUP
1:  svc #0x80
    subs x0, x0, #1
    b.ne 1b
    svc #1

// Every PSTATE bit an ERET sets, seen from the other side and in the SPSR of the next SVC.
FE fe_pstate
    KSETUP
    msr daifset, #0xf
    msr sp_el0, x17
    TO_USER 1f, 0xa1801000          // N C, DIT, UAO, SSBS; EL0
1:  mrs x0, nzcv
    mrs x1, S3_3_C4_C2_5         // DIT
    mrs x2, S3_3_C4_C2_6         // SSBS
    mov x3, sp
    add sp, sp, #32                 // comes back in SP_EL0
    svc #2
    mrs x4, nzcv                    // the flags the handler's CMP did not keep
    mrs x5, S3_3_C4_C2_5
    svc #0xffff
    mov x8, x20
    svc #1

// EL1t (SP_EL0 at EL1) and back, PAN set and clear.
FE fe_el1t
    KSETUP
    msr sp_el0, x17
    adr x9, 1f
    msr elr_el1, x9
    ldr x9, =0x604003c4             // Z C, PAN, DAIF, EL1t
    msr spsr_el1, x9
    eret
1:  mov x0, sp
    mrs x1, spsel
    mrs x2, pan
    mrs x3, nzcv
    mrs x4, daif
    svc #3                          // vector 0x000
    mov x5, sp
    mrs x8, pan
    mrs x10, spsel
    adr x9, 2f
    msr elr_el1, x9
    ldr x9, =0x100000c5             // V, no PAN, some of DAIF, EL1h
    msr spsr_el1, x9
    eret
2:  mov x11, sp
    mrs x12, pan
    mrs x13, nzcv
    mrs x14, daif
    svc #1

// An exception, and a return, each clear the exclusive monitor.
FE fe_excl
    KSETUP
    ldxr x0, [x17]
    stxr w1, x0, [x17]              // succeeds
    ldxr x0, [x17]
    svc #4
    stxr w2, x0, [x17]              // fails
    adr x9, 1f
    msr elr_el1, x9
    mrs x9, spsr_el1
    ldxr x0, [x17]
    eret
1:  stxr w3, x0, [x17]              // fails
    svc #1

// An interrupt that is pending and masked is taken where the ERET that unmasks it goes, before its first instruction.
FE fe_irq_eret
    KSETUP
    mov x0, #0
    msr daifset, #0xf
    TO_USER 1f, 0
1:  add x0, x0, #1
    mov x1, x21
    adr x2, 1b
    mov x3, x24
    svc #1

// System calls in a loop until the timer's FIQ comes: it is taken at the first one after it is due.
FE fe_timer
    KSETUP
    msr daifset, #0xf
    mov x0, #0
    msr cntv_ctl_el0, xzr
    mov x9, #24000                  // 1 ms
    msr cntv_tval_el0, x9
    mrs x12, cntv_cval_el0
    mov x9, #1
    msr cntv_ctl_el0, x9
    TO_USER 1f, 0
1:  svc #0x80
    add x0, x0, #1
    tbz x24, #16, 2f
    sub x1, x13, x12                // how late, in ticks
    svc #1
2:  lsr x9, x0, #24                 // give up
    cbz x9, 1b
    svc #1

// Virtual timer registers, x0 times round: what reads back, and the line following the compare value at once.
FE fe_timer_regs
    KSETUP
    msr daifset, #0xf
    msr cntv_ctl_el0, xzr
1:  mov x9, #0x7fffffff
    msr cntv_tval_el0, x9           // off: nothing pending
    mov x9, #1
    msr cntv_ctl_el0, x9
    mrs x1, cntv_ctl_el0            // 1
    mrs x2, isr_el1                 // 0
    msr cntv_tval_el0, xzr
    mrs x3, cntv_ctl_el0            // 5
    mrs x4, isr_el1                 // FIQ
    mov x9, #3
    msr cntv_ctl_el0, x9
    mrs x5, cntv_ctl_el0            // 7: masked
    mrs x8, isr_el1                 // 0
    mov x9, #1
    msr cntv_ctl_el0, x9
    mrs x10, isr_el1                // FIQ
    mov x9, #-1
    msr cntv_cval_el0, x9
    mrs x11, cntv_cval_el0          // -1
    mrs x12, cntv_ctl_el0           // 1
    mrs x13, isr_el1                // 0
    mov x9, #0x100000
    mrs x14, cntvct_el0
    msr cntv_tval_el0, x9
    mrs x16, cntv_cval_el0
    sub x14, x16, x14               // a little over 0x100000
    mrs x28, cntv_ctl_el0           // a register the translator keeps for itself
    msr cntv_tval_el0, x18
    msr cntv_ctl_el0, xzr
    subs x0, x0, #1
    b.ne 1b
    svc #1

// Writes that change nothing outside the CPU, for timing.
FE fe_tval
    KSETUP
    msr daifset, #0xf
    mov x9, #0x7fffffff
    mov x10, #1
    msr cntv_tval_el0, x9
    msr cntv_ctl_el0, x10
1:  msr cntv_tval_el0, x9
    subs x0, x0, #1
    b.ne 1b
    msr cntv_ctl_el0, xzr
    svc #1

_fe_end:
    nop
    b _fe_end
    .ltorg
    .p2align 14
_fe_finish:
