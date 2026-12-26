// The guest code of test_wake.c, copied to physical memory and run with the MMU off.
// x19: this CPU's SGI1R target bits, x20: token counters, x21: idle with interrupts masked, as xnu does (or not),
// x22: timer interval mask (0: no timer), x23: busy loops between waits
    .text
    .globl _wake_program, _wake_program_end
    .p2align 12
_wake_program:
    adr x9, vectors
    msr vbar_el1, x9
    mov x9, #0xff
    msr icc_pmr_el1, x9
    mov x9, #1
    msr icc_igrpen1_el1, x9
    cbz x22, 1f
    mov x9, #500
    msr cntv_tval_el0, x9
    mov x9, #1
    msr cntv_ctl_el0, x9
1:  cbnz x21, 2f
    msr daifclr, #2
3:  wfi
    mov x9, x23
4:  cbz x9, 3b
    sub x9, x9, #1
    b 4b
2:  wfi
    msr daifclr, #2
    isb
    msr daifset, #2
    b 2b

    .p2align 11
vectors:
    .space 0x280
    mrs x0, icc_iar1_el1
    cmp x0, #27
    b.eq 5f
    cmp x0, #16
    b.hs 6f
    ldr x1, [x20, x0, lsl #3]           // the token's hops
    add x1, x1, #1
    str x1, [x20, x0, lsl #3]
    msr icc_eoir1_el1, x0
    orr x1, x19, x0, lsl #24            // on to the next CPU
    msr icc_sgi1r_el1, x1
    eret
5:  mrs x1, cntvct_el0
    and x1, x1, x22
    add x1, x1, #48
    msr cntv_tval_el0, x1
    msr icc_eoir1_el1, x0
6:  eret
    .p2align 11
_wake_program_end:
