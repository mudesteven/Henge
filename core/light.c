/* The light helper: what translated code asks of C most often and needs little of. An SVC, an ERET and the virtual
   timer's registers were most of the helper calls of a macOS guest (iPad Pro M2: ~180K SVCs and returns and ~75K
   timer accesses a second on a quiet desktop), and the full helper saves and restores every register, SIMD ones
   included, around each.

   hv_helper_thunk comes here for an op with HV_OP_LIGHT, with the general registers saved and the guest's SIMD
   registers live. So this file and exception.c are built without SIMD (-mgeneral-regs-only), and nothing that could
   reach libc runs: what would need it (a line that changes, logging) is refused before anything is written, and the
   full helper does the instruction instead. */
#include <mach/mach_time.h>

#include "dispatch.h"
#include "exception.h"
#include "mmu.h"
#include "sysreg.h"
#include "translate.h"

/* After an SVC or ERET, the block the CPU goes to next, if the dispatcher has
   nothing to do first: no request, interrupt or timer due, no flush, and the
   block in this CPU's indirect-branch cache for the new state. The helper then
   resumes there instead of leaving (a hundred thousand round trips a second). */
void *hv_fast_resume(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    int knob = hv_knob[HV_K_FASTEXC];
    if (hv_no_fast_resume || !m->chain || m->trace || m->log >= 2 || !p || cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2 || cpu->halted || cpu->off) { if (m->stats_interval && p) p->hot.fr_fail[0]++; return NULL; }
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) || __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED)) {
        if (m->stats_interval) p->hot.fr_fail[1]++;
        return NULL;
    }
    if ((p->irq_line && !(cpu->daif & HV_PSTATE_I)) || (p->fiq_line && !(cpu->daif & HV_PSTATE_F))) { if (m->stats_interval) p->hot.fr_fail[2]++; return NULL; }
    if (cpu->timer_due && mach_absolute_time() >= cpu->timer_due) {
        if (m->stats_interval) p->hot.fr_fail[3]++;
        /* The dispatcher looks at the timer every 64th entry, or when asked. Not asked, it came back here time and
           again before the interrupt was raised (on the iPad ~6000 trips a second for ~650 timer interrupts). */
        if (knob & HV_FASTEXC_DUE) __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    uint32_t flags = hv_block_flags(cpu);
    int kernel = flags & HV_BLOCK_EL1;
    uint64_t va = cpu->pc;
    if ((int)((va >> 55) & 1) != kernel || (va & 3)) return NULL;
    uint64_t tag = va ^ hv_ijc_salt_of(cpu, va, kernel);
    uint64_t *ent = p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
    void *code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    int found = code != NULL;
    if (found && hv_anyva(m, va, flags)) { /* not through its entry words: x15 is not the tag here */
        cpu->page_va = va & ~HV_PAGE_OFF;
        code = (uint32_t *)code + HV_ANYVA_ENTRY;
    }
    if (!code) code = hv_ijc_resolve(cpu, va, flags); /* made already but not cached: cache it */
    if (code) {
        /* A block found in the hash may be one another CPU just wrote, and this one must not run what it fetched
           before. One in this CPU's own cache got there through an ISB (here, in hv_ijc_thunk or in hv_enter). */
        if (!found || !(knob & HV_FASTEXC_EXC)) __asm__ volatile("isb" ::: "memory");
        cpu->exit_reason = HV_EXIT_BRANCH;
        if (m->stats_interval) p->hot.fast_resumes++;
    } else if (m->stats_interval) p->hot.fr_fail[4]++;
    return code;
}

/* CNTV_TVAL, CNTV_CTL and CNTV_CVAL at EL1: 1 if done, or 0 (nothing changed) if the write moves the timer's
   interrupt line, which is the GIC's business. The rest is what write_reg and hv_timer_update do. */
static int timer_reg(HvCpu *cpu, uint32_t insn) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    uint32_t op2 = (insn >> 5) & 7, rt = insn & 0x1f;
    uint64_t now = mach_absolute_time(), vnow = now - cpu->cntvoff;
    if ((insn >> 21) & 1) { /* MRS */
        uint64_t v = op2 == 0 ? (uint32_t)(cpu->cntv_cval - vnow)
                   : op2 == 1 ? (cpu->cntv_ctl & 3) | ((cpu->cntv_ctl & 1) && vnow >= cpu->cntv_cval ? 4 : 0) : cpu->cntv_cval;
        if (rt != 31) cpu->x[rt] = v;
        return 1;
    }
    if (!m->timer_tick || !p->ppi_level || (cpu->cntp_ctl & 1)) return 0;
    uint64_t v = rt == 31 ? 0 : cpu->x[rt], cval = cpu->cntv_cval, ctl = cpu->cntv_ctl;
    if (op2 == 0) cval = vnow + (uint64_t)(int64_t)(int32_t)v;
    else if (op2 == 1) ctl = v & 3;
    else cval = v;
    int on = (ctl & 3) == 1, fired = on && vnow >= cval;
    if (__atomic_load_n(&p->ppi_level[HV_PPI_VTIMER], __ATOMIC_RELAXED) != fired ||
        __atomic_load_n(&p->ppi_level[HV_PPI_PTIMER], __ATOMIC_RELAXED)) return 0;
    cpu->cntv_cval = cval;
    cpu->cntv_ctl = ctl;
    cpu->timer_due = on && !fired ? cval + cpu->cntvoff : 0;
    /* As after any MSR (irq_check in sysreg.c): something pending and not masked leaves at the block's end. */
    if ((p->irq_line && !(cpu->daif & HV_PSTATE_I)) || (p->fiq_line && !(cpu->daif & HV_PSTATE_F))) {
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
        if (m->stats_interval) m->stats.kick_src[4]++;
    }
    return 1;
}

uint64_t hv_light(HvCpu *cpu, const HvHelperInfo *info) {
    HvMachine *m = cpu->m;
    uint32_t op = info->op & HV_OP_MASK, insn = info->insn;
    if (m->trace || m->log >= 2 || !cpu->pc_state) return HV_LIGHT_FULL;
    if (op == HV_OP_MRS || op == HV_OP_MSR) {
        if (!timer_reg(cpu, insn)) return HV_LIGHT_FULL;
        if (m->stats_interval) {
            cpu->pc_state->hot.helper[op]++;
            hv_reg_hist[(insn >> 5) & 0xffff] += op == HV_OP_MRS ? 1 : 1ull << 32;
        }
        return HV_LIGHT_DONE;
    }
    if (m->stats_interval) cpu->pc_state->hot.helper[op]++;
    if (op == HV_OP_ERET) hv_eret(cpu);
    else hv_take_exception(cpu, HV_EXC_SYNC, HV_EC_SVC64 << 26 | 1u << 25 | ((insn >> 5) & 0xffff), 0, 0, info->pc + (info->op & HV_OP_ANYVA ? cpu->page_va : 0) + 4);
    void *code = hv_fast_resume(cpu);
    return code ? (uint64_t)(uintptr_t)code : HV_LIGHT_LEAVE;
}
