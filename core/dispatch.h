#ifndef HENGEVM_DISPATCH_H
#define HENGEVM_DISPATCH_H

#include "cpu.h"
#include "machine.h"

/* Runs translated code until the CPU halts, the test stop PC is reached, or
   something the dispatcher cannot handle happens. Returns the HV_EXIT_* reason. */
int hv_run(HvCpu *cpu);
/* Runs a single block (after interrupt checks). */
int hv_run_one(HvCpu *cpu);

/* Drops every translated block (the JIT region is reused from the start). Every CPU stopped. */
void hv_flush_blocks(HvMachine *m);
/* Takes back the oldest segment of the code cache (ring): drops the blocks there and undoes the exits chained into
   them; the rest stay. A full flush when there is no ring or it cannot make room. Every CPU stopped. */
void hv_evict_blocks(HvMachine *m);

/* The block to go on in after an exception or return (light.c), or NULL: to the dispatcher. */
void *hv_fast_resume(HvCpu *cpu);
extern uint64_t hv_reg_hist[65536]; /* --stats: see dispatch.c */

/* The HV_BLOCK_* state a block that runs now must have been translated for. */
static inline uint32_t hv_block_flags(const HvCpu *cpu) {
    uint32_t flags = cpu->el ? HV_BLOCK_EL1 : 0;
    if (cpu->el && cpu->spsel) flags |= HV_BLOCK_SPX;
    if (cpu->el && (cpu->pstate_extra & HV_PSTATE_PAN)) flags |= HV_BLOCK_PAN;
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    if (fpen == 0 || fpen == 2 || (fpen == 1 && cpu->el == 0)) flags |= HV_BLOCK_FPOFF;
    return flags;
}

void hv_enter(HvCpu *cpu, void *block);
/* While hv_run runs, the host FPCR/FPSR hold the guest's; these move them in and out. */
void hv_fp_enter(HvCpu *cpu);
void hv_fp_leave(HvCpu *cpu);

void hv_debug_el0_in_kernel(HvCpu *cpu, const char *what);

/* Parts of the dispatcher out of line, for HV_PHASES to tell apart (its known functions): the devices' and timers' turn
   (returns the next timer event); a block made, placed and published (lookup's slow side); an exit chained to its block;
   a wait for the translation lock another CPU holds. */
uint64_t hv_dispatch_tick(HvCpu *cpu);
HvBlock *hv_dispatch_make(HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, const uint32_t *code, uint32_t avail, HvRam *ram, uint64_t pg,
                          uint32_t gen, uint32_t h, uint64_t key, uint32_t j);
void hv_dispatch_chain(HvMachine *m, uint64_t *slot, HvBlock *b);
void hv_dispatch_lock_wait(HvMachine *m);

#endif
