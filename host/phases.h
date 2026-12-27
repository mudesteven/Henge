#ifndef HENGEVM_PHASES_H
#define HENGEVM_PHASES_H

#include "machine.h"

/* HV_PHASES=N (measuring, needs the stats lines; "knob HV_PHASES N" turns it on and off as the Mac runs): N times a second (1:
   1000) each guest CPU's thread is stopped for a moment and what it is doing found from its PC and its callers, so that each
   stats line comes with a table of where all of the CPUs' time went, and what each event of a kind cost. Off: nothing runs,
   and nothing is ever recorded by the CPUs themselves. */
void hv_phases_report(HvMachine *m, const HvStats *now, const HvStats *last, double dt); /* with each stats line; starts and stops it too */
/* Tests: samples so far, and the kind a host PC in our own code is taken for (its name, or NULL). */
uint64_t hv_phases_samples(void);
const char *hv_phases_kind_at(const void *pc);

#endif
