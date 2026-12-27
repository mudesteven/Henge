#ifndef HENGEVM_MEMSTAT_H
#define HENGEVM_MEMSTAT_H

#include "machine.h"

/* HV_MEMSTAT=1 (measuring): every load and store of translated user code counted by the page it goes to, so by region, and
   how many a page gets from its first fill until a TLBI ends its mapping: what a window of pages mapped for the host's MMU
   (host/mmu_bench.c) would gain and how often it would be filled. While on, translated code has 7 more instructions an access and no
   groups, sites or stack page (each access must find its TLB entry to be counted): slower, but the counts are exact but
   for what the helper does (a page's last bytes, devices) and DC ZVA. Off: translated code is as it was.

   Each CPU has a counter beside each EL0 TLB entry, for loads and for stores (HvCpu.memstat is how far from the entry).
   C adds what they moved to the page's record when the entry changes hands, the page's life ends, or a report is due. */
#define HV_MEMSTAT_WORDS 7
void hv_memstat_setup(HvMachine *m); /* every CPU stopped: as HV_MEMSTAT says now */
void hv_memstat_cpu(HvCpu *cpu);     /* after its reset */
/* The entry at code of table 0 now maps va's page: after a walk, or (restore) one kept from before a process switch. */
void hv_memstat_fill(HvCpu *cpu, uint32_t code, uint64_t va, uint64_t pa, int w, int x, int ng);
void hv_memstat_restore(HvCpu *cpu, uint32_t code, uint64_t va);
void hv_memstat_tlbi(HvCpu *cpu, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt); /* the guest's, once */
void hv_memstat_report(HvMachine *m, uint64_t ms); /* the stats line's part; ms: since the last */

enum { HV_MR_NONE, HV_MR_SHARED_RO, HV_MR_SHARED_OWN, HV_MR_SHARED_RW, HV_MR_PROG_RO, HV_MR_PROG_RW, HV_MR_STACK, HV_MR_HEAP, HV_MR_OTHER_RO, HV_MR_JIT, HV_MR_COUNT };
/* Tests: accesses counted so far in a region (loads, stores), and lives of its pages that ended. */
void hv_memstat_get(HvMachine *m, int region, uint64_t *loads, uint64_t *stores, uint64_t *ended);
/* Tests: % of a busy process's (which: 0 the busiest, 1 the next) heap, program-writable and stack accesses that went to its best
   one or two pieces of 512 MB, or 1 GB, of addresses. */
int hv_memstat_cover(HvMachine *m, int which, int pieces, int gb);

#endif
