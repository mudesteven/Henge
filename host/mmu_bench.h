#ifndef HENGEVM_MMU_BENCH_H
#define HENGEVM_MMU_BENCH_H

/* Measuring: what it would cost to let the host's MMU do translated code's address checks (guest pages mapped into a
   window of the app's address space, a fault for the rest). Prints lines starting "mmubench:" to stderr and gives back
   everything it took. Run it with no machine running. pages: how many 16 KB pages to work on (0: 4096, 64 MB).
   0, or -1 if it could not run or a check of the mapped data failed. */
int hv_mmu_bench(unsigned pages);

#endif
