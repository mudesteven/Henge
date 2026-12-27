/* The window measurement (host/mmu_bench.c) runs through on few pages, with every mapping and fault checked. */
#include "mmu_bench.h"
#include <stdio.h>

int main(void) {
    int rc = hv_mmu_bench(256);
    printf("mmu_bench: %s\n", rc ? "FAIL" : "ok");
    return rc != 0;
}
