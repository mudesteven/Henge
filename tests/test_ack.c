// A CPU waiting for another's acknowledgement (hv_cpu_sync) is not live meanwhile, so a TLBI of another CPU's need not wait
// for it: that one posts its request and goes on once it sees it not live. So when the waiting one is live again, it must
// find every such request before it goes on in its block (the rest of which may come from a page the TLBI was of). The
// two sides are a store then a load each (tlb_live then req_seq; req_seq then tlb_live): both loads may not miss.
//
// cpu 0 does what a TLBI's helper does with nothing to wait for (hv_cpu_sync with a CPU that has acknowledged already),
// over and over; another thread posts requests to it and waits for each (hv_cpu_sync, as a TLBI of its own does). Each
// time cpu 0 is back from its wait, every request the other thread was done waiting for must have been acknowledged.
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "machine.h"

static HvMachine m;
static HvCpu cpus[3];
static _Atomic int stop;
static _Atomic uint64_t done_seq; /* the last request the poster was done waiting for */

static void *poster(void *arg) {
    (void)arg;
    uint64_t n = 0;
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
        uint64_t seq = hv_cpu_post(&cpus[0], 0);
        hv_cpu_sync(NULL, &cpus[0], seq);
        atomic_store_explicit(&done_seq, seq, memory_order_release);
        n++;
    }
    return (void *)(uintptr_t)n;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void) {
    double secs = getenv("SECS") ? atof(getenv("SECS")) : 0.5;
    setvbuf(stdout, NULL, _IONBF, 0);
    if (hv_machine_init(&m, 1 << 20)) return 1;
    for (uint32_t i = 0; i < 3; i++) hv_cpu_reset_index(&cpus[i], &m, i);
    HvPerCpu *p = cpus[0].pc_state, *other = cpus[2].pc_state;
    __atomic_store_n(&p->tlb_live, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&other->ack_seq, 1, __ATOMIC_SEQ_CST); /* cpu 2 has acknowledged: cpu 0's wait is over at once */
    __atomic_store_n(&other->tlb_live, 1, __ATOMIC_SEQ_CST);
    pthread_t th;
    pthread_create(&th, NULL, poster, NULL);
    uint64_t rounds = 0, missed = 0;
    double t0 = now(), end = t0 + secs;
    while (!(rounds & 1023) ? now() < end : 1) {
        hv_cpu_sync(&cpus[0], &cpus[2], 1);
        /* Back in its block: what the poster is done with must be done here too. */
        uint64_t done = atomic_load_explicit(&done_seq, memory_order_acquire);
        if (done > __atomic_load_n(&p->ack_seq, __ATOMIC_RELAXED)) {
            missed++;
            hv_cpu_process_requests(&cpus[0]); /* (catch up, or the next round counts it again) */
        }
        rounds++;
    }
    atomic_store(&stop, 1);
    __atomic_store_n(&p->tlb_live, 0, __ATOMIC_SEQ_CST); /* the poster's last wait is over */
    void *posted;
    pthread_join(th, &posted);
    double took = now() - t0;
    printf("  %.1fM waits, %.1fM requests in %.2f s: %llu requests done with that the waiting CPU had not seen%s\n",
           rounds / took / 1e6, (double)(uintptr_t)posted / took / 1e6, took, (unsigned long long)missed, missed ? "  FAIL" : "");
    printf("ack: %d failures\n", missed != 0);
    hv_machine_free(&m);
    return missed != 0;
}
