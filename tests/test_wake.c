/* Wakeups between CPUs: tokens go round a ring of CPUs as IPIs, each CPU asleep in WFI until one arrives. A wakeup
   lost anywhere (hv_cpu_wake against wait_for_interrupt, the GIC, the kicker's rest) stops a token: the CPUs of the
   ring sleep 20 s at a time here, so nothing but the wakeup gets it going again. */
#include "dispatch.h"
#include "exception.h"
#include "gicv3.h"
#include "timer.h"

#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CPUS 5   /* CPU 0 only sleeps and is woken by a "device"; 1-4 are the ring */
#define TOKENS 3
#define CODE 0x10000ull
extern const char wake_program[], wake_program_end[];
static HvMachine m;
static HvCpu cpus[CPUS];
static HvGic *gic;
static _Atomic int stop_all;
static int failures;

static uint64_t tick(HvMachine *mm, HvCpu *c) { (void)mm; return hv_timer_update(gic, c); }
static void *run_cpu(void *c) { hv_run(c); return NULL; }

static void *device(void *unused) { /* wakes CPU 0 and pokes the others at odd moments */
    (void)unused;
    uint32_t r = 1;
    while (!atomic_load(&stop_all)) {
        r = r * 1664525u + 1013904223u;
        if (r >> 31) hv_machine_wake(&m);
        else hv_cpu_kick(&cpus[1 + (r >> 20) % (CPUS - 1)]);
        for (volatile uint32_t k = r >> 18 & 4095; k; k--) {}
    }
    return NULL;
}

static _Atomic uint64_t kicks, rests;
static void *kicker(void *unused) { /* as host/vm.c's, impatient */
    (void)unused;
    while (!atomic_load(&stop_all)) {
        usleep(50);
        if (hv_knob[HV_K_KICK_REST]) hv_kicker_rest(&m, &stop_all), rests++;
        hv_machine_kick_all(&m);
        kicks++;
    }
    return NULL;
}

static void round_trip(const char *name, int exact, int futex, int adapt, int narrow, int timers, int noise, double secs) {
    static uint8_t *ram;
    if (!ram) ram = aligned_alloc(16384, 32768);
    memset(ram, 0, 32768);
    memcpy(ram, wake_program, (size_t)(wake_program_end - wake_program));
    if (hv_machine_init(&m, 4 << 20)) exit(1);
    hv_knob[HV_K_WFI_EXACT] = exact, hv_knob[HV_K_WFI_FUTEX] = futex, hv_knob[HV_K_WFI_ADAPT] = adapt;
    hv_knob[HV_K_GIC_NARROW] = narrow, hv_knob[HV_K_WFI_CAP] = 20000, hv_knob[HV_K_KICK_REST] = 1;
    hv_machine_add_ram(&m, CODE, 32768, ram, 0);
    gic = hv_gicv3_create(&m, 0x10000000, 0x10010000);
    m.tick = m.timer_tick = tick;
    m.stats_interval = 1000000; /* count how waits ended */
    gic->ctlr = 3;
    _Atomic uint64_t *hops = (_Atomic uint64_t *)(void *)(ram + 16384);
    for (int i = 0; i < CPUS; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->pc = CODE;
        c->x[19] = 1ull << (i == CPUS - 1 ? 1 : i + 1);
        c->x[20] = CODE + 16384;
        c->x[21] = i & 1;
        c->x[22] = timers ? 0x3ff : 0;
        c->x[23] = i == 2 ? 300 : 0;
        for (int k = 0; k < 28; k++) gic->cpu[i].enabled[k] = gic->cpu[i].group[k] = 1;
    }
    atomic_store(&stop_all, 0);
    pthread_t t[CPUS], dev, kick;
    for (int i = 0; i < CPUS; i++) pthread_create(&t[i], NULL, run_cpu, &cpus[i]);
    pthread_create(&kick, NULL, kicker, NULL);
    if (noise) pthread_create(&dev, NULL, device, NULL);
    for (int k = 1; k <= TOKENS; k++) m.icc_write(&m, &cpus[0], 3 << 14 | 12 << 7 | 11 << 3 | 5, (uint64_t)k << 24 | 1u << k);
    uint64_t last[TOKENS + 1] = {0}, start = mach_absolute_time();
    int still[TOKENS + 1] = {0}, bad = 0;
    while (!bad && mach_absolute_time() - start < (uint64_t)(secs * 24e6)) {
        usleep(20000);
        for (int k = 1; k <= TOKENS; k++) {
            uint64_t h = atomic_load(&hops[k]);
            still[k] = h == last[k] ? still[k] + 1 : 0;
            last[k] = h;
            if (still[k] >= 150) bad = k; /* 3 s */
        }
    }
    hv_stats_collect(&m);
    printf("  %-34s %8.0fK hops/s; waits woken %llu, seen while watching %llu, stale %llu, without interrupt %llu%s\n", name,
           (double)(last[1] + last[2] + last[3]) / secs / 1e3, (unsigned long long)m.stats.wfi_end[3], (unsigned long long)m.stats.wfi_end[2],
           (unsigned long long)m.stats.wfi_end[1], (unsigned long long)m.stats.wfi_end[4], bad ? "  FAIL: a token stopped" : "");
    if (bad) {
        failures++;
        for (int i = 0; i < CPUS; i++)
            printf("    cpu %d: irq_line %d wake_pending %d active %d pc %llx\n", i, m.percpu[i].irq_line, m.percpu[i].wake_pending,
                   m.percpu[i].active, (unsigned long long)cpus[i].pc);
    }
    if (exact && !noise && m.stats.wfi_end[4] > 100) printf("  FAIL: wakeups without an interrupt\n"), failures++;
    atomic_store(&stop_all, 1);
    hv_kicker_go(&m);
    pthread_join(kick, NULL);
    if (noise) pthread_join(dev, NULL);
    hv_machine_halt(&m, HV_HALT_HOST);
    uint64_t h0 = mach_absolute_time();
    for (int i = 0; i < CPUS; i++) pthread_join(t[i], NULL);
    if (mach_absolute_time() - h0 > 24000000ull * 3) printf("  FAIL: a CPU slept through the halt\n"), failures++;
    hv_machine_free(&m);
    free(gic);
}

/* A CPU that runs without ever leaving its block must still be kicked: the kicker's rest ends when it starts. */
static void kicker_wakes(void) {
    static uint32_t *code;
    code = aligned_alloc(16384, 16384);
    code[0] = 0x14000000; /* b . */
    int bad = 0;
    for (int round = 0; round < 300 && !bad; round++) {
        if (hv_machine_init(&m, 4 << 20)) exit(1);
        hv_machine_add_ram(&m, CODE, 16384, code, 1);
        hv_cpu_reset_index(&cpus[0], &m, 0);
        cpus[0].pc = CODE;
        atomic_store(&stop_all, 0);
        kicks = rests = 0;
        pthread_t kick, t;
        pthread_create(&kick, NULL, kicker, NULL);
        usleep((useconds_t)(round * 7 % 300));
        pthread_create(&t, NULL, run_cpu, &cpus[0]);
        uint64_t t0 = mach_absolute_time();
        while (!m.percpu[0].active && mach_absolute_time() - t0 < 24000000) usleep(20);
        uint64_t k0 = kicks;
        t0 = mach_absolute_time();
        while (kicks < k0 + 3 && mach_absolute_time() - t0 < 12000000) usleep(50); /* its rest is 1 s at most */
        bad = kicks < k0 + 3;
        atomic_store(&stop_all, 1);
        hv_kicker_go(&m);
        pthread_join(kick, NULL);
        hv_machine_halt(&m, HV_HALT_HOST);
        pthread_join(t, NULL);
        hv_machine_free(&m);
    }
    if (bad) printf("  FAIL: the kicker rested while a CPU ran\n"), failures++;
    free(code);
}

int main(void) {
    double secs = getenv("HV_WAKE_SECS") ? atof(getenv("HV_WAKE_SECS")) : 0.4;
    for (int timers = 0; timers < 2; timers++)
        for (int noise = 0; noise < 2; noise++)
            for (int k = 0; k < 6; k++) {
                static const int set[6][4] = {{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 1}, {1, 1, 0, 1}, {1, 1, 40, 1}, {1, 0, 40, 1}};
                char name[80];
                snprintf(name, sizeof name, "%s%s%s%s%s%s", set[k][0] ? "exact " : "", set[k][1] ? "futex " : "cond ", set[k][2] ? "adapt " : "",
                         set[k][3] ? "narrow " : "", timers ? "timers " : "", noise ? "noise" : "");
                round_trip(name, set[k][0], set[k][1], set[k][2], set[k][3], timers, noise, secs);
            }
    kicker_wakes();
    printf("Wakeups: %d failures\n", failures);
    return failures != 0;
}
