// HV_STACK: the stack's page is kept with its addend outside the TLB. What takes the page away must take that too: here the
// page tables change under a program using its stack, by this CPU (every kind of flush) and by another running at the same time.
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"

#define PT 0x80000000ull
#define RAM 0x90000000ull
#define PAGE 16384u
#define VA 0x40000000ull /* page 0: code; 1, 2: the stack's and the one below it as mapped now; 3, 4: RAM pages to map there */
#define VEC 0x600000000ull
#define AP_RW (1u << 6)
#define AP_RO (3u << 6)

static HvMachine m;
static HvCpu cpus[2];
static uint8_t *pt, *ram;
static int failures;

static _Atomic uint64_t *pte(uint32_t page) { return (_Atomic uint64_t *)(void *)pt + 6144 + (VA >> 14 & 0x7ff) + page; }
static uint64_t desc(uint32_t ram_page, uint32_t ap) { return (RAM + ram_page * PAGE) | 3 | 3u << 8 | 1u << 10 | 1u << 11 | ap; } /* nG */

static void check(int ok, const char *what) {
    if (!ok) printf("  FAIL %s\n", what), failures++;
}

static void setup(void) {
    memset(pt, 0, 5 * PAGE), memset(ram, 0, 8 * PAGE);
    if (hv_machine_init(&m, 16 << 20)) exit(1);
    if (hv_knob[HV_K_HOT] > 0) hv_knob[HV_K_HOT] = -1; /* this is about what only hot code has: all of it at once */
    hv_knob[HV_K_REGIONS] = 64, hv_knob[HV_K_STACK] = !getenv("NO_STACK");
    hv_machine_add_ram(&m, PT, 5 * PAGE, pt, 0);
    hv_machine_add_ram(&m, RAM, 8 * PAGE, ram, 0);
    hv_flush_blocks(&m);
    uint64_t *t = (uint64_t *)pt;
    t[VA >> 47] = (PT + PAGE) | 3;
    t[2048 + (VA >> 36 & 0x7ff)] = (PT + 2 * PAGE) | 3;
    t[4096 + (VA >> 25 & 0x7ff)] = (PT + 3 * PAGE) | 3;
    memcpy(pt + 4 * PAGE, pt, PAGE); /* another root, the same tables below */
    atomic_store(pte(0), desc(0, AP_RW)), atomic_store(pte(1), desc(2, AP_RW)), atomic_store(pte(2), desc(1, AP_RW));
    for (int i = 0; i < 2; i++) {
        HvCpu *c = &cpus[i];
        hv_cpu_reset_index(c, &m, (uint32_t)i);
        c->mpidr = 0x80000000u | (uint32_t)i;
        c->cpacr_el1 = 3u << 20, c->mair_el1 = 0xff;
        c->tcr_el1 = 16 | 2u << 14 | 1u << 23 | 5ull << 32;
        c->ttbr0_el1 = PT;
        c->sctlr_el1 |= 1 | 1u << 2 | 1u << 12;
        c->vbar_el1 = VEC;
        hv_tlb_flush(c);
    }
    m.stop_pc = VEC + 0x400;
}

/* Runs from VA + at at EL0 to its SVC or a fault; returns the exception's class. */
static uint32_t go(uint32_t at, uint64_t sp) {
    HvCpu *c = &cpus[0];
    c->el = 0, c->daif = 0, c->spsel = 0, c->sp = sp, c->pc = VA + at;
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL run returned %d\n", r), failures++;
    return (uint32_t)(c->esr_el1 >> 26);
}

static uint64_t word(uint32_t page, uint32_t off) { uint64_t v; memcpy(&v, ram + page * PAGE + off, 8); return v; }

static void one_cpu(void) {
    setup();
    uint32_t *c = (uint32_t *)ram;
    c[0] = 0xa90007e0; /* stp x0, x1, [sp] */
    c[1] = 0xa9010fe2; /* stp x2, x3, [sp, #16] */
    c[2] = 0xf94003e4; /* ldr x4, [sp] */
    c[3] = 0xf9400fe5; /* ldr x5, [sp, #24] */
    c[4] = 0xd4000001; /* svc #0 */
    c[8] = 0xf85f83e4; /* ldur x4, [sp, #-8] */
    c[9] = 0xf85fc3e5; /* ldur x5, [sp, #-4]: across the page's start */
    c[10] = 0xd4000001;
    HvCpu *cpu = &cpus[0];
    uint64_t sp = VA + 2 * PAGE, n = 100;
    static const char *const how[] = {"hv_tlb_flush", "hv_tlb_flush_all", "hv_tlb_flush_va", "hv_tlb_flush_va_page", "hv_tlb_flush_user", "hv_tlb_flush_user_range",
                                      "hv_tlbi_drop_remote_va", "hv_tlbi_drop_remote_range", "hv_tlb_switch_user"};
    for (int k = 0; k < 9; k++) {
        for (int to = 0; to < 3; to++) { /* another page, read-only, nothing */
            char what[96];
            snprintf(what, sizeof what, "%s, the page then %s", how[k], to == 0 ? "another" : to == 1 ? "read-only" : "unmapped");
            atomic_store(pte(2), desc(1, AP_RW));
            hv_tlb_flush(cpu);
            for (int i = 0; i < 4; i++) cpu->x[i] = ++n;
            for (int i = 0; i < 2; i++) check(go(0, sp) == 0x15, what); /* the second with the page kept */
            check(cpu->stack_page == sp >> 14 && word(1, 0) == n - 3 && cpu->x[4] == n - 3 && cpu->x[5] == n, "the stack's page is kept");
            uint64_t was = n;
            if (k == 8) { /* the other address space has its own tables from the root on */
                uint64_t *t = (uint64_t *)pt;
                static uint8_t *more;
                if (!more) more = aligned_alloc(PAGE, 4 * PAGE), hv_machine_add_ram(&m, 0xa0000000ull, 4 * PAGE, more, 0);
                memset(more, 0, 4 * PAGE);
                uint64_t *u = (uint64_t *)more;
                memset(t + 4 * 2048, 0, PAGE);
                t[4 * 2048 + (VA >> 47)] = 0xa0000000ull | 3;
                u[VA >> 36 & 0x7ff] = (0xa0000000ull + PAGE) | 3;
                u[2048 + (VA >> 25 & 0x7ff)] = (0xa0000000ull + 2 * PAGE) | 3;
                memcpy(u + 4096, t + 6144, PAGE);
                u[4096 + (VA >> 14 & 0x7ff) + 2] = to == 0 ? desc(3, AP_RW) : to == 1 ? desc(1, AP_RO) : 0;
                uint64_t old = cpu->ttbr0_el1, now = (PT + 4 * PAGE) | 1ull << 48;
                cpu->ttbr0_el1 = now;
                hv_tlb_switch_user(cpu, old, now);
                hv_ijc_switch(cpu);
            } else {
                atomic_store(pte(2), to == 0 ? desc(3, AP_RW) : to == 1 ? desc(1, AP_RO) : 0);
                switch (k) {
                case 0: hv_tlb_flush(cpu); break;
                case 1: hv_tlb_flush_all(cpu); break;
                case 2: hv_tlb_flush_va(cpu, sp); break;
                case 3: hv_tlb_flush_va_page(cpu, sp, 0); break;
                case 4: hv_tlb_flush_user(cpu); break;
                case 5: hv_tlb_flush_user_range(cpu, sp - PAGE, 2 * PAGE); break;
                case 6: case 7: { /* this CPU had an entry, so it is one to wait for */
                    int wait = 0;
                    check((k == 6 ? hv_tlbi_drop_remote_va(cpu, sp, 0, &wait) : hv_tlbi_drop_remote_range(cpu, sp - PAGE, 2, 0, &wait)) == 1 && (wait & HV_DROP_WAIT), what);
                    hv_tlbi_drop_over(cpu, wait);
                    break;
                }
                }
            }
            for (int i = 0; i < 4; i++) cpu->x[i] = ++n;
            uint32_t ec = go(0, sp);
            check(ec == (to ? 0x24u : 0x15u), what);
            check(word(1, 0) == was - 3 && word(1, 24) == was, what); /* the old page as it was */
            if (!to) check(word(3, 0) == n - 3 && word(3, 24) == n && cpu->x[4] == n - 3, what);
            if (k == 8) { /* and back */
                uint64_t old = cpu->ttbr0_el1;
                cpu->ttbr0_el1 = PT;
                hv_tlb_switch_user(cpu, old, PT);
                hv_ijc_switch(cpu);
                check(go(0, sp) == 0x15 && word(1, 0) == n - 3, "back in the first address space");
            }
        }
    }
    /* The page becoming code: writes to it must be seen from then on, by either way the entry is found. */
    for (int k = 0; k < 2; k++) {
        atomic_store(pte(2), desc(1, AP_RW));
        hv_tlb_flush(cpu);
        go(0, sp), go(0, sp);
        check(cpu->stack_page == sp >> 14, "the page to become code is kept");
        HvRam *r = NULL;
        for (int i = 0; i < m.nram; i++) if (m.ram[i].pa == RAM) r = &m.ram[i];
        if (k) hv_tlb_protect_code(cpu, ram + PAGE);
        else check(hv_tlb_protect_code_page(cpu, r, 1) != 0, "a write entry was hinted");
        check(cpu->stack_page == HV_TLB_INVALID, "a page that becomes code is no longer kept");
    }
    /* Just below the kept page: the page below, which is elsewhere in memory. */
    atomic_store(pte(2), desc(1, AP_RW));
    hv_tlb_flush(cpu);
    uint64_t below = 0x1122334455667788ull, above = 0x99aabbccddeeff00ull;
    memcpy(ram + 2 * PAGE + PAGE - 8, &below, 8), memcpy(ram + PAGE, &above, 8);
    memset(ram + PAGE - 16, 0x55, 16); /* what is below it in memory */
    for (int i = 0; i < 3; i++) {
        go(0, sp + 64); /* the first after a flush only fills the TLB */
        check(go(0, sp + 64) == 0x15 && cpu->stack_page == sp >> 14, "the upper page is kept");
        check(go(32, sp) == 0x15 && cpu->x[4] == below && cpu->x[5] == (below >> 32 | above << 32), "accesses below the kept page and across its start");
    }
    hv_machine_free(&m);
}

/* One CPU stores numbers off its stack; the other moves the stack's page back and forth between two pages of memory and,
   after the TLBI, looks for numbers that still arrive in the old one. */
static void *run_cpu(void *c) {
    int r = hv_run(c);
    if (r != HV_EXIT_HALT) printf("  FAIL cpu %u: run returned %d, esr %llx far %llx\n", ((HvCpu *)c)->index, r, (unsigned long long)((HvCpu *)c)->esr_el1, (unsigned long long)((HvCpu *)c)->far_el1), exit(1);
    return NULL;
}

static void two_cpus(double secs) {
    setup();
    uint32_t *c = (uint32_t *)ram, n = 0;
    c[n++] = 0x91000400; /* add x0, x0, #1 */
    for (uint32_t i = 0; i < 6; i++) c[n++] = 0xa9000000u | (2 * i) << 15 | 0u << 10 | 31u << 5; /* stp x0, x0, [sp, #16 * i] */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    c = (uint32_t *)(ram + 4 * PAGE), n = 0; /* at EL1. x0: the PTE, x1, x2: its values, x3, x4: the pages they map, x5: the TLBI's operand, x6: results */
    c[n++] = 0xf9000001;                    /* str x1, [x0] */
    c[n++] = 0xd5033b9f;                    /* dsb ish */
    c[n++] = 0xd5088325;                    /* tlbi vae1is, x5 */
    c[n++] = 0xd5033b9f;                    /* dsb ish */
    c[n++] = 0xf9400087;                    /* ldr x7, [x4]: the page it was */
    c[n++] = 0xd2801908;                    /* movz x8, #200 */
    c[n++] = 0xd1000508;                    /* sub x8, x8, #1 */
    c[n++] = 0xb5ffffe8;                    /* cbnz x8, .-4 */
    c[n++] = 0xf9400089;                    /* ldr x9, [x4] */
    c[n++] = 0xeb07013f;                    /* cmp x9, x7 */
    c[n++] = 0xf94000ca;                    /* ldr x10, [x6] */
    c[n++] = 0x9a8a054a;                    /* cinc x10, x10, ne */
    c[n++] = 0xf90000ca;                    /* str x10, [x6]: numbers that came late */
    c[n++] = 0xf94004ca;                    /* ldr x10, [x6, #8] */
    c[n++] = 0x9100054a;                    /* add x10, x10, #1 */
    c[n++] = 0xf90004ca;                    /* str x10, [x6, #8]: moves */
    c[n++] = 0xaa0103eb, c[n++] = 0xaa0203e1, c[n++] = 0xaa0b03e2; /* swap x1, x2 */
    c[n++] = 0xaa0303eb, c[n++] = 0xaa0403e3, c[n++] = 0xaa0b03e4; /* swap x3, x4 */
    c[n] = 0x14000000u | ((0u - n) & 0x3ffffff), n++;
    /* The mover's own mappings, for EL1 only: code at VA + 8 pages, both pages at 9 and 10, results at 11, the last table at 12. */
    uint64_t k = 3 | 3u << 8 | 1u << 10 | 1ull << 54;
    atomic_store(pte(8), (RAM + 4 * PAGE) | 3 | 3u << 8 | 1u << 10 | 2u << 6);
    atomic_store(pte(9), (RAM + PAGE) | k), atomic_store(pte(10), (RAM + 3 * PAGE) | k), atomic_store(pte(11), (RAM + 5 * PAGE) | k);
    atomic_store(pte(12), (PT + 3 * PAGE) | k);
    cpus[0].el = 0, cpus[0].daif = 0, cpus[0].spsel = 0, cpus[0].pc = VA, cpus[0].sp = VA + 2 * PAGE;
    cpus[1].pc = VA + 8 * PAGE, cpus[1].x[0] = VA + 12 * PAGE + ((VA >> 14 & 0x7ff) + 2) * 8;
    cpus[1].x[1] = desc(3, AP_RW), cpus[1].x[2] = desc(1, AP_RW);
    cpus[1].x[3] = VA + 10 * PAGE, cpus[1].x[4] = VA + 9 * PAGE;
    cpus[1].x[5] = (VA + 2 * PAGE) >> 12, cpus[1].x[6] = VA + 11 * PAGE;
    m.stop_pc = ~0ull;
    pthread_t th[2];
    for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_cpu, &cpus[i]);
    usleep((useconds_t)(secs * 1e6));
    hv_machine_halt(&m, HV_HALT_HOST);
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    uint64_t late = word(5, 0), moves = word(5, 8), stored = cpus[0].x[0];
    printf("  stack page moved %llu times under %llu runs of stores, %llu numbers came late\n", (unsigned long long)moves, (unsigned long long)stored, (unsigned long long)late);
    check(moves > 100 && stored > 100 && !late, "stores in a page after the TLBI that took it away");
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pt = aligned_alloc(PAGE, 5 * PAGE), ram = aligned_alloc(PAGE, 8 * PAGE);
    one_cpu();
    two_cpus(getenv("SECS") ? atof(getenv("SECS")) : 2);
    printf("stack page: %d failures\n", failures);
    return failures != 0;
}
