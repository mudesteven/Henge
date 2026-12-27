/* The costs of a window of guest pages mapped in the host's address space (see mmu_bench.h). Nothing here is used by the
   machine. */
#include "mmu_bench.h"
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <sys/ucontext.h>
#include <unistd.h>

extern kern_return_t mach_memory_entry_ownership(mach_port_t entry, task_t owner, int ledger_tag, int ledger_flags); /* as vmapple.c: no public header */

#define PG 16384ull
#define THREADS 4
#define SAY(...) fprintf(stderr, "mmubench: " __VA_ARGS__)

static mach_timebase_info_data_t tb;
static double ns_since(uint64_t t0) { return (double)(mach_absolute_time() - t0) * tb.numer / tb.denom; }

static uint8_t *src, *win; /* the stand-in for guest RAM; the window */
static mach_port_t entry = MACH_PORT_NULL; /* src as a memory entry */
static int fd = -1;
static uint32_t npages, *perm; /* the page of src that window page i shows: scattered, as guest memory is */
static int failed;

static vm_address_t wat(uint32_t i) { return (vm_address_t)(win + i * PG); }

/* ---- one page, or n in a row ---- */

static int op_remap_n(uint32_t i, uint32_t from, uint32_t n, vm_prot_t prot) {
    vm_address_t to = wat(i);
    vm_prot_t cur, max;
    kern_return_t kr = vm_remap(mach_task_self(), &to, n * PG, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), (vm_address_t)(src + from * PG),
                                FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr == KERN_SUCCESS && prot != (VM_PROT_READ | VM_PROT_WRITE)) kr = vm_protect(mach_task_self(), to, n * PG, FALSE, prot);
    return kr;
}
static int op_entry_n(uint32_t i, uint32_t from, uint32_t n, vm_prot_t prot) {
    vm_address_t to = wat(i);
    return vm_map(mach_task_self(), &to, n * PG, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, entry, from * PG, FALSE, prot, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
}
static int op_remap(uint32_t i) { return op_remap_n(i, perm[i], 1, VM_PROT_READ | VM_PROT_WRITE); }
static int op_remap_ro(uint32_t i) { return op_remap_n(i, perm[i], 1, VM_PROT_READ); }
static int op_entry(uint32_t i) { return op_entry_n(i, perm[i], 1, VM_PROT_READ); }
static int op_file(uint32_t i) { return mmap(win + i * PG, PG, PROT_READ, MAP_SHARED | MAP_FIXED, fd, (off_t)(perm[i] * PG)) == MAP_FAILED ? errno : 0; }
static int op_ro(uint32_t i) { return vm_protect(mach_task_self(), wat(i), PG, FALSE, VM_PROT_READ); }
static int op_rw(uint32_t i) { return vm_protect(mach_task_self(), wat(i), PG, FALSE, VM_PROT_READ | VM_PROT_WRITE); }
static int op_none(uint32_t i) { return vm_protect(mach_task_self(), wat(i), PG, FALSE, VM_PROT_NONE); }
static int op_drop(uint32_t i) { return mmap(win + i * PG, PG, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED ? errno : 0; }
static int op_touch(uint32_t i) { return *(volatile uint64_t *)(win + i * PG) == perm[i] + 1ull ? 0 : -1; }
static int op_write(uint32_t i) { ((volatile uint64_t *)(win + i * PG))[1] = i; return 0; }
static int op_syscall(uint32_t i) { (void)i; return getppid() < 0; }

static void drop_all(void) {
    if (mmap(win, npages * PG, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) failed = 1;
}

/* ---- timing: `op` on every page, in 16 parts; the median part, and the least and the most ---- */

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static void run(const char *load, const char *what, int (*op)(uint32_t)) {
    double part[16];
    uint32_t each = npages / 16;
    int bad = 0;
    for (uint32_t p = 0; p < 16; p++) {
        uint64_t t0 = mach_absolute_time();
        for (uint32_t i = p * each; i < (p + 1) * each; i++) {
            int e = op(i);
            if (e && !bad) bad = e;
        }
        part[p] = ns_since(t0) / each;
    }
    qsort(part, 16, sizeof part[0], by_value);
    if (bad) {
        SAY("%s: %s FAILED (%d)\n", load, what, bad);
        failed = 1;
    } else SAY("%s: %-46s %8.0f ns a page (parts %.0f to %.0f)\n", load, what, (part[7] + part[8]) / 2, part[0], part[15]);
}

/* ---- faults ---- */

static struct sigaction old_bus, old_segv;
static _Thread_local int fault_mode; /* what this thread's next fault in the window does: 1 step over it, 2 allow the page and retry */
static atomic_uint faults;

static void on_fault(int sig, siginfo_t *info, void *ctx) {
    uint64_t at = (uint64_t)(uintptr_t)info->si_addr;
    if (!fault_mode || at - (uint64_t)(uintptr_t)win >= npages * PG) { /* not ours: whoever had it before takes the retry */
        sigaction(sig, sig == SIGBUS ? &old_bus : &old_segv, NULL);
        return;
    }
    atomic_fetch_add_explicit(&faults, 1, memory_order_relaxed);
    if (fault_mode == 1) ((ucontext_t *)ctx)->uc_mcontext->__ss.__pc += 4;
    else if (vm_protect(mach_task_self(), (vm_address_t)(at & ~(PG - 1)), PG, FALSE, VM_PROT_READ)) fault_mode = 0;
}

static int op_load(uint32_t i) { /* one instruction, so that stepping over it is pc + 4 */
    uint64_t v, a = wat(i);
    __asm__ volatile("ldr %0, [%1]" : "=r"(v) : "r"(a) : "memory");
    (void)v;
    return 0;
}

typedef struct { mach_msg_header_t h; uint8_t rest[1024]; } Msg;
static mach_port_t exc_port;
static void *exc_server(void *arg) { /* another thread answers: allow the page, retry. (EXCEPTION_DEFAULT with 64-bit codes: message 2405) */
    (void)arg;
    for (;;) {
        Msg m;
        struct { mach_msg_header_t h; NDR_record_t ndr; kern_return_t rc; } r;
        if (mach_msg(&m.h, MACH_RCV_MSG, 0, sizeof m, exc_port, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) != KERN_SUCCESS) return NULL;
        if (m.h.msgh_id != 2405) { /* the word to stop */
            mach_msg_destroy(&m.h);
            return NULL;
        }
        struct __attribute__((packed, aligned(4))) {
            mach_msg_header_t h; mach_msg_body_t body; mach_msg_port_descriptor_t thread, task;
            NDR_record_t ndr; exception_type_t exc; mach_msg_type_number_t n; int64_t code[2];
        } *q = (void *)&m;
        uint64_t at = (uint64_t)q->code[1];
        kern_return_t rc = KERN_FAILURE; /* not ours: goes on to the task's handler */
        if (at - (uint64_t)(uintptr_t)win < npages * PG) rc = vm_protect(mach_task_self(), (vm_address_t)(at & ~(PG - 1)), PG, FALSE, VM_PROT_READ);
        atomic_fetch_add_explicit(&faults, 1, memory_order_relaxed);
        r.h.msgh_bits = MACH_MSGH_BITS(MACH_MSGH_BITS_REMOTE(m.h.msgh_bits), 0);
        r.h.msgh_size = sizeof r;
        r.h.msgh_remote_port = m.h.msgh_remote_port, r.h.msgh_local_port = MACH_PORT_NULL;
        r.h.msgh_voucher_port = MACH_PORT_NULL, r.h.msgh_id = m.h.msgh_id + 100;
        r.ndr = q->ndr, r.rc = rc;
        m.h.msgh_remote_port = MACH_PORT_NULL; /* the reply takes it; the thread and task rights go */
        mach_msg_destroy(&m.h);
        mach_msg(&r.h, MACH_SEND_MSG, sizeof r, 0, MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
    }
}

static int traced(void) {
    struct kinfo_proc k;
    size_t n = sizeof k;
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
    return sysctl(mib, 4, &k, &n, NULL, 0) == 0 && (k.kp_proc.p_flag & P_TRACED);
}

static void check_faults(const char *what, uint32_t want) {
    uint32_t got = atomic_exchange(&faults, 0);
    if (got != want) SAY("%s: %u faults taken, %u expected\n", what, got, want), failed = 1;
}

static void bench_faults(void) {
    SAY("a debugger is %s\n", traced() ? "ATTACHED: faults may go through it" : "not attached");
    struct sigaction sa = {.sa_flags = SA_SIGINFO | SA_ONSTACK};
    sa.sa_sigaction = on_fault;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGBUS, &sa, &old_bus);
    sigaction(SIGSEGV, &sa, &old_segv);
    for (uint32_t i = 0; i < npages; i++)
        if (op_entry(i) || op_touch(i) || op_none(i)) failed = 1;
    atomic_store(&faults, 0);
    if (!failed) {
        fault_mode = 1;
        run("fault", "signal, step over the load", op_load);
        check_faults("signal, step", npages / 16 * 16);
        fault_mode = 2;
        run("fault", "signal, allow the page (1 protect), retry", op_load);
        check_faults("signal, retry", npages / 16 * 16);
        fault_mode = 0;
    }
    sigaction(SIGBUS, &old_bus, NULL);
    sigaction(SIGSEGV, &old_segv, NULL);
    if (failed) return;
    /* A Mach exception port for this thread alone, answered by another thread. */
    exception_mask_t masks[EXC_TYPES_COUNT];
    mach_port_t ports[EXC_TYPES_COUNT];
    exception_behavior_t behaviors[EXC_TYPES_COUNT];
    thread_state_flavor_t flavors[EXC_TYPES_COUNT];
    mach_msg_type_number_t n = EXC_TYPES_COUNT;
    pthread_t server;
    mach_port_t self = mach_thread_self();
    for (uint32_t i = 0; i < npages; i++) op_none(i);
    if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &exc_port) == KERN_SUCCESS &&
        mach_port_insert_right(mach_task_self(), exc_port, exc_port, MACH_MSG_TYPE_MAKE_SEND) == KERN_SUCCESS &&
        pthread_create(&server, NULL, exc_server, NULL) == 0) {
        kern_return_t kr = thread_swap_exception_ports(self, EXC_MASK_BAD_ACCESS, exc_port, (exception_behavior_t)(EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES),
                                                       THREAD_STATE_NONE, masks, &n, ports, behaviors, flavors);
        if (kr != KERN_SUCCESS) SAY("fault: a Mach exception port is refused: %s\n", mach_error_string(kr));
        else {
            run("fault", "Mach exception, allow the page, retry", op_load);
            check_faults("Mach exception", npages / 16 * 16);
            thread_set_exception_ports(self, EXC_MASK_BAD_ACCESS, MACH_PORT_NULL, EXCEPTION_DEFAULT, THREAD_STATE_NONE);
            for (mach_msg_type_number_t i = 0; i < n; i++) {
                thread_set_exception_ports(self, masks[i], ports[i], behaviors[i], flavors[i]);
                if (ports[i] != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), ports[i]);
            }
        }
        mach_msg_header_t stop = {.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0), .msgh_size = sizeof stop, .msgh_remote_port = exc_port, .msgh_id = 1};
        mach_msg(&stop, MACH_SEND_MSG, sizeof stop, 0, MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
        pthread_join(server, NULL);
        mach_port_deallocate(mach_task_self(), exc_port);
        mach_port_mod_refs(mach_task_self(), exc_port, MACH_PORT_RIGHT_RECEIVE, -1);
    }
    mach_port_deallocate(mach_task_self(), self);
}

/* ---- the address space ---- */

static uint64_t largest(uint64_t *at) { /* the biggest free piece, to 16 MB */
    uint64_t lo = 0, hi = 1ull << 42;
    while (hi - lo > 16ull << 20) {
        uint64_t mid = (lo + (hi - lo) / 2) & ~(PG - 1);
        void *p = mmap(NULL, mid, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) hi = mid;
        else munmap(p, mid), lo = mid, *at = (uint64_t)(uintptr_t)p;
    }
    return lo;
}

static void bench_space(void) {
    task_vm_info_data_t vi;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &c) == KERN_SUCCESS)
        SAY("space: addresses %#llx to %#llx, footprint %.0f MB\n", (unsigned long long)vi.min_address, (unsigned long long)vi.max_address, vi.phys_footprint / 1048576.0);
    void *held[24];
    uint64_t len[24], total = 0;
    int n = 0;
    while (n < 24) { /* nothing is touched, so this takes no memory */
        uint64_t at = 0, s = largest(&at);
        if (s < 256ull << 20) break;
        held[n] = mmap((void *)(uintptr_t)at, s, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (held[n] == MAP_FAILED) break;
        SAY("space: free piece %d: %llu MB at %p\n", n, (unsigned long long)(s >> 20), held[n]);
        len[n] = s, total += s, n++;
        if (total >= 1ull << 43) break;
    }
    SAY("space: %llu MB free in pieces of 256 MB or more\n", (unsigned long long)(total >> 20));
    while (n-- > 0) munmap(held[n], len[n]);
}

/* ---- the check in front of an access ---- */

/* A chain of loads through 512 pages, each address from the last load, so the check's latency shows; then the same with
   the addresses known beforehand, so its work does. The TLB form is the translator's (put_tlb_slot and on). */
typedef struct { uint64_t tag; int64_t addend; } Half;
static Half *soft;
#define CHAIN 512
#define TLB_AT(T, U, V) "ubfx " T ", " V ", #14, #14\n add " T ", %[soft], " T ", lsl #4\n ldr " U ", [" T "]\n sub " U ", " V ", " U "\n lsr " U ", " U ", #14\n cbnz " U ", 9f\n ldr " U ", [" T ", #8]\n"
#define WIN_AT(T, V) "sub " T ", " V ", %[lo]\n lsr " T ", " T ", #32\n cbnz " T ", 9f\n"

static void bench_checks(void) {
    const uint64_t lo = 0x180000000ull; /* the guest addresses are pretended: window page i is lo + i * 16 KB */
    uint32_t n = npages < CHAIN ? npages : CHAIN;
    for (uint32_t i = 0; i < 16384; i++) soft[i].tag = 0x8080808080808080ull;
    for (uint32_t i = 0; i < n; i++) {
        if (op_entry_n(i, perm[i], 1, VM_PROT_READ | VM_PROT_WRITE)) { failed = 1; return; }
        uint64_t va = lo + i * PG;
        soft[(va >> 14) & 16383].tag = va - 15;
        soft[(va >> 14) & 16383].addend = (int64_t)((uint64_t)(uintptr_t)win - lo);
        uint32_t to = (i * 165 + 13) % n; /* one ring through all when n is a power of two */
        *(uint64_t *)(win + i * PG + 64 + (i % 200) * 64) = lo + to * PG + 64 + (to % 200) * 64;
    }
    uint64_t add = (uint64_t)(uintptr_t)win - lo, first = lo + 64, count, v, t0;
    enum { LOOPS = 2000000 };
    double r[6];
    #define TIME(k, body) do { r[k] = 1e9; for (int rep = 0; rep < 5; rep++) { count = LOOPS; v = first; t0 = mach_absolute_time(); \
        __asm__ volatile("1:\n" body "subs %[c], %[c], #1\n b.ne 1b\n b 8f\n 9: brk #1\n 8:\n" \
            : [c] "+r"(count), [v] "+r"(v) : [soft] "r"(soft), [add] "r"(add), [lo] "r"(lo) : "x9", "x10", "x11", "cc", "memory"); \
        double d = ns_since(t0) / LOOPS; if (d < r[k]) r[k] = d; } } while (0)
    TIME(0, "ldr %[v], [%[v], %[add]]\n");
    TIME(1, WIN_AT("x9", "%[v]") "ldr %[v], [%[v], %[add]]\n");
    TIME(2, TLB_AT("x9", "x10", "%[v]") "ldr %[v], [%[v], x10]\n");
    #define FOUR(X) X X X X
    TIME(3, FOUR("ldr x11, [%[v], %[add]]\n"));
    TIME(4, FOUR(WIN_AT("x9", "%[v]") "ldr x11, [%[v], %[add]]\n"));
    TIME(5, FOUR(TLB_AT("x9", "x10", "%[v]") "ldr x11, [%[v], x10]\n"));
    SAY("check: a chain of loads over %u pages: none %.2f ns, window %.2f ns, TLB %.2f ns a load\n", n, r[0], r[1], r[2]);
    SAY("check: loads that do not wait for each other: none %.2f ns, window %.2f ns, TLB %.2f ns a load\n", r[3] / 4, r[4] / 4, r[5] / 4);
    drop_all();
}

/* ---- the whole ---- */

static atomic_int stop_spin;
static void *spin(void *arg) { /* another CPU running guest code: loads and stores all over guest memory */
    uint32_t x = (uint32_t)(uintptr_t)arg;
    while (!atomic_load_explicit(&stop_spin, memory_order_relaxed)) {
        x = x * 1664525u + 1013904223u;
        ((volatile uint64_t *)(src + (x >> 8) % npages * PG))[4] = x;
    }
    return NULL;
}

static void bench_pages(const char *load) {
    run(load, "a system call (getppid)", op_syscall);
    run(load, "map one page, vm_remap", op_remap);
    run(load, "first load of each", op_touch);
    run(load, "to read-only, vm_protect", op_ro);
    run(load, "to read-write, vm_protect", op_rw);
    run(load, "first store to each", op_write);
    run(load, "to no access, vm_protect", op_none);
    run(load, "unmap one page (mmap over it)", op_drop);
    run(load, "map one page read-only, vm_remap + vm_protect", op_remap_ro);
    drop_all();
    run(load, "map one page read-only, vm_map of an entry", op_entry);
    run(load, "first load of each", op_touch);
    run(load, "map it again over a used one", op_entry);
    uint64_t t0 = mach_absolute_time();
    drop_all();
    SAY("%s: empty the window, %u pages at once: %.0f us\n", load, npages, ns_since(t0) / 1e3);
    if (fd >= 0) {
        run(load, "map one page of a file, mmap", op_file);
        drop_all();
    }
}

static void bench_ranges(void) {
    for (uint32_t n = 4; n <= 1024 && n <= npages; n *= 4) {
        double map = 0, use = 0, prot = 0, drop = 0;
        uint32_t times = npages / n;
        for (uint32_t k = 0; k < times; k++) {
            uint64_t t0 = mach_absolute_time();
            if (op_entry_n(k * n, k * n, n, VM_PROT_READ)) failed = 1;
            map += ns_since(t0), t0 = mach_absolute_time();
            for (uint32_t i = 0; i < n && !failed; i++) (void)*(volatile uint64_t *)(win + (k * n + i) * PG);
            use += ns_since(t0), t0 = mach_absolute_time();
            vm_protect(mach_task_self(), wat(k * n), n * PG, FALSE, VM_PROT_NONE);
            prot += ns_since(t0), t0 = mach_absolute_time();
            if (mmap(win + k * n * PG, n * PG, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) failed = 1;
            drop += ns_since(t0);
        }
        SAY("range of %4u pages: map %.0f ns, first loads %.0f ns a page, no access %.0f ns, unmap %.0f ns\n", n, map / times, use / times / n, prot / times, drop / times);
    }
}

static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static void *fill_part(void *arg) {
    uint32_t t = (uint32_t)(uintptr_t)arg, each = npages / THREADS;
    pthread_mutex_lock(&gate); /* opened when all are made */
    pthread_mutex_unlock(&gate);
    for (uint32_t i = t * each; i < (t + 1) * each; i++)
        if (op_entry(i) || op_touch(i)) return (void *)1;
    return NULL;
}
static void bench_together(void) {
    pthread_t t[THREADS];
    int made = 0;
    pthread_mutex_lock(&gate);
    while (made < THREADS && pthread_create(&t[made], NULL, fill_part, (void *)(uintptr_t)made) == 0) made++;
    uint64_t t0 = mach_absolute_time();
    pthread_mutex_unlock(&gate);
    for (int i = 0; i < made; i++) {
        void *r = NULL;
        pthread_join(t[i], &r);
        if (r) failed = 1;
    }
    SAY("%d threads mapping and loading at once: %.0f ns a page for each of them\n", made, ns_since(t0) / (npages / THREADS));
    drop_all();
}

/* Many pages mapped, each its own piece of the app's map: does another one cost more, and does the kernel allow it? */
static void bench_many(void) {
    uint8_t *was = win;
    uint32_t cap = 65536;
    uint8_t *big;
    while ((big = mmap(NULL, cap * PG, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0)) == MAP_FAILED && cap > 8192) cap /= 2;
    if (big == MAP_FAILED) {
        SAY("many: no room\n");
        return;
    }
    win = big;
    uint32_t done = 0;
    for (uint32_t goal = 4096; goal <= cap; goal *= 2) {
        uint64_t t0 = mach_absolute_time();
        uint32_t from = done;
        int kr = 0;
        for (; done < goal && !kr; done++) kr = op_entry_n(done, perm[done % npages], 1, VM_PROT_READ);
        double map = ns_since(t0) / (done - from);
        t0 = mach_absolute_time();
        for (uint32_t i = from; i < done && !kr; i++) (void)*(volatile uint64_t *)(win + i * PG);
        SAY("many: with %u pages mapped: %.0f ns to map one more, %.0f ns its first load%s\n", done, map, ns_since(t0) / (done - from), kr ? " (REFUSED here)" : "");
        if (kr) break;
    }
    uint64_t t0 = mach_absolute_time();
    munmap(big, cap * PG);
    SAY("many: all of them unmapped in %.0f us\n", ns_since(t0) / 1e3);
    win = was;
}

/* Guest RAM as the app has it (vmapple.c, alloc_no_footprint), or plain memory where that is refused (a Mac). */
static int make_src(void) {
    memory_object_size_t size = npages * PG;
    vm_address_t at = 0;
    kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &size, 0, 0x020000 | 0x002000 | VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
    if (kr == KERN_SUCCESS) kr = mach_memory_entry_ownership(entry, TASK_NULL, 1, 1);
    int outside = kr == KERN_SUCCESS;
    if (!outside) {
        if (entry != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), entry);
        entry = MACH_PORT_NULL, size = npages * PG;
        kr = mach_make_memory_entry_64(mach_task_self(), &size, 0, 0x020000 | VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
    }
    if (kr == KERN_SUCCESS) kr = vm_map(mach_task_self(), &at, npages * PG, 0, VM_FLAGS_ANYWHERE, entry, 0, FALSE, VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) {
        SAY("no memory to map: %s\n", mach_error_string(kr));
        return -1;
    }
    src = (uint8_t *)at;
    SAY("%u pages, %s\n", npages, outside ? "outside the footprint, as guest RAM is" : "plain memory (outside the footprint is refused here)");
    return 0;
}

int hv_mmu_bench(unsigned pages) {
    static atomic_flag busy = ATOMIC_FLAG_INIT;
    if (atomic_flag_test_and_set(&busy)) return -1;
    mach_timebase_info(&tb);
    npages = pages ? pages & ~15u : 4096;
    if (npages < 64) npages = 64;
    if (npages > 16384) npages = 16384;
    failed = 0;
    bench_space();
    void *w = MAP_FAILED;
    perm = malloc(npages * sizeof *perm);
    soft = malloc(16384 * sizeof *soft);
    if (perm && soft && make_src() == 0) w = mmap(NULL, npages * PG, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (w == MAP_FAILED) failed = 1;
    else {
        win = w;
        uint32_t x = 1;
        for (uint32_t i = 0; i < npages; i++) perm[i] = i;
        for (uint32_t i = npages - 1; i > 0; i--) {
            x = x * 1664525u + 1013904223u;
            uint32_t j = (uint32_t)(((uint64_t)x * (i + 1)) >> 32), t = perm[i];
            perm[i] = perm[j], perm[j] = t;
        }
        for (uint32_t i = 0; i < npages; i++) *(uint64_t *)(src + i * PG) = i + 1ull; /* what op_touch looks for */
        char path[1024];
        const char *dir = getenv("TMPDIR");
        snprintf(path, sizeof path, "%s/mmubench.XXXXXX", dir && *dir ? dir : "/tmp");
        fd = mkstemp(path);
        if (fd >= 0) {
            unlink(path);
            if (ftruncate(fd, (off_t)(npages * PG)) != 0) close(fd), fd = -1;
        }
        if (fd < 0) SAY("no file to map: %s\n", strerror(errno));

        bench_pages("alone");
        pthread_t t[THREADS - 1];
        int made = 0;
        atomic_store(&stop_spin, 0);
        while (made < THREADS - 1 && pthread_create(&t[made], NULL, spin, (void *)(uintptr_t)(made + 1)) == 0) made++;
        bench_pages("3 busy threads");
        atomic_store(&stop_spin, 1);
        while (made-- > 0) pthread_join(t[made], NULL);
        bench_together();
        bench_ranges();
        bench_many();
        bench_checks();
        bench_faults(); /* last: it leaves the pages without access */
        munmap(win, npages * PG);
    }
    if (fd >= 0) close(fd);
    fd = -1;
    if (src) vm_deallocate(mach_task_self(), (vm_address_t)src, npages * PG);
    src = NULL, win = NULL;
    if (entry != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), entry);
    entry = MACH_PORT_NULL;
    free(perm);
    free(soft);
    SAY("%s\n", failed ? "FAILED" : "done");
    int rc = failed ? -1 : 0;
    atomic_flag_clear(&busy);
    return rc;
}
