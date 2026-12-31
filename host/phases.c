/* HV_PHASES, see phases.h. Nothing here needs symbols on the device: where functions start is in the app's own load
   commands (LC_FUNCTION_STARTS, which stripping keeps), and the functions that name a kind are looked up by address. */
#include "phases.h"
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <TargetConditionals.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

#include "dispatch.h"
#include "exception.h"
#include "memop.h"
#include "mmu.h"
#include "sysreg.h"
#include "translate.h"

uint64_t hv_light(HvCpu *cpu, const HvHelperInfo *info);
uint32_t hv_helper(HvCpu *cpu, const HvHelperInfo *info);
extern void hv_helper_entry(void), hv_helper_thunk(void), hv_chain_thunk(void), hv_ijc_thunk(void), hv_xjump_thunk(void), hv_group_thunk(void), hv_short_chain(void), hv_short_xjump(void), hv_exit(void), hv_xjump_thunk_g(void), hv_short_xjump_g(void);

enum {
    IDLE,
    USER_CODE, USER_MEM, USER_CHECK, USER_REGS, USER_GLUE, KERN_CODE, KERN_MEM, KERN_CHECK, KERN_REGS, KERN_GLUE, /* translated code, by what the word is */
    REFILL, IJC, EXC, SWITCH, TLBI, REQUESTS, SLOW, SYSREG, WFE, FETCH, TRANSLATE, INVALIDATE, THUNK, DISPATCH, TICK, MAKE, CHAIN, TRLOCK, SLEEP, OTHER, /* C, running */
    W_ACK, W_FLUSH, W_LOCK, /* not running: waiting for something of ours */
    KINDS
};
static const char *const names[KINDS] = {
    "asleep in WFI, or off",
    "user code: the guest's own instructions", "user code: loads and stores themselves", "user code: address checks", "user code: guest registers kept in memory", "user code: branches out, other glue",
    "kernel code: the guest's own instructions", "kernel code: loads and stores themselves", "kernel code: address checks", "kernel code: guest registers kept in memory", "kernel code: branches out, other glue",
    "TLB refill (light)", "branch-cache fill", "exceptions, returns, timer registers (light)", "process switch", "TLBI: done here and for other CPUs", "TLBI: asked by other CPUs", "slow loads and stores, devices", "system registers, by the full helper", "WFE",
    "dispatcher: finding the page of the next block", "translating", "code pages: dropping translations", "saving and loading registers around C", "dispatcher: the rest",
    "dispatcher: timers and devices (ticks)", "dispatcher: making a block, besides translating", "dispatcher: chaining an exit", "dispatcher: waiting for the translation lock",
    "going to sleep and waking up", "other",
    "waiting: another CPU's TLBI ack", "waiting: everyone to stop for a code-cache flush", "waiting: a lock"};

/* A function of ours that says what its callees are for. The innermost one on the stack counts. */
static const struct { const void *fn; int kind; } known[] = {
    {(const void *)hv_tlb_refill, REFILL}, {(const void *)hv_group_refill, REFILL}, {(const void *)hv_ijc_resolve, IJC}, {(const void *)hv_ijc_fill_at, IJC}, {(const void *)hv_ijc_fill_entered, IJC}, {(const void *)hv_ijc_fill_checked, IJC}, {(const void *)hv_ijc_thunk, IJC},
    {(const void *)hv_light, EXC}, {(const void *)hv_take_exception, EXC}, {(const void *)hv_eret, EXC}, {(const void *)hv_fast_resume, EXC}, {(const void *)hv_exception_insn, EXC}, {(const void *)hv_check_interrupts, EXC},
    {(const void *)hv_tlb_switch_user, SWITCH}, {(const void *)hv_ijc_switch, SWITCH},
    {(const void *)hv_sysreg_sys, TLBI}, {(const void *)hv_tlbi_apply, TLBI}, {(const void *)hv_tlbi_drop_remote_va, TLBI}, {(const void *)hv_tlbi_drop_remote_range, TLBI},
    {(const void *)hv_cpu_process_requests, REQUESTS}, {(const void *)hv_cpu_sync, W_ACK},
    {(const void *)hv_mem_emulate, SLOW}, {(const void *)hv_sysreg_mrs, SYSREG}, {(const void *)hv_sysreg_msr, SYSREG},
    {(const void *)hv_mmu_fetch, FETCH}, {(const void *)hv_translate_emit, TRANSLATE}, {(const void *)hv_translate_place, TRANSLATE}, {(const void *)hv_translate_commit_slots, TRANSLATE},
    {(const void *)hv_invalidate_code, INVALIDATE}, {(const void *)hv_tlb_protect_code_page, INVALIDATE}, {(const void *)hv_evict_blocks, INVALIDATE}, {(const void *)hv_flush_blocks, INVALIDATE},
    {(const void *)hv_enter, THUNK}, {(const void *)hv_exit, THUNK}, {(const void *)hv_helper_entry, THUNK}, {(const void *)hv_helper_thunk, THUNK}, {(const void *)hv_chain_thunk, THUNK}, {(const void *)hv_xjump_thunk, THUNK}, {(const void *)hv_group_thunk, THUNK}, {(const void *)hv_short_chain, THUNK}, {(const void *)hv_short_xjump, THUNK}, {(const void *)hv_xjump_thunk_g, THUNK}, {(const void *)hv_short_xjump_g, THUNK},
    {(const void *)hv_run, DISPATCH}, {(const void *)hv_run_one, DISPATCH}, {(const void *)hv_helper, DISPATCH},
    {(const void *)hv_dispatch_tick, TICK}, {(const void *)hv_dispatch_make, MAKE}, {(const void *)hv_dispatch_chain, CHAIN}, {(const void *)hv_dispatch_lock_wait, TRLOCK}};
#define NKNOWN (sizeof known / sizeof known[0])

static uintptr_t image, *starts; /* our image, and where its functions start (offsets, rising) */
static uint32_t nstarts;
static int8_t *kind_of_start;    /* by index in starts: its kind, or -1 */

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; /* the counts: the sampler takes it with no thread stopped */
static uint64_t count[KINDS], samples, cost_ticks;
#define TOPS 512
static struct { uintptr_t start; uint32_t kind, n; const char *name; } tops[TOPS]; /* by function and kind, C only */
static _Atomic int rate;
static HvMachine *_Atomic machine;
/* What "not idle" was in the host's terms, to tell its kinds of waiting apart (reported after the table), by category
   (HOST_*): from the thread's run state (thread_basic_info), whether HV_HOT's kicker held it then for a look (hot_held)
   and whether it was suspended (suspend_count; a suspended thread is "waiting" to the host); and whether its pc was in
   translated code. Also the functions the ones not running were in; and, between two samples of a thread running or
   ready both times, the CPU time it had against the time that passed: the rest it was ready but on no core (or briefly
   asleep or stopped between them, this sampler's own stops too). */
enum { HOST_READY, HOST_HELD, HOST_SUSPENDED, HOST_WAITING, HOST_UNINT, HOST_OTHER, HOSTS };
static const char *const host_names[HOSTS] = {"ready", "held for a HOT look", "suspended or stopped", "waiting", "waiting uninterruptibly", "other"};
static uint64_t by_state[HOSTS][2], ready_wall_us, ready_cpu_us;
static __typeof__(tops[0]) state_tops[TOPS]; /* kind: HOST_* */
static double last_state[HOSTS], last_no_core; /* the last report's, for tests */

static int read_starts(void) {
    Dl_info info;
    if (!dladdr((const void *)hv_phases_report, &info)) return -1;
    image = (uintptr_t)info.dli_fbase;
    const struct mach_header_64 *h = (const void *)image;
    const struct linkedit_data_command *fs = NULL;
    uint64_t text = 0, link_va = 0, link_off = 0;
    const struct load_command *lc = (const void *)(h + 1);
    for (uint32_t i = 0; i < h->ncmds; i++, lc = (const void *)((const char *)lc + lc->cmdsize)) {
        if (lc->cmd == LC_FUNCTION_STARTS) fs = (const void *)lc;
        if (lc->cmd != LC_SEGMENT_64) continue;
        const struct segment_command_64 *s = (const void *)lc;
        if (!strcmp(s->segname, "__TEXT")) text = s->vmaddr;
        if (!strcmp(s->segname, "__LINKEDIT")) link_va = s->vmaddr, link_off = s->fileoff;
    }
    if (!fs || !fs->datasize) return -1;
    const uint8_t *p = (const uint8_t *)(image + (link_va - text) + (fs->dataoff - link_off)), *e = p + fs->datasize;
    starts = malloc(fs->datasize * sizeof *starts);
    if (!starts) return -1;
    uint64_t at = 0;
    while (p < e && *p) { /* each the distance from the one before, ULEB128 */
        uint64_t d = 0;
        for (int sh = 0; p < e; sh += 7) {
            d |= (uint64_t)(*p & 0x7f) << sh;
            if (!(*p++ & 0x80)) break;
        }
        starts[nstarts++] = at += d;
    }
    return nstarts ? 0 : -1;
}
static int start_of(uintptr_t pc) { /* index of the function pc is in, or -1: not ours */
    if (pc < image || !nstarts) return -1;
    uintptr_t off = pc - image;
    if (off < starts[0] || off > starts[nstarts - 1] + (1u << 20)) return -1;
    uint32_t lo = 0, hi = nstarts - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi + 1) / 2;
        if (starts[mid] <= off) lo = mid;
        else hi = mid - 1;
    }
    return (int)lo;
}
static int setup(void) { /* 1: ready */
    static int done;
    if (done) return done > 0;
    done = -1;
    if (read_starts() != 0 || !(kind_of_start = malloc(nstarts))) {
        fprintf(stderr, "phases: cannot tell our functions apart; off\n");
        return 0;
    }
    memset(kind_of_start, -1, nstarts);
    for (uint32_t i = 0; i < NKNOWN; i++) {
        int s = start_of((uintptr_t)known[i].fn);
        if (s >= 0 && starts[s] == (uintptr_t)known[i].fn - image) kind_of_start[s] = (int8_t)known[i].kind;
        else fprintf(stderr, "phases: function %u of the list has no start of its own; its time goes to its neighbours\n", i);
    }
    done = 1;
    return 1;
}

/* What a word of translated code is there for, from the registers it uses: x28 is the HvCpu, x6, x7 and x15 the
   translator's scratch (operands.h). A guess for the few words that look like the guest's. */
static int word_kind(uint32_t w) {
    uint32_t rd = w & 31, rn = w >> 5 & 31;
#define SCRATCH(r) ((r) == 6 || (r) == 7 || (r) == 15)
    if ((w & 0x0a000000) == 0x08000000) { /* loads and stores */
        if ((w & 0x3b000000) == 0x18000000) return USER_GLUE; /* literal: a constant or an exit's slot */
        uint32_t off = (w >> 10 & 0xfff) << 3;
        int x_imm = (w & 0xff800000) == 0xf9000000;
        if (rn == 28) return x_imm && off < HV_CPU_X(31) ? USER_REGS : x_imm && off >= HV_CPU_SITES && off < HV_CPU_TLB ? USER_CHECK : USER_GLUE;
        if (x_imm && SCRATCH(rn) && (off == HV_CPU_TLB || off == HV_CPU_TLB + 8)) return USER_CHECK;
        if (x_imm && SCRATCH(rn) && (off == (HV_CPU_KLINEAR & 0xfff) || off == (HV_CPU_KLINEAR & 0xfff) + 8)) return USER_CHECK; /* HV_KLINEAR (and a few grouped accesses there) */
        return USER_MEM;
    }
    if ((w & 0x7c000000) == 0x14000000 || (w & 0xfe000000) == 0xd6000000) return USER_GLUE; /* B, BR, RET: between blocks */
    if ((w & 0x7e000000) == 0x34000000) return SCRATCH(rd) ? USER_CHECK : USER_CODE; /* CBZ, CBNZ */
    if (((w & 0x1c000000) == 0x10000000 || (w & 0x0e000000) == 0x0a000000) && SCRATCH(rd)) return USER_CHECK; /* arithmetic into scratch */
    return USER_CODE;
#undef SCRATCH
}

#define DEPTH 32
typedef struct {
    int state, el, active, waiting, stw, in_jit, n;
    uint32_t word;
    uintptr_t at[DEPTH]; /* pc, lr, then each frame's return address */
} Sample;

/* The thread is stopped: only copy (it may hold any lock there is). */
static int look(HvMachine *m, int i, thread_act_t th, uintptr_t lo, uintptr_t hi, Sample *s) {
    HvCpu *cpu = m->cpus[i];
    HvPerCpu *p = &m->percpu[i];
    arm_thread_state64_t st;
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(th, ARM_THREAD_STATE64, (thread_state_t)&st, &n) != KERN_SUCCESS) return -1;
    uintptr_t pc = (uintptr_t)arm_thread_state64_get_pc(st), base = (uintptr_t)m->jit.base;
    s->el = (int)cpu->el, s->active = p->active, s->stw = m->stw_active;
    s->waiting = p->cond_waiting || p->wake_pending == HV_WAKE_ASLEEP;
    s->n = 0, s->in_jit = pc >= base && pc < base + m->jit.capacity * 4;
    s->at[s->n++] = pc;
    if (s->in_jit) {
        s->word = *(const volatile uint32_t *)(pc + (uintptr_t)m->jit.rw_diff);
        return 0;
    }
    const uintptr_t mask = 0x00007fffffffffffull; /* the system's libraries sign return addresses */
    s->at[s->n++] = (uintptr_t)arm_thread_state64_get_lr(st) & mask;
    uintptr_t fp = (uintptr_t)arm_thread_state64_get_fp(st);
    while (s->n < DEPTH && fp >= lo && fp + 16 <= hi && !(fp & 7)) { /* a guest x29 is not in our stack, or harmless */
        const uintptr_t *f = (const uintptr_t *)fp;
        s->at[s->n++] = f[1] & mask;
        if (f[0] <= fp) break;
        fp = f[0];
    }
    return 0;
}

static int classify(const Sample *s, int *fn) {
    *fn = -1;
    if (s->in_jit) return word_kind(s->word) + (s->el ? KERN_CODE - USER_CODE : 0);
    int kind = -1;
    for (int i = 0; i < s->n && kind < 0; i++) {
        int f = start_of(i ? s->at[i] - 4 : s->at[i]); /* a return address: the call before it */
        if (f < 0) continue;
        if (*fn < 0) *fn = f;
        kind = kind_of_start[f];
    }
    if (kind < 0) kind = OTHER;
    if (s->state != TH_STATE_RUNNING) {
        if (s->waiting) return IDLE;
        return kind == W_ACK ? W_ACK : s->stw ? W_FLUSH : W_LOCK;
    }
    if (kind == W_ACK) return W_ACK; /* it spins before it sleeps */
    if (!s->active && (kind == DISPATCH || kind == OTHER)) return s->stw ? W_FLUSH : SLEEP;
    return kind;
}

static void tally(__typeof__(tops[0]) *tab, uintptr_t start, uint32_t key) { /* mu held */
    uint32_t h = ((uint32_t)start >> 2) * 2654435761u % TOPS;
    for (int t = 0; t < 32; t++, h = (h + 1) % TOPS) {
        if (tab[h].n && (tab[h].start != start || tab[h].kind != key)) continue;
        tab[h].start = start, tab[h].kind = key, tab[h].n++;
        break;
    }
}

static void *sampler(void *unused) {
    (void)unused;
    pthread_setname_np("henge phases");
    uint32_t x = 1;
    static struct { thread_act_t th; uintptr_t lo, hi; uint64_t wall, cpu; int ready; } seen[HV_MAX_CPUS];
    for (;;) {
        int hz = atomic_load(&rate);
        if (hz <= 0) {
            usleep(100000);
            continue;
        }
        x = x * 1664525u + 1013904223u; /* not in step with the 1 ms kicker */
        uint32_t period = 1000000u / (uint32_t)hz;
        usleep(period / 2 + (uint32_t)(((uint64_t)x * period) >> 32));
        HvMachine *m = atomic_load(&machine);
        if (!m) continue;
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < m->ncpus; i++) {
            thread_act_t th = m->percpu[i].thread;
            if (!th || !m->cpus[i]) continue;
            if (seen[i].th != th) { /* its stack */
                pthread_t pt = pthread_from_mach_thread_np(th);
                if (!pt) continue;
                seen[i].hi = (uintptr_t)pthread_get_stackaddr_np(pt), seen[i].lo = seen[i].hi - pthread_get_stacksize_np(pt), seen[i].th = th;
                seen[i].ready = 0;
            }
            Sample s;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
            if (thread_info(th, THREAD_BASIC_INFO, (thread_info_t)&ti, &n) != KERN_SUCCESS) continue;
            s.state = ti.run_state; /* before it is stopped, which changes it */
            int held = __atomic_load_n(&m->percpu[i].hot_held, __ATOMIC_RELAXED);
            int host = held ? HOST_HELD : ti.run_state == TH_STATE_RUNNING ? HOST_READY : ti.suspend_count || ti.run_state == TH_STATE_STOPPED ? HOST_SUSPENDED
                     : ti.run_state == TH_STATE_WAITING ? HOST_WAITING : ti.run_state == TH_STATE_UNINTERRUPTIBLE ? HOST_UNINT : HOST_OTHER;
            uint64_t wall = mach_absolute_time() / 24, cpu = (uint64_t)ti.user_time.seconds * 1000000 + (uint64_t)ti.user_time.microseconds +
                                                              (uint64_t)ti.system_time.seconds * 1000000 + (uint64_t)ti.system_time.microseconds;
            if (thread_suspend(th) != KERN_SUCCESS) continue;
            int ok = look(m, i, th, seen[i].lo, seen[i].hi, &s) == 0;
            thread_resume(th);
            if (!ok) continue;
            int fn, k = classify(&s, &fn);
            int ready = k != IDLE && k != SLEEP && s.state == TH_STATE_RUNNING;
            pthread_mutex_lock(&mu);
            samples++, count[k]++;
            if (k != IDLE) {
                by_state[host][s.in_jit]++;
                if (host != HOST_READY && fn >= 0) tally(state_tops, starts[fn], (uint32_t)host);
            }
            if (ready && seen[i].ready && wall > seen[i].wall && cpu >= seen[i].cpu && cpu - seen[i].cpu <= wall - seen[i].wall + 1000)
                ready_wall_us += wall - seen[i].wall, ready_cpu_us += cpu - seen[i].cpu;
            if (k != IDLE && fn >= 0) tally(tops, starts[fn], (uint32_t)k);
            pthread_mutex_unlock(&mu);
            seen[i].wall = wall, seen[i].cpu = cpu, seen[i].ready = ready;
        }
        pthread_mutex_lock(&mu);
        cost_ticks += mach_absolute_time() - t0;
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

void hv_phases_last_states(double state[HV_PHASES_HOSTS], double *no_core) {
    memcpy(state, last_state, sizeof last_state);
    *no_core = last_no_core;
}

uint64_t hv_phases_samples(void) {
    pthread_mutex_lock(&mu);
    uint64_t n = samples;
    pthread_mutex_unlock(&mu);
    return n;
}
const char *hv_phases_kind_at(const void *pc) {
    int f = setup() ? start_of((uintptr_t)pc) : -1;
    return f < 0 || kind_of_start[f] < 0 ? NULL : names[kind_of_start[f]];
}

static int by_count(const void *a, const void *b) {
    const __typeof__(tops[0]) *x = a, *y = b;
    return x->n < y->n ? 1 : x->n > y->n ? -1 : 0;
}

/* The guest CPUs' threads: seconds they ran, in user mode and in the host's kernel. */
static void cpu_time(HvMachine *m, double *user, double *sys) {
    *user = *sys = 0;
    for (int i = 0; i < m->ncpus; i++) {
        thread_basic_info_data_t ti;
        mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
        if (!m->percpu[i].thread || thread_info(m->percpu[i].thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &n) != KERN_SUCCESS) continue;
        *user += ti.user_time.seconds + ti.user_time.microseconds / 1e6, *sys += ti.system_time.seconds + ti.system_time.microseconds / 1e6;
    }
}

/* How short of memory the host is, our task's part and the whole device's: a page touched again after iOS compressed it
   (or swapped it out, iPadOS's swap) is a fault, and a thread may wait out the rest of the system's paging there
   ("waiting" or "waiting uninterruptibly" above). Rates are since the last report with this line. */
static struct {
    int ok;
    double footprint_mb, compressed_mb, available_mb, task_decompressions, task_faults, task_pageins;
    double free_mb, compressor_mb, compressor_holds_mb, decompressions, compressions, swapins, swapouts;
    int pressure;
} mem;
static void memory_line(void) {
    static uint64_t d0, c0, si0, so0, t0;
    static uint32_t td0, tf0, tp0;
    static int had;
    task_vm_info_data_t vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    int have_vi = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS;
    int have_dec = have_vi && n >= TASK_VM_INFO_REV5_COUNT;
    task_events_info_data_t ev;
    mach_msg_type_number_t ne = TASK_EVENTS_INFO_COUNT;
    int have_ev = task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)&ev, &ne) == KERN_SUCCESS;
    vm_statistics64_data_t hs;
    mach_msg_type_number_t nh = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    int have_hs = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&hs, &nh) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    vm_size_t page = vm_kernel_page_size;
    int level = -1;
    size_t ln = sizeof level;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &ln, NULL, 0) != 0) level = -1;
    uint64_t t = mach_absolute_time();
    double mb = 1.0 / (1 << 20), per = had && t > t0 ? 24e6 / (double)(t - t0) : 0; /* 24 MHz */
    t0 = t;
    mem.ok = have_vi;
    mem.footprint_mb = have_vi ? vi.phys_footprint * mb : 0, mem.compressed_mb = have_vi ? vi.compressed * mb : 0;
    mem.available_mb = -1;
#if TARGET_OS_IPHONE
    mem.available_mb = os_proc_available_memory() * mb;
#endif
    mem.task_decompressions = have_dec && had ? (uint32_t)((uint32_t)vi.decompressions - td0) * per : 0;
    mem.task_faults = have_ev && had ? (uint32_t)((uint32_t)ev.faults - tf0) * per : 0;
    mem.task_pageins = have_ev && had ? (uint32_t)((uint32_t)ev.pageins - tp0) * per : 0;
    mem.free_mb = have_hs ? (double)hs.free_count * page * mb : 0;
    mem.compressor_mb = have_hs ? (double)hs.compressor_page_count * page * mb : 0;
    mem.compressor_holds_mb = have_hs ? (double)hs.total_uncompressed_pages_in_compressor * page * mb : 0;
    mem.decompressions = have_hs && had ? (hs.decompressions - d0) * per : 0, mem.compressions = have_hs && had ? (hs.compressions - c0) * per : 0;
    mem.swapins = have_hs && had ? (hs.swapins - si0) * per : 0, mem.swapouts = have_hs && had ? (hs.swapouts - so0) * per : 0;
    mem.pressure = level;
    if (have_dec) td0 = (uint32_t)vi.decompressions;
    if (have_ev) tf0 = (uint32_t)ev.faults, tp0 = (uint32_t)ev.pageins;
    if (have_hs) d0 = hs.decompressions, c0 = hs.compressions, si0 = hs.swapins, so0 = hs.swapouts;
    had = 1;
    fprintf(stderr, "phases: memory: ours %.0f MB (%.0f MB of it compressed), %.0f pages/s decompressed%s, faults %.0f/s, page-ins %.0f/s; available before iOS closes us ",
            mem.footprint_mb, mem.compressed_mb, mem.task_decompressions, have_dec ? "" : " (not told)", mem.task_faults, mem.task_pageins);
    if (mem.available_mb >= 0) fprintf(stderr, "%.0f MB", mem.available_mb);
    else fprintf(stderr, "(not told)");
    fprintf(stderr, "; the device: free %.0f MB, the compressor %.0f MB holding %.0f MB, pages/s decompressed %.0f compressed %.0f swapped in %.0f out %.0f; pressure level %d (1 normal, 2 warning, 4 critical)\n",
            mem.free_mb, mem.compressor_mb, mem.compressor_holds_mb, mem.decompressions, mem.compressions, mem.swapins, mem.swapouts, mem.pressure);
}

/* HV_MEM_MAP=1: where our memory is, by what holds it: in memory, and in the compressor or swap (MB). From the stats thread
   every report; mincore walks every page of each (some 6 GB on a phone: a few ms). */
static void map_add(uint64_t part[2], const void *p, size_t n) {
    uint64_t r, c;
    if (p && !hv_mem_count(p, n, &r, &c)) part[0] += r, part[1] += c;
}
static void memory_map_line(HvMachine *m) {
    static const char *const name[8] = {"code cache", "block records", "exit records", "machine (block hash, CPU caches)",
                                        "indirect-branch caches", "CPUs (TLBs)", "guest RAM", "guest RAM, other"};
    uint64_t part[8][2] = {{0}};
#define ADD(k, p, n) map_add(part[k], (p), (n))
    ADD(0, m->jit.base, m->jit.capacity * sizeof(uint32_t));
    ADD(1, m->blocks, (size_t)m->max_blocks * sizeof *m->blocks);
    size_t ns = m->max_slots;
    ADD(2, m->slots, ns * sizeof *m->slots), ADD(2, m->slot_site, ns * sizeof *m->slot_site), ADD(2, m->slot_stub, ns * sizeof *m->slot_stub);
    ADD(2, m->slot_cond, ns * sizeof *m->slot_cond), ADD(2, m->slot_xa, ns * sizeof *m->slot_xa), ADD(2, m->slot_xpa, ns * sizeof *m->slot_xpa);
    ADD(2, m->slot_xnext, ns * sizeof *m->slot_xnext), ADD(2, m->slot_xprev, ns * sizeof *m->slot_xprev), ADD(2, m->slot_tseg, ns * sizeof *m->slot_tseg);
    ADD(2, m->slot_tprev, ns * sizeof *m->slot_tprev), ADD(2, m->slot_tnext, ns * sizeof *m->slot_tnext), ADD(2, m->slot_free, ns * sizeof *m->slot_free);
    ADD(3, m, sizeof *m);
    for (int i = 0; i < HV_MAX_CPUS; i++) ADD(4, m->percpu[i].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES);
    for (int i = 0; i < m->ncpus; i++) ADD(5, m->cpus[i], sizeof *m->cpus[i]);
    for (int i = 0; i < m->nram; i++) ADD(m->main_ram == &m->ram[i] ? 6 : 7, m->ram[i].host, m->ram[i].size);
#undef ADD
    fprintf(stderr, "phases: memory by part (MB in memory / compressed or swapped):");
    for (int k = 0; k < 8; k++) fprintf(stderr, "%s %s %.0f / %.0f", k ? ";" : "", name[k], part[k][0] / 1048576.0, part[k][1] / 1048576.0);
    task_vm_info_data_t vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS && n >= TASK_VM_INFO_REV5_COUNT)
        fprintf(stderr, "; the task's ledgers: internal %.0f, compressed %.0f, reusable %.0f, graphics %.0f / %.0f, media %.0f / %.0f, purgeable %.0f / %.0f",
                vi.internal / 1048576.0, vi.compressed / 1048576.0, vi.reusable / 1048576.0, vi.ledger_tag_graphics_footprint / 1048576.0,
                vi.ledger_tag_graphics_footprint_compressed / 1048576.0, vi.ledger_tag_media_footprint / 1048576.0, vi.ledger_tag_media_footprint_compressed / 1048576.0,
                vi.ledger_purgeable_nonvolatile / 1048576.0, vi.ledger_purgeable_novolatile_compressed / 1048576.0);
    fprintf(stderr, "\n");
}

void hv_phases_last_memory(double *footprint_mb, double *task_decompressions_per_s, double *device_decompressions_per_s, int *pressure) {
    *footprint_mb = mem.ok ? mem.footprint_mb : -1, *task_decompressions_per_s = mem.task_decompressions;
    *device_decompressions_per_s = mem.decompressions, *pressure = mem.pressure;
}

void hv_phases_report(HvMachine *m, const HvStats *now, const HvStats *last, double dt) {
    static int on;
    static double user0, sys0, all0;
    int hz = hv_knob[HV_K_PHASES] <= 0 ? 0 : hv_knob[HV_K_PHASES] == 1 ? 1000 : hv_knob[HV_K_PHASES] > 4000 ? 4000 : hv_knob[HV_K_PHASES];
    if (!hz && !on) return;
    if (!setup()) return;
    static __typeof__(tops[0]) top[TOPS], stop[TOPS];
    uint64_t c[KINDS], n, ticks, st[HOSTS][2], rw, rc;
    pthread_mutex_lock(&mu);
    memcpy(c, count, sizeof c), memcpy(top, tops, sizeof top), memcpy(st, by_state, sizeof st), memcpy(stop, state_tops, sizeof stop);
    n = samples, ticks = cost_ticks, rw = ready_wall_us, rc = ready_cpu_us;
    memset(count, 0, sizeof count), memset(tops, 0, sizeof tops), memset(by_state, 0, sizeof by_state), memset(state_tops, 0, sizeof state_tops);
    samples = cost_ticks = ready_wall_us = ready_cpu_us = 0;
    pthread_mutex_unlock(&mu);
    double user, sys, all;
    struct rusage ru;
    cpu_time(m, &user, &sys);
    getrusage(RUSAGE_SELF, &ru);
    all = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
    if (on && n) {
#define PER_S(f) ((double)(now->f - last->f) / dt)
        double each[KINDS] = {0}; /* events a second of the kinds that are made of them */
        each[REFILL] = PER_S(refills), each[IJC] = PER_S(ijc_light) + PER_S(ijc_fills), each[EXC] = PER_S(exceptions) + PER_S(fast_resumes);
        each[SWITCH] = PER_S(stash_saves), each[TLBI] = PER_S(helper[HV_OP_SYS]), each[SLOW] = PER_S(helper[HV_OP_MEM]);
        each[SYSREG] = PER_S(helper[HV_OP_MRS]) + PER_S(helper[HV_OP_MSR]), each[FETCH] = each[DISPATCH] = PER_S(blocks);
        each[TRANSLATE] = PER_S(translated_insns), each[SLEEP] = PER_S(wfi), each[W_ACK] = PER_S(syncs), each[REQUESTS] = PER_S(kick_src[0]);
        each[MAKE] = PER_S(translations), each[CHAIN] = PER_S(chained), each[TRLOCK] = PER_S(tr_waits);
#undef PER_S
        static const char *const what[KINDS] = {[REFILL] = "refill", [IJC] = "fill", [EXC] = "exception or resume", [SWITCH] = "switch", [TLBI] = "TLBI", [SLOW] = "access", [SYSREG] = "register",
                                                [FETCH] = "dispatch", [DISPATCH] = "dispatch", [TRANSLATE] = "instruction", [SLEEP] = "WFI", [W_ACK] = "wait", [REQUESTS] = "request",
                                                [MAKE] = "block", [CHAIN] = "exit", [TRLOCK] = "wait"};
        double cpus = m->ncpus * 100.0, busy = (double)(n - c[IDLE]), per = cpus / n; /* one sample, in % of one CPU */
        if (busy < 1) busy = 1;
        fprintf(stderr, "phases: %llu samples of %d CPUs (%.0f us for all of them); busy %.0f%% of %.0f%%; iOS ran them %.0f%% (%.0f%% in its kernel), the app's other threads %.0f%%\n",
                (unsigned long long)n, m->ncpus, ticks / 24.0 / ((double)n / m->ncpus), busy * per, cpus, 100 * (user + sys - user0 - sys0) / dt, 100 * (sys - sys0) / dt,
                100 * (all - all0 - (user + sys - user0 - sys0)) / dt);
        fprintf(stderr, "phases:  %% of busy  %% of a CPU\n");
        double sum = 0;
        for (int k = 1; k < KINDS; k++) {
            if (!c[k]) continue;
            sum += 100 * c[k] / busy;
            fprintf(stderr, "phases: %9.1f%% %9.1f%%   %s", 100 * c[k] / busy, c[k] * per, names[k]);
            if (what[k] && each[k] > 0) fprintf(stderr, ": %.0f/s, %.0f ns each %s", each[k], c[k] * per * 1e7 / each[k], what[k]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "phases: %9.1f%% in all\n", sum);
        /* The rows split by what the host says the thread was doing (% of a CPU). */
        fprintf(stderr, "phases: not idle, by the host's thread state (%% of a CPU, in translated code):");
        for (int h = 0; h < HOSTS; h++) fprintf(stderr, "%s %s %.1f (%.1f)", h ? ";" : "", host_names[h], (st[h][0] + st[h][1]) * per, st[h][1] * per);
        fprintf(stderr, "; ready but on no core %.1f%% of the time between two samples running or ready (%.0f ms of %.0f)\n", rw ? 100.0 * (double)(rw - rc) / (double)rw : 0.0,
                (double)(rw - rc) / 1e3, (double)rw / 1e3);
        for (int h = 0; h < HOSTS; h++) last_state[h] = (st[h][0] + st[h][1]) * per;
        last_no_core = rw ? 100.0 * (double)(rw - rc) / (double)rw : 0.0;
        qsort(stop, TOPS, sizeof stop[0], by_count);
        fprintf(stderr, "phases: not running, in these functions (offset in the app):");
        for (int i = 0; i < 16 && stop[i].n; i++) {
            Dl_info info;
            const char *name = dladdr((const void *)(image + stop[i].start), &info) && info.dli_saddr == (void *)(image + stop[i].start) ? info.dli_sname : NULL;
            fprintf(stderr, "%s +%#lx%s%s %.1f [%s]", i ? ";" : "", (unsigned long)stop[i].start, name ? " " : "", name ? name : "", stop[i].n * per, host_names[stop[i].kind < HOSTS ? stop[i].kind : HOST_OTHER]);
        }
        fprintf(stderr, "\n");
        memory_line();
        if (hv_knob[HV_K_MEMMAP]) memory_map_line(m);
        qsort(top, TOPS, sizeof top[0], by_count);
        fprintf(stderr, "phases: most in these functions (offset in the app%s):", "");
        for (int i = 0; i < 16 && top[i].n; i++) {
            Dl_info info;
            const char *name = dladdr((const void *)(image + top[i].start), &info) && info.dli_saddr == (void *)(image + top[i].start) ? info.dli_sname : NULL;
            fprintf(stderr, "%s +%#lx%s%s %.1f%% [%s]", i ? ";" : "", (unsigned long)top[i].start, name ? " " : "", name ? name : "", 100 * top[i].n / busy, names[top[i].kind]);
        }
        fprintf(stderr, "\n");
    }
    user0 = user, sys0 = sys, all0 = all;
    atomic_store(&machine, m);
    atomic_store(&rate, hz);
    static int started;
    if (hz && !started) {
        pthread_t t;
        started = pthread_create(&t, NULL, sampler, NULL) == 0;
        fprintf(stderr, "phases: sampling each CPU %d times a second from here\n", hz);
    }
    on = hz > 0;
}
