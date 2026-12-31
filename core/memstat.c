/* HV_MEMSTAT, see memstat.h. Built without SIMD, and the fill calls nothing: hv_tlb_refill runs with the guest's SIMD
   registers live. */
#include "memstat.h"
#include "mmu.h"
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#define NREC (1u << 19)
#define NHASH (1u << 18)
#define GLOBAL 0x10000u /* the "ASID" of pages every process maps */
#define NBUCKET 7
static const uint32_t limit[NBUCKET - 1] = {100, 1000, 5000, 25000, 100000, 1000000};
static const char *const names[HV_MR_COUNT] = {"mapped before counting", "shared region, read-only", "shared region, a process's own read-only",
                                               "shared region, writable", "program 0x1.., read-only", "program 0x1.., writable", "stack",
                                               "heap and other writable", "other read-only", "code made at run time"};

typedef struct Rec { /* a page of one address space, from its first fill to the TLBI that ends it */
    uint64_t va, pa, n, told; /* n: accesses (told: at the last report) */
    uint32_t next, anext, aprev, asid, fills, proc;
    uint8_t region, w;
} Rec;
#define NPROC 8192u   /* processes, by where their page tables are: an ASID may be several's, and change */
#define NPIECE 32768u /* (process, 512 MB of its addresses) pairs */
#define PIECE_BITS 29
typedef struct { uint64_t base, n[2]; } Proc;          /* accesses to its own pages: since the last report, before that */
typedef struct { uint64_t key, n[2]; } Piece;          /* of them, to what a window would hold (windowed), by place: key = process << 32 | VA >> 29 */
typedef struct { uint64_t n, seen; } Slot; /* n: only translated code writes it */
typedef struct {
    Slot slot[2][HV_TLB_CODES]; /* loads, stores: as tlb_r and tlb_w lie (HV_TLB_W_OFF). Only table 0's are touched. */
    uint32_t rec[HV_TLB_SIZE];
    uint64_t total[HV_MR_COUNT][2];
} Percpu;
_Static_assert(sizeof(Slot) == sizeof(HvTlbHalf) && sizeof(Slot) * HV_TLB_CODES == HV_TLB_W_OFF, "the counters lie as the entries do");

static struct {
    Rec rec[NREC];
    uint32_t hash[NHASH], asid_head[GLOBAL + 1];
    Proc proc[NPROC];
    Piece piece[NPIECE];
    uint64_t begun_r[HV_MR_COUNT], all_ms;
    uint32_t free, used;
    int lock;
    uint64_t lost, ended[HV_MR_COUNT][NBUCKET], ended_n[HV_MR_COUNT][NBUCKET], ended_fills[HV_MR_COUNT], ended_now, begun_now, fills_now, restores_now, alls;
    uint64_t told[HV_MR_COUNT][2];
    Percpu cpu[HV_MAX_CPUS];
} *S;

static void lock(void) { while (__atomic_exchange_n(&S->lock, 1, __ATOMIC_ACQUIRE)) __asm__ volatile("yield"); }
static void unlock(void) { __atomic_store_n(&S->lock, 0, __ATOMIC_RELEASE); }
static uint32_t hash_of(uint64_t va) { return (uint32_t)((va >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull >> 46); }
static int bucket(uint64_t n) {
    int b = 0;
    while (b < NBUCKET - 1 && n >= limit[b]) b++;
    return b;
}
#define ADD(x, v) __atomic_add_fetch(&(x), (v), __ATOMIC_RELAXED)

/* What the entry's counters moved since they were last looked at goes to its page. Any thread. */
static void fold(Percpu *p, uint32_t code) {
    uint32_t r = __atomic_load_n(&p->rec[code], __ATOMIC_RELAXED);
    for (int k = 0; k < 2; k++) {
        Slot *s = &p->slot[k][code];
        uint64_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n == __atomic_load_n(&s->seen, __ATOMIC_RELAXED)) continue;
        uint64_t d = n - __atomic_exchange_n(&s->seen, n, __ATOMIC_RELAXED); /* two at once: one may be too much and the other as much below 0 */
        if (r) ADD(S->rec[r].n, d);
        ADD(p->total[S->rec[r].region][k], d);
    }
}

static uint32_t find(uint32_t asid, uint64_t va) { /* without the lock: records are never unmapped, and a wrong answer only miscounts */
    uint32_t steps = 0;
    for (uint32_t r = __atomic_load_n(&S->hash[hash_of(va)], __ATOMIC_ACQUIRE); r && steps < 4096; r = __atomic_load_n(&S->rec[r].next, __ATOMIC_ACQUIRE), steps++)
        if (S->rec[r].va == va && S->rec[r].asid == asid) return r;
    return 0;
}

static int windowed(int region) { return region == HV_MR_HEAP || region == HV_MR_PROG_RW || region == HV_MR_STACK; }

static uint32_t proc_of(uint64_t ttbr0) { /* locked. 0: too many */
    uint64_t base = ttbr0 & 0x0000fffffffffffeull;
    uint32_t h = (uint32_t)((base >> 6) * 0x9e3779b97f4a7c15ull >> 51);
    for (int t = 0; t < 64; t++, h = (h + 1) % NPROC) {
        if (!h) continue;
        if (!S->proc[h].base) S->proc[h].base = base;
        if (S->proc[h].base == base) return h;
    }
    S->lost++;
    return 0;
}

/* What the page got since this was last asked goes to its process, and to the piece of addresses it is in. Locked. */
static void credit(Rec *e) {
    uint64_t n = __atomic_load_n(&e->n, __ATOMIC_RELAXED), d = n - e->told;
    e->told = n;
    if (!d || e->asid == GLOBAL || !e->proc) return;
    S->proc[e->proc].n[0] += d;
    if (!windowed(e->region)) return;
    uint64_t key = (uint64_t)e->proc << 32 | e->va >> PIECE_BITS;
    uint32_t h = (uint32_t)(key * 0x9e3779b97f4a7c15ull >> 49);
    for (int t = 0; t < 256; t++, h = (h + 1) % NPIECE) {
        if (!S->piece[h].key) S->piece[h].key = key;
        if (S->piece[h].key != key) continue;
        S->piece[h].n[0] += d;
        return;
    }
    S->lost++;
}

static void end(HvMachine *m, uint32_t r) { /* locked */
    Rec *e = &S->rec[r];
    uint32_t code = (uint32_t)(e->va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    for (int i = 0; i < m->ncpus; i++)
        if (__atomic_load_n(&S->cpu[i].rec[code], __ATOMIC_RELAXED) == r) {
            fold(&S->cpu[i], code);
            __atomic_store_n(&S->cpu[i].rec[code], 0, __ATOMIC_RELAXED);
        }
    uint32_t *at = &S->hash[hash_of(e->va)];
    while (*at && *at != r) at = &S->rec[*at].next;
    if (*at) __atomic_store_n(at, e->next, __ATOMIC_RELEASE);
    if (e->aprev) S->rec[e->aprev].anext = e->anext;
    else S->asid_head[e->asid] = e->anext;
    if (e->anext) S->rec[e->anext].aprev = e->aprev;
    uint64_t n = __atomic_load_n(&e->n, __ATOMIC_RELAXED);
    int b = bucket(n);
    S->ended[e->region][b]++, S->ended_n[e->region][b] += n, S->ended_fills[e->region] += e->fills;
    credit(e);
    S->ended_now++;
    e->va = ~0ull;
    e->anext = S->free, S->free = r; /* next stays: a reader may be on it */
}

static int region_of(const HvCpu *cpu, uint64_t va, int w, int x, int ng) {
    if (va - 0x180000000ull < 0x200000000ull) return w ? HV_MR_SHARED_RW : ng ? HV_MR_SHARED_OWN : HV_MR_SHARED_RO; /* macOS 27's is 7.2 GB */
    int prog = va - 0x100000000ull < 0x80000000ull;
    if (x && (w || !prog)) return HV_MR_JIT;
    uint64_t sp = cpu->el && cpu->spsel ? cpu->sp_el0 : cpu->sp;
    if (w && va + (64u << 10) >= sp && va < sp + (8u << 20)) return HV_MR_STACK;
    if (prog) return w ? HV_MR_PROG_RW : HV_MR_PROG_RO;
    return w ? HV_MR_HEAP : HV_MR_OTHER_RO;
}

void hv_memstat_fill(HvCpu *cpu, uint32_t code, uint64_t va, uint64_t pa, int w, int x, int ng) {
    if (code >= HV_TLB_SIZE || (va >> 55 & 1) || !S) return;
    Percpu *p = &S->cpu[cpu->index];
    va &= ~HV_PAGE_OFF & 0x00ffffffffffffffull, pa &= ~HV_PAGE_OFF;
    fold(p, code);
    uint32_t asid = ng ? (uint32_t)(cpu->ttbr0_el1 >> 48) : GLOBAL, r = find(asid, va);
    ADD(S->fills_now, 1);
    int region = region_of(cpu, va, w, x, ng);
    if (!r || S->rec[r].pa != pa || (S->rec[r].w && !w) || (w && !S->rec[r].w)) {
        lock();
        r = find(asid, va); /* another CPU may have been here meanwhile */
        if (r && (S->rec[r].pa != pa || (S->rec[r].w && !w))) end(cpu->m, r), r = 0; /* mapped anew */
        if (r) {
            if (w && !S->rec[r].w) { /* the same page, now writable too */
                credit(&S->rec[r]);
                S->rec[r].w = 1, S->rec[r].region = (uint8_t)region;
            }
        } else {
            r = S->free;
            if (r) S->free = S->rec[r].anext;
            else if (S->used + 1 < NREC) r = ++S->used;
            if (!r) S->lost++;
            else {
                Rec *e = &S->rec[r];
                uint32_t h = hash_of(va);
                e->va = va, e->pa = pa, e->n = e->told = 0, e->asid = asid, e->fills = 0, e->w = (uint8_t)w, e->region = (uint8_t)region;
                e->proc = ng ? proc_of(cpu->ttbr0_el1) : 0;
                e->aprev = 0, e->anext = S->asid_head[asid];
                if (e->anext) S->rec[e->anext].aprev = r;
                S->asid_head[asid] = r;
                __atomic_store_n(&e->next, S->hash[h], __ATOMIC_RELEASE);
                __atomic_store_n(&S->hash[h], r, __ATOMIC_RELEASE);
                S->begun_now++, S->begun_r[region]++;
            }
        }
        unlock();
    }
    if (r) ADD(S->rec[r].fills, 1);
    __atomic_store_n(&p->rec[code], r, __ATOMIC_RELAXED);
}

void hv_memstat_restore(HvCpu *cpu, uint32_t code, uint64_t va) {
    if (code >= HV_TLB_SIZE || (va >> 55 & 1) || !S) return;
    Percpu *p = &S->cpu[cpu->index];
    va &= ~HV_PAGE_OFF & 0x00ffffffffffffffull;
    fold(p, code);
    uint32_t r = find((uint32_t)(cpu->ttbr0_el1 >> 48), va);
    if (!r) r = find(GLOBAL, va);
    ADD(S->restores_now, 1);
    __atomic_store_n(&p->rec[code], r, __ATOMIC_RELAXED);
}

/* asid -1: whichever. A page every process maps goes whatever the ASID named (as hv_tlb_flush_va_asid). */
static void end_page(HvMachine *m, uint64_t va, int asid) {
    for (;;) { /* from the start again after each: end() takes it off the list */
        uint32_t r = S->hash[hash_of(va)];
        while (r && !(S->rec[r].va == va && (asid < 0 || S->rec[r].asid == (uint32_t)asid || S->rec[r].asid == GLOBAL))) r = S->rec[r].next;
        if (!r) return;
        end(m, r);
    }
}
static void end_list(HvMachine *m, uint32_t asid, uint64_t va, uint64_t len) {
    for (uint32_t r = S->asid_head[asid], next; r; r = next) {
        next = S->rec[r].anext;
        if (S->rec[r].va - va < len) end(m, r);
    }
}

void hv_memstat_tlbi(HvCpu *cpu, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt) { /* decoded as hv_tlbi_apply does */
    if (!S || op1 || crn != 8) return;
    HvMachine *m = cpu->m;
    int va_form = crm == 1 || crm == 3 || crm == 7, range = (crm == 2 || crm == 5 || crm == 6) && (op2 & 1);
    int asid = op2 == 3 || op2 == 7 ? -1 : (int)(xt >> 48);
    if (range) {
        uint32_t tg = (xt >> 46) & 3;
        int shift = tg == 1 ? 12 : tg == 2 ? 14 : tg == 3 ? 16 : 0;
        if (!shift) { ADD(S->alls, 1); return; }
        uint64_t len = (((xt >> 39 & 31) + 1) << (5 * (xt >> 44 & 3) + 1)) << shift;
        uint64_t va = (uint64_t)((int64_t)((xt & 0x1fffffffffull) << (64 - 37)) >> (64 - 37 - shift));
        if (va >> 55 & 1) return;
        lock();
        if (len <= 1024ull << HV_TLB_PAGE_BITS)
            for (uint64_t p = va & ~HV_PAGE_OFF; p < va + len; p += 1ull << HV_TLB_PAGE_BITS) end_page(m, p, asid);
        else if (asid >= 0) {
            end_list(m, (uint32_t)asid, va & ~HV_PAGE_OFF, len + (va & HV_PAGE_OFF));
            end_list(m, GLOBAL, va & ~HV_PAGE_OFF, len + (va & HV_PAGE_OFF));
        } else
            for (uint32_t a = 0; a <= GLOBAL; a++) end_list(m, a, va & ~HV_PAGE_OFF, len + (va & HV_PAGE_OFF));
        unlock();
    } else if (va_form && (op2 & 1)) {
        uint64_t va = (uint64_t)((int64_t)((xt & 0xfffffffffffull) << 20) >> 8);
        if (va >> 55 & 1) return;
        lock();
        end_page(m, va & ~HV_PAGE_OFF, asid);
        unlock();
    } else if (va_form && op2 == 2) {
        lock();
        end_list(m, (uint32_t)(xt >> 48), 0, ~0ull);
        unlock();
    } else ADD(S->alls, 1); /* everything: xnu's after a switch between shared regions, mostly. Lives go on; a refill finds what changed. */
}

void hv_memstat_cpu(HvCpu *cpu) {
    if (S && cpu->m->memstat) cpu->memstat = (uint64_t)(uintptr_t)&S->cpu[cpu->index] - (uint64_t)(uintptr_t)cpu - HV_CPU_TLB;
}

void hv_memstat_setup(HvMachine *m) {
    int was = m->memstat;
    m->memstat = 0;
    if (hv_knob[HV_K_MEMSTAT] <= 0) return;
    if (!S) {
        void *p = mmap(NULL, sizeof *S, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); /* zeros; what is touched is used */
        if (p == MAP_FAILED) {
            fprintf(stderr, "memstat: no memory\n");
            return;
        }
        S = p;
    }
    m->memstat = 1;
    m->sites = m->gsites = m->stack = m->regions = m->hot = m->ksites = m->site_stack = m->klinear = 0;
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) {
            hv_memstat_cpu(m->cpus[i]);
            if (!was) hv_tlb_flush(m->cpus[i]); /* turned on as the Mac runs: every page is filled again, and so known */
        }
}

static void fold_all(HvMachine *m) {
    for (int i = 0; i < m->ncpus; i++)
        for (uint32_t c = 0; c < HV_TLB_SIZE; c++) fold(&S->cpu[i], c);
}
static uint64_t total(HvMachine *m, int region, int k) {
    uint64_t t = 0;
    for (int i = 0; i < m->ncpus; i++) t += __atomic_load_n(&S->cpu[i].total[region][k], __ATOMIC_RELAXED);
    return t;
}

void hv_memstat_get(HvMachine *m, int region, uint64_t *loads, uint64_t *stores, uint64_t *ended) {
    *loads = *stores = *ended = 0;
    if (!S) return;
    fold_all(m);
    *loads = total(m, region, 0), *stores = total(m, region, 1);
    for (int b = 0; b < NBUCKET; b++) *ended += S->ended[region][b];
}

/* The two processes with the most accesses to pages of their own (now: since the last report, else since counting began), and
   where those to windowed regions went. Locked. */
typedef struct { uint32_t proc; uint64_t n, own, at[2], got[2], at2[2], got2[2]; } Busy; /* n: all; own: windowed; the best two pieces of 512 MB, of 1 GB */
static uint64_t since(const uint64_t n[2], int now) { return now ? n[0] : n[0] + n[1]; }
static void best(uint64_t at[2], uint64_t got[2], uint64_t where, uint64_t n) {
    if (n > got[0]) at[1] = at[0], got[1] = got[0], at[0] = where, got[0] = n;
    else if (n > got[1]) at[1] = where, got[1] = n;
}
static uint64_t busiest(Busy b[2], int now) { /* and what every process had together */
    uint64_t sum = 0;
    for (int k = 0; k < 2; k++) b[k] = (Busy){0};
    for (uint32_t p = 1; p < NPROC; p++) {
        uint64_t n = since(S->proc[p].n, now);
        sum += n;
        if (n > b[0].n) b[1] = b[0], b[0].proc = p, b[0].n = n;
        else if (n > b[1].n) b[1].proc = p, b[1].n = n;
    }
    for (int k = 0; k < 2 && b[k].proc; k++) {
        static uint64_t at[1024], got[1024]; /* its pieces */
        uint32_t c = 0;
        for (uint32_t i = 0; i < NPIECE; i++)
            if (S->piece[i].key >> 32 == b[k].proc) {
                uint64_t n = since(S->piece[i].n, now), v = S->piece[i].key & 0xffffffffu;
                b[k].own += n;
                best(b[k].at, b[k].got, v, n);
                if (n && c < 1024) at[c] = v, got[c++] = n;
            }
        for (uint32_t i = 0; i < c; i++) { /* the halves of 1 GB together, once */
            uint64_t n = got[i];
            int second = 0;
            for (uint32_t j = 0; j < c; j++)
                if (j != i && at[j] >> 1 == at[i] >> 1) n += got[j], second |= j < i;
            if (!second) best(b[k].at2, b[k].got2, at[i] >> 1, n);
        }
    }
    return sum;
}
int hv_memstat_cover(HvMachine *m, int which, int pieces, int gb) {
    Busy b[2];
    fold_all(m);
    lock();
    for (uint32_t i = 1; i <= S->used; i++)
        if (S->rec[i].va != ~0ull) credit(&S->rec[i]);
    busiest(b, 0);
    unlock();
    const uint64_t *got = gb ? b[which].got2 : b[which].got;
    return b[which].own ? (int)((got[0] + (pieces > 1 ? got[1] : 0)) * 100 / b[which].own) : -1;
}

#define U(x) (unsigned long long)(x)
#define PCT(a, b) U((b) ? (a) * 100 / (b) : 0)
/* What decides on a window, on lines of their own: when is "last interval" or "TOTAL". */
static void print_busy(const char *when, uint64_t all, uint64_t w, uint64_t begun, const Busy b[2], uint64_t own, uint64_t ms) {
    fprintf(stderr, "memstat: %s, %llu s: %llu M accesses; heap + program writable + stack %llu%% of them, on %llu page mappings begun%s", when, U(ms / 1000), U(all / 1000000), PCT(w, all), U(begun),
            begun ? "" : "\n");
    if (begun) fprintf(stderr, ", %llu accesses a mapping\n", U(w / begun));
    fprintf(stderr, "memstat: %s: the two busiest processes %llu%% of accesses to pages of one process\n", when, PCT(b[0].n + b[1].n, own));
    for (int k = 0; k < 2 && b[k].proc; k++)
        fprintf(stderr, "memstat: %s: process %d (tables at %llx, %llu%%): of its heap + program writable + stack accesses (%llu M), best 512 MB %llu%% (at %llx), best two %llu%% (and %llx); best 1 GB %llu%% (at %llx), best two %llu%% (and %llx)\n",
                when, k + 1, U(S->proc[b[k].proc].base), PCT(b[k].n, own), U(b[k].own / 1000000), PCT(b[k].got[0], b[k].own), U(b[k].at[0] << PIECE_BITS), PCT(b[k].got[0] + b[k].got[1], b[k].own),
                U(b[k].at[1] << PIECE_BITS), PCT(b[k].got2[0], b[k].own), U(b[k].at2[0] << (PIECE_BITS + 1)), PCT(b[k].got2[0] + b[k].got2[1], b[k].own), U(b[k].at2[1] << (PIECE_BITS + 1)));
}

/* Whole numbers only (see the top). */
void hv_memstat_report(HvMachine *m, uint64_t ms) {
    if (!S || !m->memstat || !ms) return;
    static uint64_t pages[HV_MR_COUNT][NBUCKET], got[HV_MR_COUNT][NBUCKET], live[HV_MR_COUNT], fills[HV_MR_COUNT];
    fold_all(m);
    uint64_t d[HV_MR_COUNT][2], all = 0;
    for (int r = 0; r < HV_MR_COUNT; r++)
        for (int k = 0; k < 2; k++) {
            uint64_t t = total(m, r, k);
            d[r][k] = t - S->told[r][k], S->told[r][k] = t, all += d[r][k];
        }
    lock();
    for (int r = 0; r < HV_MR_COUNT; r++) {
        live[r] = 0, fills[r] = S->ended_fills[r];
        for (int b = 0; b < NBUCKET; b++) pages[r][b] = S->ended[r][b], got[r][b] = S->ended_n[r][b];
    }
    for (uint32_t i = 1; i <= S->used; i++) { /* those still mapped, with what they have had so far */
        Rec *e = &S->rec[i];
        if (e->va == ~0ull) continue;
        uint64_t n = __atomic_load_n(&e->n, __ATOMIC_RELAXED);
        int b = bucket(n);
        live[e->region]++, pages[e->region][b]++, got[e->region][b] += n, fills[e->region] += e->fills;
        credit(e);
    }
    uint64_t begun = S->begun_now, ended = S->ended_now, lost = S->lost, refills = S->fills_now, restores = S->restores_now, alls = S->alls;
    S->begun_now = S->ended_now = S->fills_now = S->restores_now = S->alls = 0;
    Busy now[2], ever[2];
    uint64_t own_now = busiest(now, 1), own_ever = busiest(ever, 0), begun_w = 0;
    for (uint32_t p = 0; p < NPROC; p++) S->proc[p].n[1] += S->proc[p].n[0], S->proc[p].n[0] = 0;
    for (uint32_t p = 0; p < NPIECE; p++) S->piece[p].n[1] += S->piece[p].n[0], S->piece[p].n[0] = 0;
    for (int r = 0; r < HV_MR_COUNT; r++) {
        if (windowed(r)) begun_w += S->begun_r[r];
        S->begun_r[r] = 0;
    }
    uint64_t total_ms = S->all_ms += ms;
    unlock();
    if (!all) all = 1;
    fprintf(stderr, "memstat: %llu K user accesses/s; pages/s begun %llu, ended by a TLBI or a new mapping %llu; TLB fills/s %llu, restored at a switch %llu; TLBIs of everything/s %llu%s\n",
            (unsigned long long)(all / ms), (unsigned long long)(begun * 1000 / ms), (unsigned long long)(ended * 1000 / ms), (unsigned long long)(refills * 1000 / ms),
            (unsigned long long)(restores * 1000 / ms), (unsigned long long)(alls * 1000 / ms), lost ? " (some pages NOT counted: too many)" : "");
    for (int r = 0; r < HV_MR_COUNT; r++) {
        if (!d[r][0] && !d[r][1]) continue;
        uint64_t pm = (d[r][0] + d[r][1]) * 1000 / all;
        fprintf(stderr, "memstat: %-41s %3llu.%llu%% of accesses (loads %llu K/s, stores %llu K/s)\n", names[r], (unsigned long long)(pm / 10), (unsigned long long)(pm % 10),
                (unsigned long long)(d[r][0] / ms), (unsigned long long)(d[r][1] / ms));
    }
    fprintf(stderr, "memstat: since counting began, by how many accesses a page got while mapped: %% of the pages / %% of the accesses\n");
    fprintf(stderr, "memstat: %-41s %9s %9s %6s  <100  <1K  <5K  <25K  <100K  <1M  more\n", "", "pages", "still on", "fills");
    for (int r = 1; r < HV_MR_COUNT; r++) {
        uint64_t np = 0, na = 0;
        for (int b = 0; b < NBUCKET; b++) np += pages[r][b], na += got[r][b];
        if (!np) continue;
        fprintf(stderr, "memstat: %-41s %9llu %9llu %6llu ", names[r], (unsigned long long)np, (unsigned long long)live[r], (unsigned long long)(fills[r] / np));
        for (int b = 0; b < NBUCKET; b++) fprintf(stderr, " %llu/%llu", (unsigned long long)(pages[r][b] * 100 / np), (unsigned long long)(na ? got[r][b] * 100 / na : 0));
        fprintf(stderr, "\n");
    }
    /* The same for the last interval and for all of it, so that a run's last lines are enough. */
    uint64_t w_now = 0, w_all = 0, w_pages = 0, hp = 0, hp25 = 0, every = 0;
    for (int r = 0; r < HV_MR_COUNT; r++) {
        every += total(m, r, 0) + total(m, r, 1);
        if (!windowed(r)) continue;
        w_now += d[r][0] + d[r][1];
        for (int b = 0; b < NBUCKET; b++) {
            w_all += got[r][b], w_pages += pages[r][b];
            if (r != HV_MR_STACK) hp += got[r][b], hp25 += b >= 4 ? got[r][b] : 0;
        }
    }
    print_busy("last interval", all, w_now, begun_w, now, own_now, ms);
    fprintf(stderr, "memstat: TOTAL by region:");
    for (int r = 0; r < HV_MR_COUNT; r++) {
        uint64_t t = total(m, r, 0) + total(m, r, 1);
        if (t) fprintf(stderr, " %s %llu%%;", names[r], PCT(t, every));
    }
    fprintf(stderr, " heap + program writable accesses on pages with 25K and more: %llu%%\n", PCT(hp25, hp));
    fprintf(stderr, "memstat: TOTAL accesses a page mapping (those still on count with what they got so far):");
    for (int r = 0; r < HV_MR_COUNT; r++) {
        uint64_t n = 0, np = 0;
        for (int b = 0; b < NBUCKET; b++) n += got[r][b], np += pages[r][b];
        if (windowed(r) && np) fprintf(stderr, " %s %llu (%llu mappings);", names[r], U(n / np), U(np));
    }
    fprintf(stderr, " places below are aligned to their size\n");
    print_busy("TOTAL", every, w_all, w_pages, ever, own_ever, total_ms);
}
