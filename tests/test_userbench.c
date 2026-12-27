/* Real programs through the JIT without a Mac around them: the system's own libperl, libz, sqlite and Objective-C
   runtime, called natively and then as an EL0 guest whose memory is this process (guest VA = PA = host address, MMU
   off). System calls are passed on to the host. So the same instructions run both ways, and their time is counted in
   CPU cycles, which a busy host hardly changes. Not part of `make test`: run build/test_userbench by hand.

     build/test_userbench [WORK ...]                     each work's cycles and instructions, native and JIT
     HV_AB="NAME=A,B NAME=A,B" build/test_userbench ...  the knobs flipped live between rounds, A,B,A,B...
     HV_CLEAR_US=n: the load sites (HV_SITES) dropped every n microseconds, in both arms.
     The CPU is kicked and sampled every millisecond, as the app does it (HV_HOT). HV_SITE_STAT=1: site misses too.
     WARM=n: runs before those that count (3; HV_HOT needs a second or so to find what is hot).
     REPS=n: times each setting is set anew (4; the code then lies elsewhere, which short works notice).
     ROUNDS=n: rounds per setting (5). details: HV_DUMP=file writes every translated block. */
#include <dlfcn.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <zlib.h>

#include "dispatch.h"
#include "exception.h"
#include "machine.h"

/* ---- the works: ordinary code, run natively and as the guest ---- */

static void *perl;
static int (*p_call_argv)(void *, const char *, int32_t, char **);
static const char perl_text[] =
    "sub loop{my $s=0;for my $i(1..400000){$s+=$i*2}$s}"
    "sub gloop{$s=0;for$i(1..400000){$s+=$i*2}$s}"
    "sub hash{my %h;for my $i(1..40000){$h{\"k\".($i%3000)}.=chr(65+$i%26)}my $n=0;for(sort keys %h){$n+=length $h{$_}}$n}"
    "sub regex{my $n=0;for my $i(1..15000){my $l=\"user$i\\@host\".($i%17).\".example.com\";$n++ if $l=~/^(\\w+)\\@host(\\d+)\\./&&$2>5}$n}"
    "sub calls{my $r=0;$r=add($r,$_)for 1..100000;$r}sub add{my($a,$b)=@_;($a*3+$b)%65521}";
static void perl_open(void) {
    void *l = dlopen("/System/Library/Perl/5.34/darwin-thread-multi-2level/CORE/libperl.dylib", RTLD_NOW);
    if (!l) { fprintf(stderr, "%s\n", dlerror()); exit(1); }
#define SYM(t, n) t = (__typeof__(t))dlsym(l, n)
    void *(*alloc)(void); void (*construct)(void *); int (*parse)(void *, void *, int, char **, char **); int (*run)(void *);
    void (*init3)(int *, char ***, char ***);
    SYM(alloc, "perl_alloc"); SYM(construct, "perl_construct"); SYM(parse, "perl_parse"); SYM(run, "perl_run");
    SYM(init3, "Perl_sys_init3"); SYM(p_call_argv, "Perl_call_argv");
    static char *argv[] = {"perl", "-e", (char *)perl_text, NULL}, *env[] = {NULL};
    char **av = argv, **ev = env;
    int ac = 3;
    init3(&ac, &av, &ev);
    perl = alloc();
    construct(perl);
    if (parse(perl, NULL, ac, av, ev) || run(perl)) { fprintf(stderr, "perl did not start\n"); exit(1); }
}
static char *no_args[] = {NULL};
static void perl_sub(const char *name) { p_call_argv(perl, name, 2 /* G_SCALAR */ | 4 /* G_DISCARD */ | 0x10 /* G_NOARGS */, no_args); }
static void w_perl(void) { perl_sub("gloop"); }
static void w_perlmy(void) { perl_sub("loop"); }
static void w_perlhash(void) { perl_sub("hash"); }
static void w_perlre(void) { perl_sub("regex"); }
static void w_perlcall(void) { perl_sub("calls"); }

/* A program's start: a new interpreter, its script read and run once, and all of it taken down. Little of the code runs often. */
static void w_perlnew(void) {
    void *l = dlopen("/System/Library/Perl/5.34/darwin-thread-multi-2level/CORE/libperl.dylib", RTLD_NOLOAD | RTLD_NOW);
    static void *(*alloc)(void); static void (*construct)(void *), (*drop)(void *); static int (*parse)(void *, void *, int, char **, char **), (*run)(void *), (*destruct)(void *);
    static void (*set_context)(void *);
    if (!alloc) {
        SYM(alloc, "perl_alloc"); SYM(construct, "perl_construct"); SYM(parse, "perl_parse"); SYM(run, "perl_run"); SYM(destruct, "perl_destruct"); SYM(drop, "perl_free");
        SYM(set_context, "Perl_set_context");
    }
    static char *argv[] = {"perl", "-e", (char *)perl_text, NULL}, *env[] = {NULL};
    void *p = alloc();
    construct(p);
    if (parse(p, NULL, 3, argv, env) || run(p)) exit(1);
    destruct(p), drop(p);
    set_context(perl);
}

static uint8_t *words, *packed;
static size_t nwords;
static void gzip_open(void) {
    FILE *f = fopen("/usr/share/dict/words", "rb");
    words = malloc(4 << 20), packed = malloc(4 << 20);
    nwords = fread(words, 1, 600000, f);
    fclose(f);
}
static void w_gzip(void) {
    uLongf n = 4 << 20;
    compress2(packed, &n, words, nwords, 9);
}
static void w_gunzip(void) {
    static uint8_t out[1 << 20];
    static uLongf pn;
    if (!pn) pn = 4 << 20, compress2(packed, &pn, words, nwords, 9);
    for (int i = 0; i < 6; i++) {
        uLongf n = sizeof out;
        uncompress(out, &n, packed, pn);
    }
}

static int (*s_exec)(void *, const char *, void *, void *, char **);
static void *db;
static void sql_open(void) {
    void *l = dlopen("/usr/lib/libsqlite3.dylib", RTLD_NOW);
    int (*open)(const char *, void **);
    SYM(open, "sqlite3_open"); SYM(s_exec, "sqlite3_exec");
    if (!l || open(":memory:", &db)) { fprintf(stderr, "no sqlite\n"); exit(1); }
}
static void w_sql(void) {
    static const char q[] = "drop table if exists t;create table t(a integer primary key,b text,c int);"
        "with recursive n(i) as(select 1 union all select i+1 from n where i<8000)insert into t select i,'name'||(i*7919%10007),i%97 from n;"
        "create index ib on t(b);select count(*) from t x join t y on x.b=y.b where x.c<50;"
        "select c,sum(a),max(b) from t group by c order by 2 desc;";
    char *err = NULL;
    if (s_exec(db, q, NULL, NULL, &err)) fprintf(stderr, "sqlite: %s\n", err);
}

/* Objective-C: messages, retain and release, dictionaries and strings, as an app's own code uses them. */
#define MSG(r, ...) ((r(*)(id, SEL, ##__VA_ARGS__))objc_msgSend)
static id s_dict, s_keys[512], s_string;
static SEL set_sel, get_sel, len_sel, retain_sel, release_sel, append_sel, new_sel;
static void objc_open(void) {
    dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_NOW);
    set_sel = sel_registerName("setObject:forKey:"), get_sel = sel_registerName("objectForKey:"), len_sel = sel_registerName("length");
    retain_sel = sel_registerName("retain"), release_sel = sel_registerName("release"), append_sel = sel_registerName("appendString:");
    new_sel = sel_registerName("new"), s_string = (id)objc_getClass("NSMutableString");
    s_dict = MSG(id)((id)objc_getClass("NSMutableDictionary"), sel_registerName("new"));
    for (int i = 0; i < 512; i++) {
        char b[32];
        snprintf(b, sizeof b, "a longer key number %d", i);
        s_keys[i] = MSG(id, const char *)(MSG(id)((id)objc_getClass("NSString"), sel_registerName("alloc")), sel_registerName("initWithUTF8String:"), b);
    }
}
static void w_objc(void) {
    unsigned long n = 0;
    for (int k = 0; k < 40; k++) {
        id str = MSG(id)(s_string, new_sel);
        for (int i = 0; i < 512; i++) {
            id key = s_keys[(i * 7 + k) & 511];
            MSG(id)(key, retain_sel);
            MSG(void, id, id)(s_dict, set_sel, key, key);
            id v = MSG(id, id)(s_dict, get_sel, s_keys[i]);
            n += MSG(unsigned long)(v ? v : key, len_sel);
            if (i % 8 == 0) MSG(void, id)(str, append_sel, key);
            MSG(void)(key, release_sel);
        }
        MSG(void)(str, release_sel);
    }
    if (!n) abort();
}

/* JavaScript, by the system's JavaScriptCore with its JIT: code that is written, run and patched (inline caches), as in a
   browser. Compiling and collecting are kept on this thread, or only part of the work would be the guest's.
   Once the guest has run in a process nothing of this may run natively there: the engine would not see the code that writes. */
static void *js, *(*js_eval)(void *, void *, void *, void *, int, void **), *js_calls[3];
static double (*js_number)(void *, void *, void **), js_result; /* the same whoever ran it (jsnew: from the same `born`) */
static int on_own_stack; /* its collector looks through the thread's stack, and it checks that it is on it */
static const char js_text[] =
    "function P(x,y){this.x=x;this.y=y;this.next=null}P.prototype.sum=function(){return this.x+this.y};"
    "function Q(x){this.k=x;this.x=x*2}Q.prototype.sum=function(){return this.x-this.k};"
    "function R(x){this.a=0;this.b=x}R.prototype.sum=function(){return this.b};var keep=[];"
    /* objects of a few shapes, short-lived ones and a heap that stays, linked and called through */
    "function objs(n){var h=null,s=0;for(var i=0;i<n;i++){var p=(i&3)?new P(i,1):(i&4)?new Q(i):new R(i);p.next=h;h=(i%500)?p:null;"
    "s+=p.sum();if(i%16==0)keep[(i>>4)%20000]=p}for(var i=0;i<keep.length;i++)s+=keep[i*7919%keep.length].sum();return s}"
    /* strings, maps, closures, JSON: mostly the library's own C++ */
    "function mix(n){var m={},s=0,f=[];for(var i=0;i<n;i++){var k='key'+(i%997);m[k]=(m[k]||0)+i;s+=k.length}"
    "var a=Object.keys(m).sort();s+=a.map(function(k){return k+':'+m[k]}).join(',').length;"
    "for(var i=0;i<16;i++)(function(i){f.push(function(x){return x*i+1&65535})})(i);for(var i=0;i<n*4;i++)s=f[i&15](s+i);"
    "for(var i=0;i<n/16;i++)s+=JSON.stringify(JSON.parse('{\"a\":[1,2,3,{\"b\":\"text\"}],\"c\":'+i+'}')).length;return s}"
    /* new code all the time: parsed, compiled, its caches patched, dropped */
    "var born=0;function fresh(n){var s=0;for(var i=0;i<n;i++){born++;var f=new Function('o','var t='+born+';for(var i=0;i<300;i++){t+=o.x+o.sum()+'+(born%7)+'*i;t&=0xffffff}return t');"
    "s+=f(new P(i,2))+f(new Q(i))}return s}";
static void js_open(void) {
    setenv("JSC_useConcurrentJIT", "0", 1), setenv("JSC_useConcurrentGC", "0", 1), setenv("JSC_numberOfGCMarkers", "1", 1);
    void *l = dlopen("/System/Library/Frameworks/JavaScriptCore.framework/JavaScriptCore", RTLD_NOW);
    if (!l) { fprintf(stderr, "%s\n", dlerror()); exit(1); }
    void *(*context)(void *), *(*string)(const char *), *err = NULL;
    SYM(context, "JSGlobalContextCreate"); SYM(string, "JSStringCreateWithUTF8CString"); SYM(js_eval, "JSEvaluateScript"); SYM(js_number, "JSValueToNumber");
    js = context(NULL);
    js_eval(js, string(js_text), NULL, NULL, 1, &err);
    static const char *const calls[3] = {"objs(200000)", "mix(20000)", "fresh(60)"};
    for (int i = 0; i < 3; i++) js_calls[i] = string(calls[i]);
    if (err) { fprintf(stderr, "the JavaScript did not start\n"); exit(1); }
    on_own_stack = 1;
}
static void js_call(int i) {
    void *err = NULL, *v = js_eval(js, js_calls[i], NULL, NULL, 1, &err);
    if (!v || err) abort();
    js_result = js_number(js, v, NULL);
}
static void w_jsobj(void) { js_call(0); }
static void w_jsmix(void) { js_call(1); }
static void w_jsnew(void) { js_call(2); }

static const struct { const char *name; void (*open)(void), (*run)(void); } works[] = {
    {"perl", perl_open, w_perl}, {"perlmy", perl_open, w_perlmy}, {"perlhash", perl_open, w_perlhash}, {"perlre", perl_open, w_perlre},
    {"perlcall", perl_open, w_perlcall}, {"perlnew", perl_open, w_perlnew}, {"gzip", gzip_open, w_gzip}, {"gunzip", gzip_open, w_gunzip}, {"sqlite", sql_open, w_sql}, {"objc", objc_open, w_objc},
    {"jsobj", js_open, w_jsobj}, {"jsmix", js_open, w_jsmix}, {"jsnew", js_open, w_jsnew},
};
#define NWORKS (sizeof works / sizeof *works)

/* ---- the guest ---- */

static HvMachine m;
static HvCpu cpu;
#define WINDOW_BITS 32
static int nwindows;

/* Each 4 GB of this process the guest touches is a RAM region of its own. All are made at the start and only placed
   here: the guest may be inside malloc. */
static int add_window(uint64_t va) {
    uint64_t base = va >> WINDOW_BITS << WINDOW_BITS;
    for (int i = 0; i < nwindows; i++)
        if (m.ram[i].pa == base) return 0;
    if (nwindows == HV_MAX_RAM) return 0;
    m.ram[nwindows].host = (uint8_t *)(uintptr_t)base;
    m.ram[nwindows++].pa = base;
    return 1;
}

/* svc #0x80 with the guest's registers; its carry flag comes back in *carry. */
static void pass_on(uint64_t *x, uint64_t *carry) {
    register uint64_t x0 __asm__("x0") = x[0], x1 __asm__("x1") = x[1], x2 __asm__("x2") = x[2], x3 __asm__("x3") = x[3],
        x4 __asm__("x4") = x[4], x5 __asm__("x5") = x[5], x6 __asm__("x6") = x[6], x7 __asm__("x7") = x[7], x16 __asm__("x16") = x[16];
    uint64_t c;
    __asm__ volatile("svc #0x80\n cset %0, cs" : "=r"(c), "+r"(x0), "+r"(x1) : "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6), "r"(x7), "r"(x16) : "cc", "memory");
    x[0] = x0, x[1] = x1, *carry = c;
}

static void on_exception(HvCpu *c) {
    uint32_t ec = (uint32_t)(c->esr_el1 >> 26) & 63, insn = 0;
    if (ec == HV_EC_SVC64) {
        uint64_t carry;
        if (c->x[16] == 328 || c->x[16] == 37 || c->x[16] == 521) { /* it is giving up: say where */
            uint64_t *fp = (uint64_t *)(uintptr_t)c->x[29], pc = c->elr_el1;
            for (int i = 0; i < 30; i++) {
                Dl_info d;
                fprintf(stderr, "  %llx %s\n", (unsigned long long)pc, dladdr((void *)(uintptr_t)pc, &d) && d.dli_sname ? d.dli_sname : "?");
                if (!fp) break;
                pc = fp[1], fp = (uint64_t *)(uintptr_t)fp[0];
            }
        }
        pass_on(c->x, &carry);
        c->spsr_el1 = (c->spsr_el1 & ~(1ull << 29)) | carry << 29;
    } else if ((ec == HV_EC_DABT_LOWER || ec == HV_EC_IABT_LOWER) && add_window(c->far_el1)) {
        /* memory seen for the first time */
    } else if (ec == HV_EC_UNKNOWN && ((insn = *(uint32_t *)(uintptr_t)c->elr_el1) & 0xffdfffe0u) == 0xd51ef1a0u) {
        /* S3_6_C15_C1_5, a thread's MAP_JIT pages writable or executable: the stores are this thread's, so it is flipped for real.
           The engine's own code must not be in such pages then (HV_JIT_SPLIT). */
        uint64_t v = (insn & 31) == 31 ? 0 : c->x[insn & 31];
        if (insn >> 21 & 1) {
            __asm__ volatile("mrs %0, S3_6_C15_C1_5" : "=r"(v));
            if ((insn & 31) != 31) c->x[insn & 31] = v;
        } else __asm__ volatile("msr S3_6_C15_C1_5, %0\n isb" :: "r"(v));
        c->elr_el1 += 4;
    } else if (ec == HV_EC_BRK && (c->esr_el1 & 0xfffc) == 0xc470) { /* a signature is wrong: the guest does not sign, and native code did */
        c->elr_el1 += 4;
    } else if (ec == HV_EC_UNKNOWN && ((insn = *(uint32_t *)(uintptr_t)c->elr_el1) & 0xfff00000u) == 0xd5300000u) { /* Apple's own counters */
        if ((insn & 31) != 31) c->x[insn & 31] = mach_absolute_time();
        c->elr_el1 += 4;
    } else {
        Dl_info d;
        int known = dladdr((void *)(uintptr_t)c->elr_el1, &d);
        fprintf(stderr, "guest exception: esr %llx far %llx pc %llx (%s) insn %08x\n", (unsigned long long)c->esr_el1, (unsigned long long)c->far_el1,
                (unsigned long long)c->elr_el1, known && d.dli_sname ? d.dli_sname : "?", *(uint32_t *)(uintptr_t)c->elr_el1);
        exit(1);
    }
    hv_eret(c);
}

static uint8_t *vectors, *stack;
#define STACK (16u << 20)
#define DONE_PC ((uint64_t)(uintptr_t)vectors + 0x2000)

static void guest_open(void) {
    setenv("HV_JIT_SPLIT", "1", 1); /* see on_exception */
    if (hv_machine_init(&m, 256 << 20) != 0) exit(1);
    m.stats_interval = getenv("HV_USER_STATS") != NULL;
    /* The guest may hold malloc's locks when a block ends: nothing the dispatcher does then may need them. */
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) m.seg_slots_cap[i] = 1 << 20, m.seg_slots[i] = calloc(1 << 20, 4);
    vectors = mmap(NULL, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    stack = mmap(NULL, STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    m.chain = 1;
    m.stop_pc = (uint64_t)(uintptr_t)vectors + 0x400;
    m.stop_pc2 = DONE_PC;
    for (uint64_t i = 0; i < HV_MAX_RAM; i++) hv_machine_add_ram(&m, ~0ull << 48 | i << WINDOW_BITS, 1ull << WINDOW_BITS, NULL, 0);
    int on_stack;
    add_window((uint64_t)(uintptr_t)guest_open), add_window((uint64_t)(uintptr_t)&on_stack), add_window((uint64_t)(uintptr_t)malloc);
    hv_cpu_reset(&cpu, &m);
    cpu.sctlr_el1 |= 1u << 14 | 1u << 15 | 1u << 26; /* DC ZVA, CTR_EL0, cache maintenance at EL0 */
    cpu.cntkctl_el1 = 3, cpu.el0_cnt = 3;
}

static void hook(HvCpu *c) {
    if (c->pc == DONE_PC) { c->halted = HV_HALT_HOST; return; }
    on_exception(c);
}

static void guest_run(void (*fn)(void)) {
    cpu.halted = 0;
    cpu.el = 0, cpu.spsel = 0;
    cpu.cpacr_el1 = 3u << 20;
    cpu.vbar_el1 = (uint64_t)(uintptr_t)vectors;
    cpu.sp = on_own_stack ? ((uint64_t)(uintptr_t)__builtin_frame_address(0) & ~15ull) - (1 << 20) : (uint64_t)(uintptr_t)stack + STACK - 256; /* well below what the engine uses */
    cpu.x[29] = 0, cpu.x[30] = DONE_PC;
    cpu.pc = (uint64_t)(uintptr_t)fn;
    uint64_t tp;
    __asm__("mrs %0, tpidrro_el0" : "=r"(tp));
    cpu.tpidrro_el0 = tp;
    m.stop_hook = hook;
    int r = hv_run(&cpu);
    if (r != HV_EXIT_HALT) { fprintf(stderr, "dispatcher returned %d at %llx\n", r, (unsigned long long)cpu.pc); exit(1); }
}

typedef struct { double cyc, ins; } Count;
int thread_selfcounts(int type, void *buf, size_t n); /* libsystem_kernel's; 1: this thread's instructions and cycles */
static Count now(void) {
    uint64_t c[2];
    if (thread_selfcounts(1, c, sizeof c)) { perror("thread_selfcounts"); exit(1); }
    return (Count){(double)c[1], (double)c[0]};
}

/* HV_CLEAR_US=N: every N microseconds the CPU is asked to drop its load sites (HV_SITES), as address-space switches and
   TLBIs make it; in both arms, so what the asking itself costs is in both. */
static _Atomic uint64_t clears;
static void *clearer(void *us) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint64_t next = mach_absolute_time(), step = (uint64_t)atoi(us) * 24;;) {
        uint64_t seq = hv_cpu_post(&cpu, HV_REQ_SITES);
        while (__atomic_load_n(&cpu.pc_state->ack_seq, __ATOMIC_ACQUIRE) < seq) usleep(1); /* none is merged with the next */
        clears++;
        uint64_t t = mach_absolute_time();
        for (next = next + step < t ? t : next + step; mach_absolute_time() < next;) __asm__("isb");
    }
}
/* As the app's kicker. */
static void *kicker(void *unused) {
    for (;; usleep(1000)) {
        if (m.hot > 0) hv_hot_sample(&m);
        hv_machine_kick_all(&m);
    }
    return unused;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
/* Median cycles and instructions of n runs. */
static Count measure(void (*fn)(void), int guest, int n) {
    double c[n], i[n];
    for (int k = 0; k < n; k++) {
        Count a = now();
        if (guest) guest_run(fn);
        else fn();
        Count b = now();
        c[k] = b.cyc - a.cyc, i[k] = b.ins - a.ins;
    }
    qsort(c, (size_t)n, 8, cmp), qsort(i, (size_t)n, 8, cmp);
    return (Count){c[n / 2], i[n / 2]};
}

static void set_knobs(const char *ab, int arm) {
    char s[512];
    snprintf(s, sizeof s, "%s", ab);
    for (char *l = NULL, *t = strtok_r(s, " ", &l); t; t = strtok_r(NULL, " ", &l)) {
        char *eq = strchr(t, '=');
        *eq++ = 0;
        char *comma = strchr(eq, ',');
        if (!hv_knob_set(&m, t, atoi(arm && comma ? comma + 1 : eq))) { fprintf(stderr, "no knob %s\n", t); exit(1); }
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); /* a performance core */
    int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 5;
    if (rounds > 32) rounds = 32;
    int warm = getenv("WARM") ? atoi(getenv("WARM")) : 3;
    int all_reps = getenv("REPS") ? atoi(getenv("REPS")) : 4; /* now: libperl replaces the environment */
    if (all_reps < 1 || all_reps > 32) all_reps = 32;
    const char *ab = getenv("HV_AB");
    guest_open();
    pthread_t ct;
    char *clear_us = getenv("HV_CLEAR_US"); /* now: libperl replaces the environment */
    if (clear_us) pthread_create(&ct, NULL, clearer, clear_us);
    pthread_t kt;
    void (*opened[NWORKS])(void);
    int nopen = 0;
    /* The native runs first, each in a child, so that the guest finds the program as it was opened; and before anything is
       opened here: a child does not get the parent's MAP_JIT memory. */
    Count natives[NWORKS];
    int wanted[NWORKS] = {0};
    for (size_t w = 0; w < NWORKS; w++) {
        wanted[w] = argc < 2;
        for (int i = 1; i < argc; i++) wanted[w] |= !strcmp(argv[i], works[w].name);
        if (!wanted[w]) continue;
        int fd[2];
        if (pipe(fd)) return 1;
        if (!fork()) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            works[w].open();
            measure(works[w].run, 0, works[w].open == js_open ? 40 : 2); /* JavaScriptCore compiles again and again what runs often */
            Count n = measure(works[w].run, 0, rounds);
            _exit(write(fd[1], &n, sizeof n) != sizeof n);
        }
        close(fd[1]);
        if (read(fd[0], &natives[w], sizeof natives[w]) != sizeof natives[w]) { fprintf(stderr, "%s: no native run\n", works[w].name); return 1; }
        close(fd[0]);
    }
    pthread_create(&kt, NULL, kicker, NULL);
    for (size_t w = 0; w < NWORKS; w++) {
        if (!wanted[w]) continue;
        Count n = natives[w];
        int seen = 0;
        for (int i = 0; i < nopen; i++) seen |= opened[i] == works[w].open;
        /* Once here as well: what is looked up the first time (Objective-C methods) asks dyld, which the guest cannot run. */
        if (!seen) works[w].open(), works[w].run(), opened[nopen++] = works[w].open;
        if (works[w].open == js_open) measure(works[w].run, 1, 40);
        printf("%-9s native %7.1fM cyc %7.1fM ins |", works[w].name, n.cyc / 1e6, n.ins / 1e6);
        if (!ab) {
            measure(works[w].run, 1, 3);
            Count j = measure(works[w].run, 1, rounds);
            printf(" jit %7.1fM cyc (%.2fx) %7.1fM ins (%.2fx)\n", j.cyc / 1e6, j.cyc / n.cyc, j.ins / 1e6, j.ins / n.ins);
            continue;
        }
        double c[2][32], in[2][32], missed[2] = {0}, taken[2] = {0};
        int reps = all_reps;
        uint64_t c0 = 0;
        __typeof__(m.hot_stats) h0;
        Count n0 = {0, 0};
        for (int k = 0; k < reps; k++)
            for (int arm = 0; arm < 2; arm++) {
                set_knobs(ab, arm);
                memcpy(&h0, &m.hot_stats, sizeof h0);
                measure(works[w].run, 1, warm); /* translate, chain, fill the caches */
                if (!k && !arm) c0 = clears, n0 = now();
                HvSiteStat was = cpu.site_stat;
                Count j = measure(works[w].run, 1, rounds);
                missed[arm] += (double)(cpu.site_stat.misses - was.misses) / rounds / reps, taken[arm] += (double)(cpu.site_stat.taken - was.taken) / rounds / reps;
                c[arm][k] = j.cyc, in[arm][k] = j.ins;
            }
        double d[32], lo, hi;
        for (int k = 0; k < reps; k++) d[k] = c[1][k] / c[0][k] - 1;
        for (int arm = 0; arm < 2; arm++) qsort(c[arm], (size_t)reps, 8, cmp), qsort(in[arm], (size_t)reps, 8, cmp);
        qsort(d, (size_t)reps, 8, cmp), lo = d[0], hi = d[reps - 1];
        double a = (c[0][(reps - 1) / 2] + c[0][reps / 2]) / 2, b = (c[1][(reps - 1) / 2] + c[1][reps / 2]) / 2;
        printf(" A %.2fx %7.1fM ins  B %.2fx %7.1fM ins | B/A cyc %+.1f%% (pairs %+.1f..%+.1f, middle %+.1f) ins %+.1f%%", a / n.cyc, in[0][1] / 1e6, b / n.cyc, in[1][1] / 1e6,
               100 * (b / a - 1), 100 * lo, 100 * hi, 50 * (d[(reps - 1) / 2] + d[reps / 2]), 100 * (in[1][1] / in[0][1] - 1));
        if (hv_knob[HV_K_SITESTAT]) printf(" | site misses a run %.0f, %.0f (another's entry %.0f, %.0f)", missed[0], missed[1], taken[0], taken[1]);
        if (clear_us) printf(" | %.1f clears/Mcyc", (double)(clears - c0) / (now().cyc - n0.cyc) * 1e6);
        if (m.hot) printf(" | B's last: %llu samples, %llu stops, %llu translated again", (unsigned long long)(m.hot_stats.samples - h0.samples), (unsigned long long)(m.hot_stats.looks - h0.looks), (unsigned long long)(m.hot_stats.made - h0.made));
        printf("\n");
    }
    if (getenv("HV_DUMP")) { /* every translated block: VA, guest words, hot host words */
        FILE *f = fopen(getenv("HV_DUMP"), "wb");
        for (uint32_t ch = 0; f && ch < m.nblock_chunks; ch++)
            for (uint32_t i = 0; i < m.chunk_len[ch]; i++) {
                HvBlock *b = &m.blocks[(size_t)ch * m.block_chunk + i];
                uint64_t hdr[3] = {b->pa, b->ninsns, (uint64_t)(uintptr_t)b->code};
                fwrite(hdr, sizeof hdr, 1, f);
                fwrite((const void *)(uintptr_t)b->pa, 4, b->ninsns, f);
            }
        if (f) fclose(f);
    }
    return 0;
}
