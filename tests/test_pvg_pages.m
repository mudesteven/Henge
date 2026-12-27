/* The display's replay writes into guest memory for the guest's GPU commands. The guest may give an object's pages to
   another process between two jobs, so a job must write to the pages the task's table names now, and never to the ones
   the object had before: also for an object that only a command names, not the job's resource list.

   The guest here is this file: a task's page table and one buffer object in RAM, and jobs that ask for the tile size
   (render command 164, written by the CPU: 32x32 is 0x00200020) and fill the buffer (blit command 306, by the GPU).
   Without a Metal GPU that has tiles there is nothing to test. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pvg_lite.h"
#include "vmapple.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static HvMachine machine;
static HvCpu cpus[2];
static HvVmapple board;
static HvPvgMetal *metal;
static uint64_t ram_pa;
static uint32_t stamp;
static int failures;

enum { ROOT_RING, ROOT, LEAF, LOW, OBJECTS, COMMANDS, PAGE_A, PAGE_B, NPAGES }; /* 16 KB pages of guest RAM */
enum { TASK = 3, REF = 5, VPAGE = 9, COMMANDS_VPAGE = 7 };

static uint8_t *page(int i) { return hv_phys_ptr(&machine, ram_pa + ((uint64_t)i << 14), 0x4000); }
static uint32_t number(int i) { return (uint32_t)((ram_pa >> 14) + (uint64_t)i); }
static void reg(uint32_t off, uint32_t v) { hv_phys_write(&machine, VMAPPLE_GFX + off, &v, 4); }

/* One job without a resource list: its command buffer is n bytes of encoder type `type`. */
static void job(uint32_t type, const void *records, uint32_t n) {
    uint32_t *c = (uint32_t *)page(COMMANDS);
    c[0] = n, c[1] = type;
    memcpy(c + 2, records, n);
    uint32_t *cmd = calloc(10, 4);
    cmd[0] = 0x43, cmd[1] = 40, cmd[2] = ++stamp, cmd[3] = TASK, cmd[4] = 0, cmd[5] = 1;
    uint64_t at[2] = {(uint64_t)COMMANDS_VPAGE << 14, n + 8};
    memcpy(cmd + 6, at, 16);
    hv_pvg_metal_submit(metal, board.pvg, 1, cmd, 40);
    hv_pvg_metal_quiesce(metal);
}

static void tile_size(void) {
    uint8_t rec[8 + 0x248 + 8 + 12] = {0};
    uint32_t pass[2] = {26, 8 + 0x248}, size[5] = {164, 20, REF, 0, 0};
    uint64_t wh[2] = {64, 64};
    memcpy(rec, pass, 8), memcpy(rec + 8 + 0x238, wh, 16), memcpy(rec + 8 + 0x248, size, 20);
    job(0, rec, sizeof rec);
}

static void fill(uint8_t value) {
    uint8_t rec[32] = {0};
    uint32_t head[3] = {306, 32, REF};
    uint64_t range[2] = {0, 64};
    memcpy(rec, head, 12), memcpy(rec + 12, range, 16), rec[28] = value;
    job(2, rec, sizeof rec);
}

static void check(const char *what, int ok) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static int all(int pg, uint8_t v) {
    const uint8_t *p = page(pg);
    for (int i = 0; i < 0x4000; i++)
        if (p[i] != v) { printf("     byte %d is %02x, not %02x (first word %08x)\n", i, p[i], v, *(const uint32_t *)p); return 0; }
    return 1;
}

static void give(uint32_t to) { ((uint32_t *)page(LEAF))[VPAGE] = to; } /* the task's page table, as the guest changes it */
static void clear(void) { memset(page(PAGE_A), 0xaa, 0x4000), memset(page(PAGE_B), 0xbb, 0x4000); }

int main(void) {
    alarm(60);
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple4]) {
            puts("skipped: no Metal GPU with tiles here");
            return 0;
        }
    }
    HvCfgParams cfg = {.nr_cpus = 2};
    if (hv_machine_init(&machine, 4 << 20) || hv_vmapple_create(&board, &machine, cpus, 64 << 20, NULL, NULL, &cfg, NULL)) return 1;
    hv_vmapple_reset_cpu(&board);
    ram_pa = VMAPPLE_MEM + (32 << 20);
    if (!page(NPAGES)) return 1;
    for (int i = 0; i < NPAGES; i++) memset(page(i), 0, 0x4000);

    /* The task: its root names a one-level table, given with root command 0x38. */
    uint32_t *root = (uint32_t *)page(ROOT), *leaf = (uint32_t *)page(LEAF);
    root[0] = number(LEAF), root[1] = 1;
    leaf[1] = number(OBJECTS); /* offset 0x4000: where the list of a driver that sends no 0x44 is */
    leaf[2] = number(LOW);
    leaf[COMMANDS_VPAGE] = number(COMMANDS);
    uint32_t *ring = (uint32_t *)(page(ROOT_RING) + 0x400);
    ring[0] = 0x38, ring[1] = 28, ring[2] = 1, ring[3] = TASK << 1, ring[6] = number(ROOT);
    reg(0x1030, number(ROOT_RING)), reg(0x1010, 0x400), reg(0x1004, 0x1000), reg(0x1008, 28);

    /* Object REF: a buffer of one page at VPAGE. */
    uint32_t *entry = (uint32_t *)page(OBJECTS) + REF * 3;
    entry[0] = 16 << 8 | 1, entry[1] = 2 << 14;
    uint32_t *buffer = (uint32_t *)page(LOW);
    buffer[0] = 0x4000, buffer[2] = VPAGE;

    metal = hv_pvg_metal_create(board.pvg);
    if (!metal) return 1;
    clear(), give(number(PAGE_A));
    tile_size();
    uint32_t size = *(uint32_t *)page(PAGE_A);
    printf("     tile size %u x %u\n", size & 0xffff, size >> 16);
    check("the tile size goes to the buffer's page", size != 0xaaaaaaaa && size && all(PAGE_B, 0xbb));

    clear(), give(number(PAGE_B)); /* page A is another process's now */
    tile_size();
    check("moved: the old page is left alone (tile size)", all(PAGE_A, 0xaa));
    check("moved: the new page gets the tile size", *(uint32_t *)page(PAGE_B) == size);

    clear(), give(0); /* unmapped: nowhere to write */
    tile_size();
    check("unmapped: no page is written (tile size)", all(PAGE_A, 0xaa) & all(PAGE_B, 0xbb));

    give(number(PAGE_A));
    tile_size(); /* so that the mapping is page A's again, however the fill looks at it */
    clear();
    fill(0x11);
    check("the GPU's fill goes to the buffer's page", page(PAGE_A)[0] == 0x11 && page(PAGE_A)[63] == 0x11 && all(PAGE_B, 0xbb));
    clear(), give(number(PAGE_B));
    fill(0x22);
    check("moved: the old page is left alone (fill)", all(PAGE_A, 0xaa));
    check("moved: the new page is filled", page(PAGE_B)[0] == 0x22 && page(PAGE_B)[63] == 0x22);

    hv_pvg_metal_destroy(metal);
    hv_vmapple_destroy(&board);
    hv_machine_free(&machine);
    printf("%d failures\n", failures);
    return failures != 0;
}
