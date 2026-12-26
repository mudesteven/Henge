# macOS 27 on an iPad Pro M2: what this fork changes, and how to check it

This fork (`mudesteven/Henge`) is tuned for running a macOS 27 Mac every day on an iPad Pro M2
(iPad14,3–6; 4 performance and 4 efficiency cores; 8 GB, or 16 GB on 1–2 TB models).
Nothing here has run on that iPad yet. The engine changes were measured on a Mac host, so the
on-device checks below are what decide whether each change stays.

## Branches

| Branch | What it is |
|---|---|
| `macos27-perf` | The everyday branch: the changes below, each reviewed and tested on the Mac host. |
| `macos27-ring` | `macos27-perf` plus upstream #186 (code cache as a ring of 8 segments, so a full cache drops its oldest eighth instead of everything; inlined hot sysregs). It has been reviewed with no bugs found and stress-tested on the Mac host (523K evictions, 0 mismatches), but has never booted a guest. Try it once `macos27-perf` is known to be good. |

## What is in `macos27-perf`

- **#250**: translated-block records 80 → 64 bytes, ~10% less code in rarely-run paths, and
  per-CPU interrupt-controller refresh (11.8% less vCPU time on an idle timer on the Mac). It also
  fixes two existing GIC bugs: an IROUTER access past the route table, and a route write that left
  an interrupt on the wrong CPU.
- **#218, part**: `HV_SYNC_WAIT=1` and `HV_RANGE_DROP=256` by default (fewer stalls waiting for
  other CPUs to acknowledge TLB invalidations). On iOS, `HV_GROUPS=1` (+11% frames on an iPad;
  +12.9% on the Mac's memory benchmark) and `HV_PVG_VBLANK=1`. Its relaxed race check
  (`ijc_fills_elsewhere`) is **left out**: it could leave a stale branch-cache entry while
  another CPU fills the same slot.
- **Per-CPU counters**: every dispatcher entry, helper call, exception and refill used to bump a
  counter shared by all CPUs. These now live in each CPU's own cache lines. In a dispatcher-heavy
  stress test with stats on (as the app runs), 4 CPUs went from 81–100 to 33–50 ms and 6 CPUs from
  123–135 to 39–44 ms. One CPU is unchanged.
- **`HV_STATS_DEEP=0` on iOS**: the stats line stays. Its costly diagnostics are off: a second page
  walk per missed access, and a walk of every translated block (~1.7M) on CPU 0 every 10 s.
- **#214, part**: Henge stays awake in the background (silent audio; Settings → In the Background),
  and a running Mac waits, paused, while you are away. An **8 GB iPad gets a 3 GB Mac and a 1 GB
  code cache** (an 8 GB M4 iPad Pro was closed by iOS 4.4 minutes into macOS 27 with 4 GB + 1.5 GB).
  Memory logging is added. The memory balloon default is **left out** (untried on a phone, possible
  page-corruption path, an unexplained guest panic in its only test).
- **Display**: a missing Metal drawable is retried after 16 ms, not 100 ms.

## Checked with a real macOS 27.2 guest (Mac host, 2026-12-25)

The Mac tool (`hengevm`) runs the same engine as the app, minus the iOS shell. I installed macOS 27.2
(26B123) with it from Apple's restore image (`--install`, about 10 minutes). macOS finished its
post-install restarts and reached Setup Assistant. Each build then booted the same APFS clone of
that disk, with 4 vCPUs and 4 GB, as on the M2:

| Run | Hello screen | Restarts / panics | Host CPU on the Hello screen (s per 10 s) |
|---|---|---|---|
| `main` (×2) | 30–40 s | 0 / 0 | 32.5, 26.6 |
| `macos27-perf` (×2) | 30–50 s | 0 / 0 | 31.5, 26.2 |
| `macos27-ring` (×2) | 30–40 s | 0 / 0 | 34.5, 34.8 (back to back with perf: 26.6 against 26.2) |
| `macos27-perf` with the iOS defaults | 30 s | 0 / 0 | 26.3 |
| `macos27-ring` with the iOS defaults | 30 s | 0 / 0 | 27.0 |

The iOS defaults are `HV_GROUPS=1 HV_PVG_VBLANK=1 HV_STATS_DEEP=0 HV_HZ=60 HV_FLUSH=2`. The
screenshot interval was 10 s. The host's load changed between runs, so only runs made close in time
are comparable. On those, the three builds use the same CPU within noise.

- **Ring branch:** traps on MRS from about 110K/s to 34–51K/s, and on MSR by about 30%, through
  the inlined system registers.
- **Bottom line:** all three builds and both default sets boot macOS 27 and run Setup Assistant with
  no restarts or panics and a clean display.

### To a desktop, and Safari (`macos27-perf`, 4 vCPUs, 4 GB)

A script (`HV_INPUT_FILE`) clicked through all of Setup Assistant, made a local account, and used the
desktop. The script's clicks needed the pointer fix in this branch: on the Mac, before it, clicks
landed wherever the pointer already was.

- Setup Assistant to the desktop: about 25 minutes, most of it the script waiting on screenshots.
  Account creation and the first login are the slow parts, at a few minutes each.
- Desktop widgets loaded, including Weather, so networking works.
- Safari opened in under 45 s from the Dock click. Wikipedia's front page, a search and the full
  Stonehenge article, images and map included, each loaded in under 40 s.
- About 3 of the 4 vCPUs were busy on average (84 CPU-minutes in 28 minutes). The process used
  5.8 GB resident for the 4 GB guest.
- Apple menu > Shut Down ended in `guest requested shutdown`. On the way, the kernel raised the
  same undefined-instruction trap (`e7ffdeff`) 100 times. The next boot went to the login screen and
  logged in to a clean desktop, with no "restarted because of a problem" report.
- The set-up disk is kept as `~/HengeTest/mac27-desktop` (user `henge`, password `henge`), so later
  comparisons can start from the desktop.

### With the 8 GB iPad's limits (3 GB Mac, 1 GB code cache, the iOS engine defaults)

The same desktop disk, booted with `--ram 3072`, `HV_JIT_MB=1024` and `HV_GROUPS=1 HV_PVG_VBLANK=1
HV_STATS_DEEP=0 HV_HZ=60 HV_FLUSH=2`. The workload was login, Safari, Wikipedia, an article, then
Notes, Calendar and System Settings, all open at once.

- Everything opened, with no panics.
- **The code cache filled:** 1 GB, about 3.2-3.3M blocks of about 320 bytes each. It evicted 39-58
  times in 5-7 minutes, at about 47 ms each, so 1.8-2.8 s in all. There were no full flushes.
  `macos27-ring`, which evicts a segment at a time, did no better here: 39 evictions and 1.8 s,
  against 44 and 2.1 s on `macos27-perf` over the same steps.
- **Peak footprint was 5.32 GB on the Mac.** 2.4 GB of that was ParavirtualizedGraphics IOSurfaces,
  which the iPad's own display code does not have. 1.8 GB was untagged (the touched guest RAM and
  the code) and 0.73 GB was large mallocs: the block and chain tables, which are sized for the
  1 GB cache.
- **Estimate for the iPad:** 3 GB guest + 1 GB code + about 0.7 GB tables + display. That is about
  5-5.2 GB, under the 5.5 GB limit at which the app picks the 1 GB cache, with little room. On the
  iPad, watch the footprint line in the log. If iOS closes Henge, set the code cache to 512 MB in
  Settings before you lower the Mac's memory.

The iOS shell (memory caps, background keep-alive, Instant Resume) and the M2's thermals remain to
be checked on the iPad.

## Checked on the iPad Pro M2 (iPadOS 27.0.1, 8 GB, 2026-12-26)

`macos27-ring` with 4 vCPUs, 3072 MB of guest RAM and a 1 GB code cache. These runs were driven
remotely with Autopilot, on a separate test copy of the app (`com.henge.app.dev`).

| Check | Result |
|---|---|
| JIT | Turned on by the built-in helper in 3–8 s. |
| Boot to the login screen | About 2½ minutes. |
| Login to a usable desktop | About 2½ minutes. |
| Opening Safari | It opened, showing its Start Page. |
| Memory | Henge used about 3.0 GB. iOS still left about 2.1 GB before its limit. No jetsam. |
| Guest RAM | 3072 MB on every start, including three starts in one process and a restart from inside macOS (fixed in 737c2f1, see below). |
| Heat and stability | `thermal Normal` throughout a 25-minute session that loaded 6 websites in Safari and opened Notes and System Settings 6 times. No guest panic or restart. |
| Code cache | 0 full flushes. Each eviction stops every CPU: 96 ms before a366c4d, 76 ms after it (127 evictions in 25 minutes). |
| Background and back | Fixed in this branch: the Mac now runs on even when Henge comes back inactive (see below). |
| GPU crash | A 45-minute session crashed after 22 minutes: the GPU driver faulted creating a render pipeline (upstream issue #102). With the fix from upstream PR #188 (94d2be5), the same 39-minute session ran with no crash. |
| Long background stay | 20 minutes in the background with the Mac paused: woke to its desktop, live. |
| Instant Resume, with iOS closing Henge | Saved in 3.7 s (1.18 GB). Resumed in **0.7 s**, Safari still open. |

During login, translation took 8–14% of the time. Waiting on other CPUs and locks (tlbi acks,
the translation lock) took about 2% of one CPU. On the 15.6.1 guest with 6 vCPUs, the tlbi ack
waits had taken 30% of one CPU. So use 4 vCPUs on this iPad.

The background bug: Henge brought back while the screen is asleep, or while it sits behind Control
Center, stays *inactive*. The Mac paused for the background was only resumed on *active*, so it
stayed paused. The log showed `scene inactive, Mac state 4`. Coming back from the background now
resumes it either way.

The restart bug: after a Mac ends, iOS reuses its address space, and the largest free piece is
then about the old RAM's size or nothing at all. Keeping 512 MB back from that piece shrank the
Mac at every restart. Using the piece whole made the restart fail. Now the old RAM's range stays
reserved, with its pages given back, and the next Mac maps its RAM there.

### CPU: benchmarks in the guest's Terminal

`perl` loop, 60 process spawns, `gzip -9` of the word list, timed with `/usr/bin/time -p`:

| | perl | spawns | gzip |
|---|---|---|---|
| iPad, macOS 27 guest | 0.29–0.31 s | 0.41–0.50 s | 0.56–0.58 s |
| Mac host, native | 0.10 s | 0.11 s | 0.27 s |

Thirteen rounds alternated these settings live (`knob`), with the code cache flushed before each
round: `HV_RECHECK=0`, `HV_SUPERBLOCKS=1` and `HV_MOVIMM=1`. None of them moved the numbers
beyond round-to-round noise, so the defaults stay.

A profile of login and app launches (`HV_PROF_IOS=2`) put 75–80% of busy time in translated
code. Of that, 21% was waiting on software-TLB entries that were not in the L1 cache. The TLB is
2 MB per vCPU, and table-major is already the default.

**For daily use:** turn on Instant Resume (Settings). Without it, every time iOS closes Henge you
pay a full boot and login, about 5 minutes.

## Building

`ios/scripts/package_ipa.sh` needs Husk's prebuilts (`ios/scripts/fetch_deps.sh`, `HUSK=` path) and
`xcodegen` (`brew install xcodegen`).

## On the iPad: what to check

Use the same Mac, the same macOS 27 build and the same session plan for every run.
For example: boot, log in, open Safari and three apps, scroll, then leave it idle for 5 minutes.
Do each comparison at least twice, alternating which build or setting goes first. The iPad gets hot
after 1.5–2 minutes, which slows it down by up to three times, so compare runs of the same length
from a cold start.

Settings go in `Documents/henge-env.txt` (one `NAME=value` per line, read when a Mac starts).

1. **Upstream `main` vs `macos27-perf`**, with stats lines (`HV_STATS=10` is the default). Compare:
   - `blocks …M/s` and `% idle` on the `stats` line
   - `waits: tlbi acks …%` (share of one CPU spent waiting)
   - `full N` flushes
   - the time to the desktop
2. **8 GB iPad only: survival.** Run a 20-minute session with Safari and a few apps. Look for
   `memory-warning`, `pressure` and the `footprint[…]` lines. Henge should still be running at
   the end.
3. **vCPUs: 3 vs 4** (the M2 has 4 performance cores, and the display and iPadOS UI need some too).
   Compare the `waits: tlbi acks` lines and "off a core" on the `tlbi ack waits by length` line.
4. **Grouped accesses**: Settings → Grouped memory accesses on vs off.
5. **`macos27-ring` vs `macos27-perf`**, once 1–4 are settled. Compare:
   - `full` flushes (should be 0) against evictions and their time on the stats line
   - the 112–268 ms pauses a full flush causes, which should be gone
   - any guest panic or app crash, the main risk of this branch
6. **Background.** Leave Henge for a minute (Messages, lock screen) and come back. The Mac
   should be paused, not closed. The log shows
   `the Mac waits, paused, while Henge is in the background`.

For a bug report, add `HV_STATS_DEEP=1` to bring the full stats diagnostics back.

## Settings that help

- **Wallpaper:** use a still wallpaper and set the screen saver to Never. A moving wallpaper is
  decoded on the emulated CPUs.
- **macOS accessibility:** turn on Reduce Motion and Reduce Transparency.
- **Refresh rate:** 60 Hz. Use 30 Hz for heavy work. 120 Hz halves the CPU left for apps.
- **First boot:** start from a prepared image, so the first session doesn't spend minutes in Setup
  Assistant and indexing.
