import Foundation

/// Engine settings, without a rebuild. Defaults below, then the Performance settings,
/// then Documents/henge-env.txt (KEY=VALUE per line, # comments; {Documents} in a value is that folder) overrides them all.
/// Applied at launch and again before each Mac starts, so changes need no relaunch.
enum EngineTuning {
    static let refreshKey = "henge.perf.hz"
    static let superblocksKey = "henge.perf.superblocks"
    static let wfiSpinKey = "henge.perf.wfiSpin"
    static let fastFlushKey = "henge.perf.fastFlush"
    static let groupsKey = "henge.perf.groups"
    static let sitesKey = "henge.perf.sites"

    static let defaults: [String: String] = [
        // 60, not 120: every frame macOS draws is emulated and replayed, so 120 Hz
        // halves the CPU left for apps for animation few will notice.
        "HV_HZ": "60",         // the refresh rate macOS is told its display has
        "HV_WFI_SPIN": "0",    // microseconds an idle CPU watches for work before sleeping
        "HV_FLUSH": "2",       // disk flush: F_BARRIERFSYNC, ordered but without a full fsync
        // On for devices: an iPad measured 11% more frames with accesses grouped (one TLB check for several on one
        // base register) and far fewer display freezes with the refresh event (issue #164). The Mac tool leaves both off.
        "HV_GROUPS": "1",
        // Loads and stores remember the page they used last. M2 iPad, 2026-12-26: gzip -24% time, perl -13%, JavaScript 0 to -15%,
        // but process starts +8%. The Mac tool leaves both off.
        "HV_SITES": "2",
        "HV_GSITES": "14",
        // Sites only for hot code (HV_HOT=4), and blocks without plain copies of their groups (HV_NO_COPIES=1, code 18-24%
        // smaller). M2 iPad, 2026-12-27, against sites everywhere: process starts -11%, gzip -2%, perl +4%, CPU while opening
        // apps -17 to -19%; against no sites: JavaScript object creation -5%, object-heavy code +6%.
        "HV_HOT": "4",
        "HV_NO_COPIES": "1",
        // A site's check for one 2-, 4- or 8-byte access in 5 words, not 7 (the address rotated: page and alignment in one
        // AND). M2 iPad, 2026-12-31, JavaScriptCore in macOS 27: object creation -10% time (7.3 s to 6.6 s), mixed -4%;
        // Speedometer 3.0 unchanged (5.34, 5.36: it waits more than it computes).
        "HV_SITE_ROT": "1",
        // A broadcast TLBI waits for the other CPUs at the next DSB, not at once: xnu's runs of TLBIs wait once.
        // M2 iPad, 2026-12-31: ack waits per second down a third, Speedometer +1% (within noise).
        "HV_TLBI_DEFER": "1",
        // xnu's local TLBI VMALLE1 (a switch between shared regions, ~950/s in Safari) empties the TLB but keeps the
        // branch caches, checked by a walk. M2 iPad, 2026-12-31: branch-cache fills -40% (1.1M/s to 0.4-0.8M/s, 163 ns each)
        // for 27 us per kept VMALLE1, about 4% of a CPU saved; Speedometer 3.0 unchanged (5.37, 5.31).
        "HV_VMALL_KEEP": "1",
        "HV_PVG_VBLANK": "1",
        // No HV_BALLOON default (#214 set "0"), so MemoryRelief (KeepAlive.swift) finds no balloon and does nothing:
        // the balloon is untried on a phone, it can punch a whole 16 KB page for a 4 KB one the guest lists
        // (devices/virtio_balloon.c), and #214's one test run had an unexplained guest panic. HV_BALLOON=0 in
        // henge-env.txt turns it on.
        "HV_STATS": "10",      // seconds between engine stats lines in the log; 0 = off
        // The stats line stays, without the diagnostics that cost the guest time: a second page walk per slow access
        // that missed the TLB and per lookup miss, and a walk of every translated block at each line (~1.7M on a
        // device, on CPU 0, every 10 s). HV_STATS_DEEP=1 in henge-env.txt brings them back for a bug report.
        "HV_STATS_DEEP": "0",
    ]

    static func apply() {
        var env = defaults
        let d = UserDefaults.standard
        if [30, 120].contains(d.integer(forKey: refreshKey)) { env["HV_HZ"] = String(d.integer(forKey: refreshKey)) }
        if d.bool(forKey: superblocksKey) { env["HV_SUPERBLOCKS"] = "1" } else { unsetenv("HV_SUPERBLOCKS") }
        if d.object(forKey: groupsKey) as? Bool == false { env["HV_GROUPS"] = "0" }
        if d.object(forKey: sitesKey) as? Bool == false { env["HV_SITES"] = "0"; env["HV_GSITES"] = "0"; env["HV_HOT"] = "0" }
        if d.bool(forKey: wfiSpinKey) { env["HV_WFI_SPIN"] = "50" }
        if d.object(forKey: fastFlushKey) as? Bool == false { env["HV_FLUSH"] = "0" }
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        // GPU command trace: on while Documents/trace-on exists (it is checked every frame, so it can be toggled live).
        env["HV_PVG_TRACE_FILE"] = docs.appendingPathComponent("trace-on").path
        let url = docs.appendingPathComponent("henge-env.txt")
        if let text = try? String(contentsOf: url, encoding: .utf8) {
            for raw in text.split(whereSeparator: \.isNewline) {
                let line = raw.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init)?
                    .trimmingCharacters(in: .whitespaces) ?? ""
                guard let eq = line.firstIndex(of: "="), eq != line.startIndex else { continue }
                // {Documents} stands for this folder: its absolute path changes when Henge is reinstalled.
                env[String(line[..<eq]).trimmingCharacters(in: .whitespaces)] = String(line[line.index(after: eq)...])
                    .trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "{Documents}", with: docs.path)
            }
        }
        for (k, v) in env.sorted(by: { $0.key < $1.key }) {
            setenv(k, v, 1)
            HengeLog.log("tuning", "\(k)=\(v)")
        }
    }
}
