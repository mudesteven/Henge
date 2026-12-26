// SPDX-License-Identifier: GPL-2.0-or-later
import Foundation

/// What the current network path offers, copied from NWPath by the app so this file stays Foundation-only.
struct NetworkPathSnapshot: Equatable {
    var isSatisfied: Bool
    var usesWiFi: Bool
    var usesCellular: Bool
    var usesWired: Bool
}

enum NetworkSituation: Equatable {
    case wifi
    case cellularOnly
    case wired
    case offline

    init(_ path: NetworkPathSnapshot) {
        if !path.isSatisfied {
            self = .offline
        } else if path.usesWiFi {
            self = .wifi
        } else if path.usesWired {
            self = .wired
        } else {
            // A satisfied path with no known interface type is not the cellular case: it keeps the plain VPN advice.
            self = path.usesCellular ? .cellularOnly : .wifi
        }
    }
}

/// What the user can be offered to do next.
enum JITAdviceAction: Equatable {
    case connectLocalDevVPN
    case pairAgain
}

struct JITAdvice: Equatable {
    var message: String
    var actions: [JITAdviceAction]
}

/// Why the built-in helper could not reach this device, read from its error text.
enum JITConnectionProblem: Equatable {
    /// Nothing answered at LocalDevVPN's address: the VPN is off or not routing, or iOS sent the connection elsewhere.
    case unreachable
    /// The device closed the connection, usually because it no longer accepts
    /// this pairing (every new pairing replaces the last).
    case pairing
    /// The helper could not fetch Apple's Developer Disk Image from GitHub (doronz88/DeveloperDiskImage). GitHub's raw
    /// files answer 503 now and then (2026-12-26: one of three tries for Image.dmg.trustcache), and a retry gets them.
    case download

    init?(helperMessage: String) {
        let text = helperMessage.lowercased()
        let has = { (needles: [String]) in needles.contains(where: text.contains) }
        // First: the download's own error can say "timed out", which is not LocalDevVPN's fault.
        if has(["failed to download developer disk image"]) {
            self = .download
        } else if has(["connectionreset", "connection reset", "device refused connection"]) {
            self = .pairing
        } else if has(["connectionrefused", "connection refused", "timedout", "timed out",
                       "networkunreachable", "network unreachable", "hostunreachable",
                       "host unreachable", "no route"]) {
            self = .unreachable
        } else {
            return nil
        }
    }
}

enum JITNetworkAdvice {
    static func advice(forHelperMessage helperMessage: String, situation: NetworkSituation) -> JITAdvice? {
        guard let problem = JITConnectionProblem(helperMessage: helperMessage) else { return nil }
        if problem == .download {
            return JITAdvice(
                message: "Henge couldn't download Apple's Developer Disk Image from GitHub. Check that this iPad is "
                       + "online by opening github.com in Safari, and turn off content blockers and other VPNs for a "
                       + "moment. Keep LocalDevVPN connected, then try again.",
                actions: [])
        }
        if problem == .pairing {
            return JITAdvice(
                message: "This device closed the connection, which usually means it no longer accepts "
                       + "Henge's pairing. Pair again, and check that LocalDevVPN is connected.",
                actions: [.pairAgain, .connectLocalDevVPN])
        }
        guard situation == .cellularOnly else {
            return JITAdvice(message: "Henge couldn't reach this device. Connect LocalDevVPN, then try again.",
                             actions: [.connectLocalDevVPN])
        }
        return JITAdvice(
            message: "LocalDevVPN can show Connected while iOS still sends Henge's connection over cellular. "
                   + "Turn Cellular Data off in Control Center, wait 2 seconds, then turn it back on. "
                   + "Or join any Wi-Fi once; a hotspot works. "
                   + "Keep LocalDevVPN connected, turn off other VPNs such as Tailscale, then try again.",
            actions: [.connectLocalDevVPN])
    }
}

enum JITRetryDecision: Equatable {
    case retry(after: TimeInterval)
    case giveUp
}

/// Whether to try the helper again by itself after it failed to connect.
///
/// On cellular, iOS tends to send the first connection to 10.7.0.1 out over the mobile network instead of through
/// LocalDevVPN, and later ones go through. So an unreachable error on cellular is retried: at most 2 retries (3
/// attempts in all), 4 seconds apart -- long enough for the routing to settle, short enough to feel like one try.
/// A failed Developer Disk Image download is retried on any network that is up, 5 then 10 seconds later: GitHub's
/// passing 503s clear in seconds.
enum JITRetryPolicy {
    static let maxAttempts = 3

    /// Shown while waiting to try attempt `nextAttempt` (the first retry is attempt 2).
    static func statusText(nextAttempt: Int, problem: JITConnectionProblem = .unreachable) -> String {
        problem == .download
            ? "Downloading the Developer Disk Image again (\(nextAttempt) of \(maxAttempts))…"
            : "Retrying over LocalDevVPN (\(nextAttempt) of \(maxAttempts))…"
    }

    static func decision(situation: NetworkSituation, problem: JITConnectionProblem, attempt: Int) -> JITRetryDecision {
        guard attempt < maxAttempts else { return .giveUp }
        switch problem {
        case .download: return situation == .offline ? .giveUp : .retry(after: 5 * TimeInterval(attempt))
        case .unreachable: return situation == .cellularOnly ? .retry(after: 4) : .giveUp
        case .pairing: return .giveUp
        }
    }
}
