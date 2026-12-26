import Foundation

@main
struct JITAdviceTests {
    static func main() {
        // Situation: Wi-Fi.
        let onWiFi = NetworkPathSnapshot(isSatisfied: true, usesWiFi: true, usesCellular: false, usesWired: false)
        precondition(NetworkSituation(onWiFi) == .wifi)

        // Situation: cellular data is the only way out.
        let onCellular = NetworkPathSnapshot(isSatisfied: true, usesWiFi: false, usesCellular: true, usesWired: false)
        precondition(NetworkSituation(onCellular) == .cellularOnly)

        // Situation: no usable path at all, whatever interfaces are listed.
        let offline = NetworkPathSnapshot(isSatisfied: false, usesWiFi: true, usesCellular: true, usesWired: false)
        precondition(NetworkSituation(offline) == .offline)

        // Situation: Wi-Fi wins when cellular is also usable.
        let both = NetworkPathSnapshot(isSatisfied: true, usesWiFi: true, usesCellular: true, usesWired: false)
        precondition(NetworkSituation(both) == .wifi)

        // Situation: a wired connection is not cellular, so it is not the misrouting case.
        let cabled = NetworkPathSnapshot(isSatisfied: true, usesWiFi: false, usesCellular: true, usesWired: true)
        precondition(NetworkSituation(cabled) == .wired)

        // Advice: the helper's real timeout over cellular blames iOS routing, not a missing VPN.
        let timeout = "Timed out connecting to 10.7.0.1:49152"
        let cellular = JITNetworkAdvice.advice(forHelperMessage: timeout, situation: .cellularOnly)
        precondition(cellular != nil)
        let text = cellular?.message ?? ""
        for phrase in ["LocalDevVPN", "cellular", "Cellular Data", "Control Center", "Wi-Fi", "hotspot", "Tailscale"] {
            precondition(text.contains(phrase), "cellular advice should mention \(phrase)")
        }
        precondition(!text.contains("!"))
        precondition(cellular?.actions == [.connectLocalDevVPN])

        // Advice: on Wi-Fi the same timeout still means LocalDevVPN is off.
        let wifiAdvice = JITNetworkAdvice.advice(forHelperMessage: timeout, situation: .wifi)
        precondition(wifiAdvice?.message == "Henge couldn't reach this device. Connect LocalDevVPN, then try again.")
        precondition(wifiAdvice?.actions == [.connectLocalDevVPN])

        // Advice: a pairing error keeps the pairing advice on every network.
        let reset = "Connection reset by peer while talking to the device"
        for situation in [NetworkSituation.wifi, .cellularOnly, .offline, .wired] {
            let pairing = JITNetworkAdvice.advice(forHelperMessage: reset, situation: situation)
            precondition(pairing?.message.contains("Pair again") == true, "pairing advice on \(situation)")
            precondition(pairing?.message.contains("Cellular Data") == false)
            precondition(pairing?.actions == [.pairAgain, .connectLocalDevVPN])
        }

        // Advice: an error that is not about reaching the device gets no network advice.
        for situation in [NetworkSituation.wifi, .cellularOnly] {
            precondition(JITNetworkAdvice.advice(forHelperMessage: "Developer Disk Image is not mounted", situation: situation) == nil)
        }

        // Retry: the first connection over cellular is the one iOS misroutes, so try again shortly.
        guard case .retry(let wait) = JITRetryPolicy.decision(situation: .cellularOnly, problem: .unreachable, attempt: 1) else {
            preconditionFailure("an unreachable first attempt on cellular should be retried")
        }
        precondition(wait > 0 && wait <= 10, "the wait should be short")

        // Retry: the second retry is the last; the third failure is final.
        guard case .retry = JITRetryPolicy.decision(situation: .cellularOnly, problem: .unreachable, attempt: 2) else {
            preconditionFailure("the second attempt should still be followed by a retry")
        }
        precondition(JITRetryPolicy.decision(situation: .cellularOnly, problem: .unreachable, attempt: 3) == .giveUp)
        precondition(JITRetryPolicy.decision(situation: .cellularOnly, problem: .unreachable, attempt: 4) == .giveUp)

        // Retry: never on Wi-Fi, never for pairing errors, and only on cellular.
        for situation in [NetworkSituation.wifi, .wired, .offline] {
            precondition(JITRetryPolicy.decision(situation: situation, problem: .unreachable, attempt: 1) == .giveUp,
                         "no automatic retry on \(situation)")
        }
        for attempt in 1...3 {
            precondition(JITRetryPolicy.decision(situation: .cellularOnly, problem: .pairing, attempt: attempt) == .giveUp)
        }

        // Retry: what the screen says while it waits.
        let retrying = JITRetryPolicy.statusText(nextAttempt: 2)
        precondition(retrying.hasPrefix("Retrying") && retrying.contains("2 of 3") && !retrying.contains("!"))
        precondition(JITRetryPolicy.statusText(nextAttempt: 3).contains("3 of 3"))
        // Download: the helper's message for a failed Developer Disk Image fetch, even one that timed out.
        for message in ["Failed to download Developer Disk Image: HTTP 503",
                        "Failed to download Developer Disk Image: The request timed out."] {
            precondition(JITConnectionProblem(helperMessage: message) == .download, message)
            for situation in [NetworkSituation.wifi, .cellularOnly, .wired] {
                let advice = JITNetworkAdvice.advice(forHelperMessage: message, situation: situation)
                precondition(advice?.message.contains("GitHub") == true && advice?.actions == [])
                precondition(advice?.message.contains("Cellular Data") == false)
            }
        }

        // Download: retried on any network that is up, waiting longer each time, and given up after the third try.
        for situation in [NetworkSituation.wifi, .cellularOnly, .wired] {
            guard case .retry(let first) = JITRetryPolicy.decision(situation: situation, problem: .download, attempt: 1),
                  case .retry(let second) = JITRetryPolicy.decision(situation: situation, problem: .download, attempt: 2)
            else { preconditionFailure("a failed download should be retried on \(situation)") }
            precondition(first > 0 && second > first && second <= 15)
            precondition(JITRetryPolicy.decision(situation: situation, problem: .download, attempt: 3) == .giveUp)
        }
        precondition(JITRetryPolicy.decision(situation: .offline, problem: .download, attempt: 1) == .giveUp)
        let downloading = JITRetryPolicy.statusText(nextAttempt: 2, problem: .download)
        precondition(downloading.contains("Developer Disk Image") && downloading.contains("2 of 3"))
        precondition(!downloading.contains("LocalDevVPN"))

        print("JIT advice: all checks passed")
    }
}
