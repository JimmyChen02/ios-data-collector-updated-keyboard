import Foundation
import SwiftData
import Observation
import CoreGraphics

// MARK: - TapInfo

struct TapInfo {
    let keyLabel: String
    let tapLocalX: Double   // tap x within key, in points from key left edge
    let tapLocalY: Double   // tap y within key, in points from key top edge
    let keyWidth: Double
    let keyHeight: Double

    static let none = TapInfo(keyLabel: "", tapLocalX: 0, tapLocalY: 0, keyWidth: 0, keyHeight: 0)
}

// MARK: - InputEventData (transient, not SwiftData)

struct InputEventData {
    let trialId: UUID
    let sessionId: UUID
    let timestamp: Date
    let eventType: InputEventType
    let keyLabel: String
    let tapLocalX: Double     // tap x within key, in points from key left edge
    let tapLocalY: Double     // tap y within key, in points from key top edge
    let keyWidth: Double
    let keyHeight: Double
    let keyRow: String        // "top" | "middle" | "bottom" | "space"
    let keyCol: Int?          // column index; nil for space/delete/return
    let expectedChar: String
    let actualChar: String
    let correctedChar: String // delete event: last char of textBefore; else ""
    let isCorrect: Bool
    let previousKeyLabel: String
    let textBefore: String
    let textAfter: String     // kept for liveTypedText tracking
    let interKeyIntervalMs: Double

    // Computed for legacy exporter compatibility (not exported to CSV)
    var tapNormX: Double { keyWidth  > 0 ? tapLocalX / keyWidth  : 0.5 }
    var tapNormY: Double { keyHeight > 0 ? tapLocalY / keyHeight : 0.5 }
    var keyScreenX: Double { 0 }
    var keyScreenY: Double { 0 }
}

// MARK: - SessionManager

@Observable
final class SessionManager {
    // MARK: - State
    var participant: Participant?
    var currentSession: Session?
    var currentTrial: Trial?
    var currentTrialIndex: Int = 0
    var pendingEvents: [InputEventData] = []
    // All events across the session, kept for export
    var allEvents: [InputEventData] = []
    var isSessionActive: Bool = false
    var isTrialActive: Bool = false
    var isSessionComplete: Bool = false
    var completedTrials: [Trial] = []

    // Measured system keyboard height and safe area — set by ParticipantSetupView on first keyboard show
    var measuredKeyboardHeight: CGFloat = 291   // iPhone 16 default until measured
    var safeAreaBottom: CGFloat = 34            // iPhone 16 default until measured

    // Timer state
    var sessionDurationSeconds: Int = 300   // default 5 minutes
    var remainingSeconds: Int = 0
    var elapsedSeconds: Int = 0

    // Live metrics
    var liveTypedText: String = ""
    var liveWPM: Double = 0.0

    // Internal
    private var trialStartTime: Date?
    private var lastEventTimestamp: Date?
    private var lastKeyLabel: String = ""
    private var modelContext: ModelContext?
    private var sessionTimer: Timer?
    private var timerStarted: Bool = false

    // Continuous mode: enough sentences to outlast any session
    private static let initialSentenceCount = 20

    // MARK: - Setup

    func configure(modelContext: ModelContext) {
        self.modelContext = modelContext
    }

    // MARK: - Session Lifecycle

    func startSession(participant: Participant, durationSeconds: Int) {
        self.participant = participant
        self.sessionDurationSeconds = durationSeconds
        self.remainingSeconds = durationSeconds
        self.elapsedSeconds = 0

        // Pick a fresh random corpus for this session
        WordGenerator.selectRandomCorpus()

        let session = Session(participantId: participant.id)
        self.currentSession = session
        modelContext?.insert(session)

        isSessionActive = true
        isSessionComplete = false
        completedTrials = []
        currentTrialIndex = 0
        timerStarted = false
        allEvents = []

        // Timer starts on first keypress, not here
        startNextTrial()
    }

    private func startTimer() {
        sessionTimer?.invalidate()
        sessionTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            if self.remainingSeconds > 0 {
                self.remainingSeconds -= 1
                self.elapsedSeconds += 1
            } else {
                self.timeExpired()
            }
        }
    }

    private func timeExpired() {
        sessionTimer?.invalidate()
        sessionTimer = nil
        if isTrialActive {
            submitTrial(finalText: liveTypedText)
        }
        finalizeSession()
    }

    func startNextTrial() {
        guard isSessionActive, remainingSeconds > 0 else {
            finalizeSession()
            return
        }
        guard let session = currentSession else { return }

        let targetText = WordGenerator.randomSentences(count: Self.initialSentenceCount)
        let trial = Trial(
            sessionId: session.id,
            trialIndex: currentTrialIndex,
            targetText: targetText
        )
        currentTrial = trial
        modelContext?.insert(trial)

        pendingEvents = []
        liveTypedText = ""
        liveWPM = 0.0
        trialStartTime = Date()
        lastEventTimestamp = nil
        lastKeyLabel = ""
        isTrialActive = true
    }

    // MARK: - Event Logging

    func logEvent(_ data: InputEventData) {
        // Start countdown on first keystroke
        if !timerStarted {
            timerStarted = true
            trialStartTime = Date()
            startTimer()
        }

        pendingEvents.append(data)
        allEvents.append(data)

        liveTypedText = data.textAfter

        // Keep target text well ahead of where the user is typing
        if let trial = currentTrial {
            let remaining = trial.targetText.count - data.textAfter.count
            if remaining < 200 {
                trial.targetText += " " + WordGenerator.randomSentences(count: 8)
            }
        }

        if let start = trialStartTime {
            let elapsed = Date().timeIntervalSince(start) * 1000.0
            liveWPM = MetricsComputer.wpm(charCount: data.textAfter.count, durationMs: elapsed)
        }

        let event = InputEvent(
            trialId: data.trialId,
            timestamp: data.timestamp,
            eventType: data.eventType,
            replacementString: "",
            rangeStart: 0,
            rangeLength: 0,
            textBefore: data.textBefore,
            textAfter: data.textAfter,
            expectedIndex: 0,
            expectedChar: data.expectedChar,
            actualChar: data.actualChar,
            isCorrect: data.isCorrect,
            interKeyIntervalMs: data.interKeyIntervalMs,
            keyLabel: data.keyLabel,
            keyScreenX: 0,
            keyScreenY: 0,
            keyWidth: data.keyWidth,
            keyHeight: data.keyHeight
        )
        modelContext?.insert(event)
        // Send to research backend (non-blocking, batched)
        if let session = currentSession, let participant = participant {
            BackendClient.shared.enqueue(
                event: data,
                sessionId: session.id,
                participantId: participant.id
            )
        }
    }

    func buildEventData(
        textBefore: String,
        textAfter: String,
        replacementString: String,
        rangeStart: Int,
        rangeLength: Int,
        eventType: InputEventType
    ) -> InputEventData {
        return buildKeyboardEventData(
            textBefore: textBefore,
            textAfter: textAfter,
            replacementString: replacementString,
            rangeStart: rangeStart,
            rangeLength: rangeLength,
            eventType: eventType,
            tapInfo: .none
        )
    }

    func buildKeyboardEventData(
        textBefore: String,
        textAfter: String,
        replacementString: String,
        rangeStart: Int,
        rangeLength: Int,
        eventType: InputEventType,
        tapInfo: TapInfo
    ) -> InputEventData {
        guard let trial = currentTrial, let session = currentSession else {
            fatalError("No active trial/session")
        }

        let now = Date()
        let iki: Double
        if let last = lastEventTimestamp {
            iki = now.timeIntervalSince(last) * 1000.0
        } else {
            iki = 0.0
        }
        lastEventTimestamp = now

        let targetChars = Array(trial.targetText)
        let expectedIndex = rangeStart

        let expectedChar: String
        if eventType == .delete {
            expectedChar = ""
        } else if expectedIndex >= 0 && expectedIndex < targetChars.count {
            expectedChar = String(targetChars[expectedIndex])
        } else {
            expectedChar = ""
        }

        let actualChar: String
        if eventType == .insert || eventType == .replace {
            actualChar = replacementString.isEmpty ? "" : String(replacementString.prefix(1))
        } else {
            actualChar = ""
        }

        let isCorrect = eventType != .delete && !actualChar.isEmpty && actualChar == expectedChar

        let correctedChar: String
        if eventType == .delete && !textBefore.isEmpty {
            correctedChar = String(textBefore.last!)
        } else {
            correctedChar = ""
        }

        let prevKeyLabel = lastKeyLabel
        if !tapInfo.keyLabel.isEmpty {
            lastKeyLabel = tapInfo.keyLabel
        }

        return InputEventData(
            trialId: trial.id,
            sessionId: session.id,
            timestamp: now,
            eventType: eventType,
            keyLabel: tapInfo.keyLabel,
            tapLocalX: tapInfo.tapLocalX,
            tapLocalY: tapInfo.tapLocalY,
            keyWidth: tapInfo.keyWidth,
            keyHeight: tapInfo.keyHeight,
            keyRow: Self.keyRow(for: tapInfo.keyLabel),
            keyCol: Self.keyCol(for: tapInfo.keyLabel),
            expectedChar: expectedChar,
            actualChar: actualChar,
            correctedChar: correctedChar,
            isCorrect: isCorrect,
            previousKeyLabel: prevKeyLabel,
            textBefore: textBefore,
            textAfter: textAfter,
            interKeyIntervalMs: iki
        )
    }

    // MARK: - Key Row / Col Lookup

    private static func keyRow(for label: String) -> String {
        let top = Set(["q","w","e","r","t","y","u","i","o","p",
                       "1","2","3","4","5","6","7","8","9","0"])
        let mid = Set(["a","s","d","f","g","h","j","k","l",
                       "-","/",":",";","(",")","$","&","@","\""])
        let bot = Set(["z","x","c","v","b","n","m",
                       "delete",".",",","?","!","'"])
        if top.contains(label) { return "top" }
        if mid.contains(label) { return "middle" }
        if bot.contains(label) { return "bottom" }
        return "space"   // space, return, and unknown special keys
    }

    private static func keyCol(for label: String) -> Int? {
        let rows: [[String]] = [
            ["q","w","e","r","t","y","u","i","o","p"],
            ["a","s","d","f","g","h","j","k","l"],
            ["z","x","c","v","b","n","m"],
            ["1","2","3","4","5","6","7","8","9","0"],
            ["-","/",":",";","(",")","$","&","@","\""],
            [".",",","?","!","'"]
        ]
        for row in rows {
            if let idx = row.firstIndex(of: label) { return idx }
        }
        return nil
    }

    // MARK: - Trial Submission

    func submitTrial(finalText: String) {
        guard let trial = currentTrial, let start = trialStartTime else { return }

        let endTime = Date()
        let durationMs = endTime.timeIntervalSince(start) * 1000.0

        let cps = MetricsComputer.charsPerSecond(charCount: finalText.count, durationMs: durationMs)
        let wpmVal = MetricsComputer.wpm(charCount: finalText.count, durationMs: durationMs)

        let backspaces = pendingEvents.filter { $0.eventType == .delete }.count
        let inserts = pendingEvents.filter { $0.eventType == .insert }
        let correctChars = inserts.filter { $0.isCorrect }.count
        // Per-keystroke accuracy: fraction of insert taps that hit the correct key
        let accuracy = inserts.isEmpty ? 0.0 : Double(correctChars) / Double(inserts.count)

        trial.finalText = finalText
        trial.endedAt = endTime
        trial.durationMs = durationMs
        trial.backspaceCount = backspaces
        trial.insertCount = inserts.count
        trial.correctChars = correctChars
        trial.totalTargetChars = trial.targetText.count
        trial.accuracy = accuracy
        trial.charsPerSecond = cps
        trial.wpm = wpmVal

        completedTrials.append(trial)
        currentTrialIndex += 1
        isTrialActive = false

        if let session = currentSession {
            session.completedTrials = currentTrialIndex
            session.totalTrials = currentTrialIndex
        }
    }

    // MARK: - Session Finalization

    func finalizeSession() {
        sessionTimer?.invalidate()
        sessionTimer = nil

        if let session = currentSession {
            session.endedAt = Date()
            session.completedTrials = completedTrials.count
            session.totalTrials = completedTrials.count

            if !completedTrials.isEmpty {
                session.meanAccuracy = completedTrials.map(\.accuracy).reduce(0, +) / Double(completedTrials.count)
                session.meanCharsPerSecond = completedTrials.map(\.charsPerSecond).reduce(0, +) / Double(completedTrials.count)
                session.totalBackspaces = completedTrials.map(\.backspaceCount).reduce(0, +)
            }
        }

        isSessionActive = false
        isTrialActive = false
        isSessionComplete = true
        BackendClient.shared.flush()
        try? modelContext?.save()
    }

    // MARK: - Reset

    // Restart immediately with the same participant and duration — stays in session flow
    func restartSameSession() {
        guard let existingParticipant = participant else { return }
        let duration = sessionDurationSeconds
        reset()
        startSession(participant: existingParticipant, durationSeconds: duration)
    }

    func reset() {
        sessionTimer?.invalidate()
        sessionTimer = nil
        participant = nil
        currentSession = nil
        currentTrial = nil
        currentTrialIndex = 0
        pendingEvents = []
        allEvents = []
        isSessionActive = false
        isTrialActive = false
        isSessionComplete = false
        completedTrials = []
        liveTypedText = ""
        liveWPM = 0.0
        trialStartTime = nil
        lastEventTimestamp = nil
        lastKeyLabel = ""
    }

    // MARK: - Formatted time

    var formattedRemaining: String {
        let m = remainingSeconds / 60
        let s = remainingSeconds % 60
        return String(format: "%d:%02d", m, s)
    }

    var formattedDuration: String {
        let m = sessionDurationSeconds / 60
        let s = sessionDurationSeconds % 60
        if s == 0 { return "\(m) min" }
        return String(format: "%d:%02d", m, s)
    }
}
