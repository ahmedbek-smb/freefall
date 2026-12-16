import Foundation
import Testing
@testable import FreefallCore

@Suite struct SafetyTests {
    @Test func escapeTwiceWithinOneSecond() {
        var k = KillSwitch()
        let first = k.onEscape(at: 1.0)
        let second = k.onEscape(at: 1.8)
        #expect(!first)
        #expect(second)
        #expect(k.stopped)
        var k2 = KillSwitch()
        let a = k2.onEscape(at: 1.0)
        let b = k2.onEscape(at: 2.5)
        #expect(!a && !b)
        #expect(!k2.stopped)
    }

    /// Feed a sequence of inputs, return the decisions.
    func run(_ a: inout InputArbiter, _ events: [(ObservedInput, Bool)]) -> [InputArbiter.Decision] {
        events.map { a.observe($0.0, agentBusy: $0.1) }
    }

    @Test func arbiterIgnoresOwnTaggedEvents() {
        var a = InputArbiter()
        let d = run(&a, [(ObservedInput(kind: .mouseDown, userData: Freefall.eventTag, time: 1), true)])
        #expect(d == [.ignore])
        #expect(a.lastUserInput == nil)
    }

    @Test func arbiterInterruptsOnUserInputOnlyWhenBusy() {
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .keyDown, keyCode: 0, time: 1), false),
            (ObservedInput(kind: .keyDown, keyCode: 0, time: 2), true),
            (ObservedInput(kind: .mouseDown, time: 3), true),
            (ObservedInput(kind: .scroll, time: 4), true),
            (ObservedInput(kind: .keyUp, keyCode: 0, time: 5), true),
        ])
        #expect(d == [.ignore, .interrupt, .interrupt, .interrupt, .ignore])
        #expect(a.idleFor(now: 6) == 1)
    }

    // Karabiner-Elements posts untagged flagsChanged events that repeat the
    // current modifier state when the frontmost app changes (#371).
    @Test func flagsChangedWithoutAStateChangeDoesNotInterrupt() {
        let shift: UInt64 = 0x20000
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .flagsChanged, time: 1, flags: 0), true),
            (ObservedInput(kind: .flagsChanged, time: 1.1, flags: 0), true),
            (ObservedInput(kind: .flagsChanged, time: 2, flags: shift), false),
            (ObservedInput(kind: .flagsChanged, time: 3, flags: shift), true),
        ])
        #expect(d == [.ignore, .ignore, .ignore, .ignore])
        #expect(a.idleFor(now: 3) == 1)
        // A real key still takes over after the noise.
        #expect(a.observe(ObservedInput(kind: .keyDown, keyCode: 0, time: 4), agentBusy: true) == .interrupt)
    }

    // macOS answers a posted fn+control shortcut with untagged modifier
    // events of its own; they are not the user.
    @Test func modifierEchoesRightAfterOurOwnInputDoNotInterrupt() {
        let fn: UInt64 = 0x80_0000, control: UInt64 = 0x40000
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .keyDown, keyCode: 123, userData: Freefall.eventTag, time: 1), true),
            (ObservedInput(kind: .flagsChanged, time: 1.1, flags: fn | control), true),
            (ObservedInput(kind: .flagsChanged, time: 1.3, flags: 0), true),
        ])
        #expect(d == [.ignore, .ignore, .ignore])
        // Later, a real modifier press is the user again.
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 3, flags: control), agentBusy: true) == .interrupt)
        // A real key never counts as an echo.
        #expect(a.observe(ObservedInput(kind: .keyDown, keyCode: 0, userData: Freefall.eventTag, time: 4), agentBusy: true) == .ignore)
        #expect(a.observe(ObservedInput(kind: .keyDown, keyCode: 0, time: 4.1), agentBusy: true) == .interrupt)
    }

    @Test func pointerMotionRightAfterOurOwnDragIsAnEcho() {
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .mouseUp, userData: Freefall.eventTag, time: 1), true),
            (ObservedInput(kind: .mouseMove, time: 1.05, x: 10, y: 10), true),
            (ObservedInput(kind: .mouseMove, time: 1.1, x: 12, y: 10), true),
            (ObservedInput(kind: .mouseMove, time: 1.15, x: 14, y: 10), true),
        ])
        #expect(d == [.ignore, .ignore, .ignore, .ignore])
        // A user still moving afterwards takes over.
        let later = run(&a, [
            (ObservedInput(kind: .mouseMove, time: 2, x: 20, y: 10), true),
            (ObservedInput(kind: .mouseMove, time: 2.05, x: 40, y: 10), true),
            (ObservedInput(kind: .mouseMove, time: 2.1, x: 60, y: 10), true),
        ])
        #expect(later.last == .interrupt)
    }

    @Test func realModifierPressOrReleaseStillTakesOver() {
        let shift: UInt64 = 0x20000, command: UInt64 = 0x100000
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .flagsChanged, time: 1, flags: shift), true),          // press shift
            (ObservedInput(kind: .flagsChanged, time: 2, flags: shift | command), true), // add command while holding shift
            (ObservedInput(kind: .flagsChanged, time: 3, flags: shift), true),          // release command
            (ObservedInput(kind: .flagsChanged, time: 4, flags: 0), true),              // release shift
        ])
        #expect(d == [.interrupt, .interrupt, .interrupt, .interrupt])
    }

    @Test func modifierHeldBeforeTheRunThenReleasedTakesOver() {
        let option: UInt64 = 0x80000
        var a = InputArbiter()
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 1, flags: option), agentBusy: false) == .ignore)
        // A remapper repeating the held state mid-run is not a takeover.
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 2, flags: option), agentBusy: true) == .ignore)
        // Letting go of the key is.
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 3, flags: 0), agentBusy: true) == .interrupt)
    }

    @Test func ownTaggedModifierEventsDoNotMoveTheKnownState() {
        let command: UInt64 = 0x100000
        var a = InputArbiter()
        #expect(a.observe(ObservedInput(kind: .flagsChanged, userData: Freefall.eventTag, time: 1, flags: command), agentBusy: true) == .ignore)
        #expect(a.lastFlags == 0)
        // An untagged event that repeats the state before ours is still no change.
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 2, flags: 0), agentBusy: true) == .ignore)
        // The user pressing command is a change.
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 3, flags: command), agentBusy: true) == .interrupt)
    }

    @Test func flagsChangedWithoutKnownStateStillInterrupts() {
        var a = InputArbiter()
        #expect(a.observe(ObservedInput(kind: .flagsChanged, time: 1), agentBusy: true) == .interrupt)
    }

    @Test func smallMouseJitterDoesNotInterrupt() {
        var a = InputArbiter()
        let d = run(&a, [
            (ObservedInput(kind: .mouseMove, time: 1.0), true),
            (ObservedInput(kind: .mouseMove, time: 1.5), true),
            (ObservedInput(kind: .mouseMove, time: 1.55), true),
            (ObservedInput(kind: .mouseMove, time: 1.6), true),
        ])
        #expect(d == [.ignore, .ignore, .ignore, .interrupt])
    }

    @Test func escapeTwiceKillsEvenWhenIdle() {
        var a = InputArbiter()
        let esc = Keys.escapeKeyCode
        let d = run(&a, [
            (ObservedInput(kind: .keyDown, keyCode: esc, time: 1.0), false),
            (ObservedInput(kind: .keyDown, keyCode: esc, time: 1.4), false),
        ])
        #expect(d == [.ignore, .killAll])
    }

    @Test func staleTargets() {
        var h = FrameHistory(staleMs: 1500)
        h.record(seq: 1, ts: 0.0, changedRect: nil)
        h.record(seq: 2, ts: 1.0, changedRect: [0, 0, 100, 100])
        // young command: never stale
        #expect(!h.isStale(seq: 1, now: 1.0))
        // old, and the screen changed since: stale
        #expect(h.isStale(seq: 1, now: 2.0))
        // old, but the change is far from the target: still fresh
        #expect(!h.isStale(seq: 1, now: 2.0, point: (900, 700)))
        #expect(h.isStale(seq: 1, now: 2.0, point: (120, 120)))
        // newest frame, nothing changed since
        #expect(!h.isStale(seq: 2, now: 9.0))
        // unknown seq or none: keep
        #expect(!h.isStale(seq: 99, now: 9.0))
        #expect(!h.isStale(seq: nil, now: 9.0))
    }

    @Test func heartbeatsNeverMakeACommandStale() {
        var h = FrameHistory(staleMs: 1500)
        h.record(seq: 1, ts: 0.0, changedRect: [0, 0, 872, 576])
        h.record(seq: 2, ts: 1.0, changedRect: [])  // heartbeat: same picture
        h.record(seq: 3, ts: 2.0, changedRect: [])
        #expect(!h.isStale(seq: 1, now: 3.0, point: (100, 100)))
        h.record(seq: 4, ts: 2.5, changedRect: nil)  // unknown region still counts
        #expect(h.isStale(seq: 1, now: 3.0, point: (100, 100)))
    }
}

struct WindowTileTests {
    @Test func tilingShortcutsMapToTiles() {
        #expect(WindowTile.edge(for: ["fn", "control", "left"]) == .left)
        #expect(WindowTile.edge(for: ["control", "fn", "right"]) == .right)
        #expect(WindowTile.edge(for: ["fn", "control", "f"]) == .fill)
        #expect(WindowTile.edge(for: ["control", "left"]) == nil)
        #expect(WindowTile.edge(for: ["fn", "control", "shift", "left"]) == nil)
    }

    @Test func halvesSplitTheUsableArea() {
        let v = CGRect(x: 0, y: 37, width: 1470, height: 919)
        let cur = CGRect(x: 100, y: 100, width: 600, height: 400)
        #expect(WindowTile.left.frame(in: v, current: cur) == CGRect(x: 0, y: 37, width: 735, height: 919))
        #expect(WindowTile.right.frame(in: v, current: cur) == CGRect(x: 735, y: 37, width: 735, height: 919))
        #expect(WindowTile.fill.frame(in: v, current: cur) == v)
        #expect(WindowTile.center.frame(in: v, current: cur).size == cur.size)
    }
}
