import Foundation

/// macOS 15's window tiling shortcuts (Globe/fn + Control + arrow or F).
/// A posted fn+control+arrow does not reach the system's tiling, so the
/// executor moves the frontmost window itself with Accessibility, to the
/// same place the system shortcut would.
public enum WindowTile: String, Sendable, Equatable {
    case left, right, top, bottom, fill, center

    /// The tile a `press` asks for, or nil for any other key combination.
    public static func edge(for keys: [String]) -> WindowTile? {
        let set = Set(keys.map { $0.lowercased() })
        guard set.contains("fn"), set.contains("control") || set.contains("ctrl"), set.count == 3 else { return nil }
        let key = set.subtracting(["fn", "control", "ctrl"]).first
        switch key {
        case "left": return .left
        case "right": return .right
        case "up": return .top
        case "down": return .bottom
        case "f": return .fill
        case "c": return .center
        default: return nil
        }
    }

    /// The window frame for this tile inside `visible` (the screen's usable
    /// area in top-left-origin coordinates, as Accessibility uses), keeping
    /// `current`'s size for `center`.
    public func frame(in visible: CGRect, current: CGRect) -> CGRect {
        let v = visible
        switch self {
        case .left: return CGRect(x: v.minX, y: v.minY, width: (v.width / 2).rounded(.down), height: v.height)
        case .right:
            let w = (v.width / 2).rounded(.down)
            return CGRect(x: v.maxX - w, y: v.minY, width: w, height: v.height)
        case .top: return CGRect(x: v.minX, y: v.minY, width: v.width, height: (v.height / 2).rounded(.down))
        case .bottom:
            let h = (v.height / 2).rounded(.down)
            return CGRect(x: v.minX, y: v.maxY - h, width: v.width, height: h)
        case .fill: return v
        case .center:
            let w = min(current.width, v.width), h = min(current.height, v.height)
            return CGRect(x: (v.midX - w / 2).rounded(), y: (v.midY - h / 2).rounded(), width: w, height: h)
        }
    }
}
