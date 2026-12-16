import SwiftUI

/// The always-on voice orb (Skydive-style): floats at the bottom centre of the
/// main screen while Freefall listens, swells with your voice, ripples while it
/// speaks, spins a ring while it works, and captions both sides live.
struct OrbView: View {
    @ObservedObject var model: BuddyModel
    let time: Double

    var body: some View {
        let level = model.micLevel
        let speaking = time - model.orbAgentAt < 1.2
        let working = model.state == .thinking || model.state == .working
        let breath = 0.5 + 0.5 * sin(time * 2.2)
        VStack(spacing: 10) {
            caption
            ZStack {
                Circle()
                    .fill(RadialGradient(colors: [Color(red: 0.55, green: 0.80, blue: 1.0),
                                                  Color(red: 0.12, green: 0.42, blue: 0.98),
                                                  Color(red: 0.05, green: 0.18, blue: 0.62)],
                                         center: .init(x: 0.38, y: 0.32), startRadius: 2, endRadius: 30))
                    .frame(width: 44, height: 44)
                    .shadow(color: Color.blue.opacity(0.55), radius: 10 + 14 * level)
                    .scaleEffect(1 + 0.28 * level + (speaking ? 0.06 * breath : 0.02 * breath))
                if speaking {
                    ForEach(0..<2) { i in
                        let k = (time * 0.9 + Double(i) * 0.5).truncatingRemainder(dividingBy: 1)
                        Circle().stroke(Color(red: 0.4, green: 0.7, blue: 1), lineWidth: 2)
                            .frame(width: 44, height: 44)
                            .scaleEffect(1 + 0.9 * k)
                            .opacity(0.6 * (1 - k))
                    }
                }
                if working {
                    Circle().trim(from: 0, to: 0.28)
                        .stroke(Color.white.opacity(0.9), style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                        .frame(width: 56, height: 56)
                        .rotationEffect(.degrees(time * 360))
                }
            }
            .frame(width: 80, height: 80)
            .contentShape(Circle())
            .onTapGesture { model.onStop?() }
            .help("Freefall is listening. Click to stop the current task.")
        }
        .allowsHitTesting(true)
        .animation(.easeOut(duration: 0.12), value: level)
    }

    @ViewBuilder var caption: some View {
        let fresh = time - max(model.orbUserAt, model.orbAgentAt) < 5
        if fresh, !(model.orbUser.isEmpty && model.orbAgent.isEmpty) {
            VStack(spacing: 3) {
                if !model.orbUser.isEmpty && model.orbUserAt >= model.orbAgentAt - 6 {
                    Text(model.orbUser).font(.system(size: 13, weight: .regular)).foregroundStyle(.white.opacity(0.7))
                }
                if !model.orbAgent.isEmpty && model.orbAgentAt >= model.orbUserAt {
                    Text(model.orbAgent).font(.system(size: 15, weight: .semibold)).foregroundStyle(.white)
                }
            }
            .lineLimit(2)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 16).padding(.vertical, 9)
            .frame(maxWidth: 560)
            .background(Capsule().fill(Color.black.opacity(0.72)))
            .transition(.opacity)
        }
    }
}
