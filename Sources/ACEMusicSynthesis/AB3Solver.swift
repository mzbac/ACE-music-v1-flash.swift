import Foundation
import MLX

/// Variable-step Adams-Bashforth 3 flow-matching solver (port of `acemusic/solver.py`).
public enum AB3Solver {
    /// Returns the default step count for the named ODE sampler.
    /// AB3's midpoint startup adds one model evaluation to its 15 solver intervals.
    public static func defaultSteps(sampler: String) -> Int {
        switch sampler {
        case "ab3": 15
        case "euler50": 50
        default: 16
        }
    }

    /// Integrates the degree-1 or degree-2 Lagrange velocity interpolant using 2-point Gauss-Legendre quadrature.
    public static func abWeights(nodes: [Float], start: Float, end: Float) -> [Float] {
        let s = Double(start)
        let e = Double(end)
        let middle = (s + e) / 2.0
        let half = (s - e) / 2.0
        let invSqrt3 = 1.0 / 3.0.squareRoot()
        let quadrature = [middle - half * invSqrt3, middle + half * invSqrt3]

        return nodes.enumerated().map { index, node in
            let nodeD = Double(node)
            var sum = 0.0
            for point in quadrature {
                var prod = 1.0
                for (j, other) in nodes.enumerated() where j != index {
                    prod *= (point - Double(other)) / (nodeD - Double(other))
                }
                sum += prod
            }
            return Float(sum / 2.0)
        }
    }

    /// Integrates from `grid[0]` to `grid.last` with a midpoint startup step followed by AB2 and variable-step AB3.
    public static func ab3(
        initial: MLXArray,
        grid: [Float],
        velocity: (_ state: MLXArray, _ time: Float, _ step: Int, _ midpoint: Bool) -> MLXArray,
        update: (_ state: MLXArray, _ velocity: MLXArray, _ delta: Float) -> MLXArray
    ) -> MLXArray {
        var state = initial
        var history: [(time: Float, value: MLXArray)] = []

        for index in 0 ..< max(0, grid.count - 1) {
            let current = grid[index]
            let following = grid[index + 1]
            let h = current - following
            var value = velocity(state, current, index, false)
            history = [(current, value)] + Array(history.prefix(2))

            if index == 0 {
                let midpoint = update(state, value, h / 2.0)
                value = velocity(midpoint, current - h / 2.0, index, true)
            } else {
                let weights = abWeights(nodes: history.map(\.time), start: current, end: following)
                var combined = weights[0] * history[0].value
                for k in 1 ..< weights.count {
                    combined = combined + weights[k] * history[k].value
                }
                value = combined
            }
            state = update(state, value, h)
        }

        return state
    }
}
