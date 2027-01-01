// priv_dual_bounds - bounds of the support of constrained boxes by their dual variables
//
// For every multiplier l >= 0 of A x <= b the largest g'x over {|x|_inf <= 1, A x <= b} is at most
// b'l + |g - A'l|_1 (weak duality) [1]. The multipliers of a batch of sets and of all rows g start
// at 0 and take L-BFGS steps on a smoothing of the bound, with a backtracking search over halved
// step sizes; the smoothing shrinks every step. The least bound seen is returned, at multipliers
// without a gradient: the bound itself is differentiable in g, A and b.
//
// Syntax:
//           Tensor h = priv_dual_support(A, b, G, max_iter, step);
//
// Inputs:
//           A - constraint matrices (B, p, q)
//           b - constraint offsets (B, p, 1); a row with the offset +Inf bounds nothing
//           G - the rows g (B, n, q)
//           max_iter - the number of steps, nonnegative (0: the multipliers stay 0)
//           step - the largest step size, positive
//
// Outputs:
//           h - upper bounds (B, n, 1)
//
// See also: ConZonotope::approximate_bounds
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).
//    [2] D. C. Liu, J. Nocedal. "On the limited memory BFGS method for large scale optimization",
//        Mathematical Programming 45, 1989, pp. 503-528.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: contSet/@conZonotope/approximateBoundsWithGPU.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pairs of steps that L-BFGS keeps, the halved step sizes tried, and the constants of the
/// Armijo and curvature conditions.
constexpr std::size_t kMemory = 5;
constexpr int kStepSizes = 32;
constexpr double kArmijo = 0.0001, kCurvature = 0.9;


// The smoothed bound ------------------------------------------------------------------------------

/// The problem: the rows scaled to length at most 1, the rows g as columns (B, q, n).
struct Problem {
    Tensor A, b, g;

    /// The bound b'l + |g - A'l|_1 + mu/2 |l|^2 of every column l (B, p, n): (B, 1, n).
    Tensor value(const Tensor &l, double mu) const {
        const Tensor rest = g - A.matrix_transpose().matmul(l);
        return b.matrix_transpose().matmul(l) + rest.abs().sum(-2, true) +
               l.square().sum(-2, true) * (mu / 2);
    }

    /// The gradient of the smoothed bound.
    Tensor gradient(const Tensor &l, double smoothing) const {
        const Tensor rest = g - A.matrix_transpose().matmul(l);
        const Tensor slope = rest.divide((rest.square() + smoothing * smoothing).sqrt());
        return b - A.matmul(slope) + l * numerics::kDualRegular;
    }
};


// The iteration -----------------------------------------------------------------------------------

/// The sum of the products of every pair of columns (B, 1, n).
Tensor aux_dot(const Tensor &x, const Tensor &y) { return x.multiply(y).sum(-2, true); }

/// x / y where y is positive, else 0.
Tensor aux_ratio(const Tensor &x, const Tensor &y) {
    const Tensor positive = y.greater(y.zeros_like());
    const Tensor safe = Tensor::where(positive, y, y.ones_like());
    return Tensor::where(positive, x.divide(safe), x.zeros_like());
}

/// The search direction of L-BFGS [2] from the gradient d and the pairs (s, y), the newest first.
Tensor aux_direction(const Tensor &d, const std::vector<Tensor> &s, const std::vector<Tensor> &y) {
    Tensor q = d;
    std::vector<Tensor> rho, alpha;
    for (std::size_t i = 0; i < s.size(); ++i) {
        rho.push_back(aux_ratio(d.ones_like().slice(-2, 0, 1), aux_dot(y[i], s[i])));
        alpha.push_back(rho[i].multiply(aux_dot(s[i], q)));
        q = q - y[i].multiply(alpha[i]);
    }
    if (!s.empty()) {
        q = q.multiply(aux_ratio(aux_dot(s[0], y[0]), aux_dot(y[0], y[0])));
    }
    for (std::size_t i = s.size(); i-- > 0;) {
        const Tensor beta = rho[i].multiply(aux_dot(y[i], q));
        q = q + s[i].multiply(alpha[i] - beta);
    }
    return q.negative();
}

/// The multipliers (B, p, n) of least bound that the iteration sees.
Tensor aux_multipliers(const Problem &P, int max_iter, double step) {
    const int64_t B = P.A.shape()[0], p = P.A.shape()[1], n = P.g.shape()[2];
    Tensor l = P.A.zeros_like({B, p, n}), best = l, least = P.value(l, 0.0);
    std::vector<Tensor> s, y;
    double smoothing = 1.0;
    Tensor d = P.gradient(l, smoothing);
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        Tensor z = aux_direction(d, s, y);
        // no step out of l >= 0
        z = Tensor::where(l.equal(l.zeros_like()).multiply(z.less(z.zeros_like())), z.zeros_like(),
                          z);
        const Tensor value = P.value(l, numerics::kDualRegular), slope = aux_dot(d, z);
        // the first, largest step size that satisfies both conditions; the largest if none does
        Tensor next = (l + z * step).maximum(0.0), found = value.zeros_like();
        double size = step;
        for (int k = 0; k < kStepSizes && found.min().item() == 0.0; ++k, size /= 2) {
            const Tensor trial = (l + z * size).maximum(0.0);
            const Tensor armijo =
                P.value(trial, numerics::kDualRegular).less_equal(value + slope * (kArmijo * size));
            const Tensor curved =
                aux_dot(P.gradient(trial, smoothing), z).abs().less_equal(slope.abs() * kCurvature);
            const Tensor fresh = armijo.multiply(curved).multiply(1.0 - found);
            next = Tensor::where(fresh.broadcast_to(next.shape()), trial, next);
            found = found.maximum(fresh);
        }
        const Tensor gradient = P.gradient(next, smoothing);
        s.insert(s.begin(), next - l);
        y.insert(y.begin(), gradient - d);
        if (s.size() > kMemory) {
            s.pop_back();
            y.pop_back();
        }
        l = next;
        d = gradient;
        smoothing = std::max(0.5 * smoothing, numerics::kDualSmoothing);
        // keep the least bound
        const Tensor bound = P.value(l, 0.0), better = bound.less(least);
        best = Tensor::where(better.broadcast_to(l.shape()), l, best);
        least = Tensor::where(better, bound, least);
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_dual_support(const Tensor &A, const Tensor &b, const Tensor &G, int max_iter,
                         double step) {
    // 1. rows without a finite offset bound nothing: they are zero
    const Tensor finite = 1.0 - b.isinf();
    const Tensor rows = Tensor::where(finite.broadcast_to(A.shape()), A, A.zeros_like());
    const Tensor offsets = Tensor::where(finite, b, b.zeros_like());
    // 2. every row scaled by 1 / max(1, its length), so that none dominates the gradient
    const Tensor scale = 1.0 / rows.square().sum(-1, true).sqrt().maximum(1.0);
    const Problem P{rows.multiply(scale), offsets.multiply(scale), G.matrix_transpose()};
    // 3. the multipliers, without a gradient
    const Problem still{P.A.detach(), P.b.detach(), P.g.detach()};
    const Tensor l = aux_multipliers(still, max_iter, step);
    // 4. their bound
    return P.value(l, 0.0).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
