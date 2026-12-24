// priv_dual_ascent - the steps on the multipliers of the dual bounds
//
// Projected Adam on a concave dual over lambda >= 0, in the search dtype, for relu-bab's nodes and
// the check's dual certificate. The multipliers it returns are a proposal: the caller evaluates the
// dual once more at them (priv_dual_certificate), and that value is a bound at any lambda >= 0.
//
// Syntax:
//           Tensor best = priv_ascent_joint(lambda, lr, iterations, both);
//
// Inputs:
//           lambda - the multipliers at the start (B, R, p)
//           lr - the step per row
//           iterations - the number of steps
//           both - the dual's value and, with true, its supergradient at multipliers
//
// Outputs:
//           best - per row the multipliers of the largest value on the way
//
// See also: priv_verify_dual_phases.cpp, priv_verify_dual.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: relu-bab and the dual certificate (CORA has neither)
// CORA.cpp: coracpp/neuralNetwork/dual_ascent

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cmath>
#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// NOLINT(length): one loop, whose steps share the moments and the best multipliers
Tensor priv_ascent_joint(Tensor lambda, const Tensor &lr, int64_t iterations,
                         const PrivDualAscent &both) {
    // 1. the moments, the best lambda, and the value and supergradient at the start
    Tensor m1 = lambda.zeros_like(), m2 = m1, best = lambda;
    auto [best_value, g] = both(lambda, iterations > 0);
    constexpr double kB1 = 0.9, kB2 = 0.999;

    // 2. projected Adam steps of lr per row from lambda
    for (int64_t t = 1; t <= iterations; ++t) {
        m1 = m1 * kB1 + g * (1.0 - kB1);
        m2 = m2 * kB2 + g.square() * (1.0 - kB2);
        const double c1 = 1.0 - std::pow(kB1, double(t)), c2 = 1.0 - std::pow(kB2, double(t));
        const Tensor move = (m1 / c1).divide((m2 / c2).sqrt() + numerics::kAdamEpsilon);
        lambda = (lambda + move.multiply(lr)).maximum(0.0);
        // the best lambda of each row so far, and the next step's supergradient
        const auto [v, next] = both(lambda, t < iterations);
        const Tensor better = v.greater(best_value);
        best_value = Tensor::where(better, v, best_value);
        best = Tensor::where(better.expand_dims(-1), lambda, best);
        g = next;
    }

    // 3. the best lambda of each row
    return best;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
