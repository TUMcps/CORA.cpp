// follow - the probabilities of a known path with an uncertain position
//
// The state at step k is spread evenly over the box around the point k, and over step k over the
// box around the points k and k + 1. The known input of a step has the whole probability.
//
// Syntax:
//           MarkovDistributions P = chain.follow(points, radius, inputs);
//
// Inputs:
//           chain - a Markov chain over a partition of dimension n
//           points - the points of the path at the steps (k, n)
//           radius - the radius of the uncertainty of every state, positive (n)
//           inputs - the number of the input applied in every step (steps)
//
// Outputs:
//           P.time_point - the probabilities at the start of every step
//           P.time_interval - the probabilities over every step
//
// See also: simulate, initial_probability

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimizedPosOnly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Row k of the points.
Tensor aux_row(const Tensor &points, int64_t k) { return points.slice(0, k, k + 1).squeeze(0); }

/// The probabilities of the pairs: those of the states in the box, with the one input.
Tensor aux_with_input(const MarkovChain &chain, const Interval &box, int64_t input) {
    const std::vector<double> p = chain.initial_probability(box).data();
    const int64_t m = chain.nr_of_inputs();
    std::vector<double> pairs(p.size() * std::size_t(m));
    for (std::size_t s = 0; s < p.size(); ++s) {
        pairs[s * std::size_t(m) + std::size_t(input)] = p[s];
    }
    return Tensor::like(box.inf(), pairs, {int64_t(p.size()), m});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::follow are wrong.
void aux_check_inputs(const Tensor &points, const Tensor &radius,
                      const std::vector<int64_t> &inputs, int64_t n, int64_t m) {
    if (!(points.ndim() == 2 && points.size(1) == n &&
          points.size(0) == int64_t(inputs.size()) + 1 && radius.ndim() == 1 &&
          radius.size(0) == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "needs one point of dimension " + std::to_string(n) +
                      " more than inputs, and a radius of every dimension");
    }
    const bool known =
        std::all_of(inputs.begin(), inputs.end(), [m](int64_t u) { return u >= 0 && u < m; });
    if (!known || !(radius.min().item() > 0)) {
        CORA_FAIL(Error::wrong_value, "the inputs must be from 0 to " + std::to_string(m - 1) +
                                          ", the radius positive");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovDistributions MarkovChain::follow(const Tensor &points, const Tensor &radius,
                                        const std::vector<int64_t> &inputs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points, radius, inputs, field_.dim(), nr_of_inputs());
    }

    // 1. the probabilities of the box at the start of a step, and of the one with both ends
    MarkovDistributions P;
    // 2. one step after the other
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        const Tensor a = aux_row(points, int64_t(k)), b = aux_row(points, int64_t(k) + 1);
        const Interval at(a - radius, a + radius);
        const Interval over(a.minimum(b) - radius, a.maximum(b) + radius);
        P.time_point.push_back(aux_with_input(*this, at, inputs[k]));
        P.time_interval.push_back(aux_with_input(*this, over, inputs[k]));
    }
    // 3. result
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
