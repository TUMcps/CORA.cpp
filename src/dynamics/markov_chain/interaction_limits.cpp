// interaction_limits - the limits that another vehicle leaves
//
// Syntax:
//           Tensor L = interaction_limits(interaction, other, steps);
//
// Inputs:
//           interaction - the matrix of the pairs ((N + 1) m, (N + 1) m)
//           other - the probabilities (N + 1, m) of the other vehicle at the start of every step
//           steps - the number of steps
//
// Outputs:
//           L - the limits of each of the T steps (T, N + 1, m)
//
// See also: cora/dynamics/markov_chain/traffic.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless every step has the probabilities of the other vehicle.
void aux_check_inputs(const Tensor &interaction, const std::vector<Tensor> &other, int64_t steps) {
    bool valid = steps >= 1 && int64_t(other.size()) >= steps && other.front().ndim() == 2;
    for (int64_t k = 0; valid && k < steps; ++k) {
        valid = other[std::size_t(k)].shape() == other.front().shape();
    }
    const int64_t pairs = valid ? other.front().size(0) * other.front().size(1) : 0;
    if (!(valid && interaction.ndim() == 2 && interaction.size(0) == pairs &&
          interaction.size(1) == pairs)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("needs the probabilities (N + 1, m) of the other vehicle for every "
                              "step and an interaction matrix of (N + 1) m rows and columns"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor interaction_limits(const Tensor &interaction, const std::vector<Tensor> &other,
                          int64_t steps) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(interaction, other, steps);
    }

    // 1. the matrix applied to the pairs of every step
    std::vector<Tensor> limits;
    limits.reserve(std::size_t(steps));
    // 2. the rows by the pairs of the other vehicle
    for (int64_t k = 0; k < steps; ++k) {
        const Tensor &p = other[std::size_t(k)];
        limits.push_back(
            interaction.matmul(p.reshape({p.size(0) * p.size(1), 1})).reshape(p.shape()));
    }
    // 3. one limit per step
    return Tensor::stack(limits, 0);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
