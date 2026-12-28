// initial_probability - the probability of the states of a point spread evenly over a set
//
// The shares of the volume of the set in the cells and outside.
//
// Syntax:
//           Tensor p = chain.initial_probability(S);
//
// Inputs:
//           chain - a Markov chain of N cells
//           S - a set of the dimension of the partition with a volume
//
// Outputs:
//           p - the probability of the outside and of every cell (N + 1)
//
// See also: simulate, Partition::exact_intersecting_cells

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/initialProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::initial_probability are wrong.
void aux_check_inputs(const sets::ContSet &S, int64_t dim) {
    if (S.dim() != dim) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the set must have the dimension " + std::to_string(dim) + " of the partition");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor MarkovChain::initial_probability(const sets::ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, field_.dim());
    }

    // 1. the shares of the volume
    const std::vector<double> shares = field_.exact_intersecting_cells(S).shares;
    // 2. as a vector of the states
    return Tensor::from_data(shares, {int64_t(shares.size())});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
