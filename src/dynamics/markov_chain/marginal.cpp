// marginal - the probability of the segments of a dimension of the partition
//
// The sum over the cells of each segment, and over the inputs. The outside is left out, so that the
// sum is 1 minus its probability.
//
// Syntax:
//           Tensor q = chain.marginal(p, dim);
//
// Inputs:
//           chain - a Markov chain of N cells
//           p - a probability of the states (N + 1), or of the pairs of state and input (N + 1, m)
//           dim - the dimension, from 0
//
// Outputs:
//           q - the probability of every segment of the dimension (s)
//
// See also: mean_along, simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::marginal are wrong.
void aux_check_inputs(const Tensor &p, int64_t dim, int64_t states, int64_t n) {
    if (!((p.ndim() == 1 || p.ndim() == 2) && p.size(0) == states)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "p must have " + std::to_string(states) + " entries or rows, one per state");
    }
    if (dim < 0 || dim >= n) {
        CORA_FAIL(Error::out_of_domain, "there is no dimension " + std::to_string(dim));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor MarkovChain::marginal(const Tensor &p, int64_t dim) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, dim, nr_of_states(), field_.dim());
    }

    // 1. the probability of the states
    const std::vector<double> states = (p.ndim() == 2 ? p.sum(1) : p).data();
    // 2. the segments of the cells
    std::vector<int64_t> cells(states.size() - 1);
    std::iota(cells.begin(), cells.end(), 0);
    const std::vector<std::vector<int64_t>> segments = field_.cell_segments(cells);
    // 3. a sum per segment
    std::vector<double> sums(std::size_t(field_.nr_of_segments()[std::size_t(dim)]));
    // 4. over its cells
    for (std::size_t c = 0; c < cells.size(); ++c) {
        sums[std::size_t(segments[c][std::size_t(dim)])] += states[c + 1];
    }
    // 5. as a vector
    return Tensor::like(p, sums, {int64_t(sums.size())});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
