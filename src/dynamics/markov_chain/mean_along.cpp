// mean_along - the mean of a dimension of the partition in every segment of another one
//
// For the position and the velocity of a car: the mean velocity at every position of its path, over
// all times. Every cell stands for its center.
//
// Syntax:
//           Tensor v = chain.mean_along(p, of, along);
//
// Inputs:
//           chain - a Markov chain of N cells
//           p - the probabilities to be averaged, each of the states (N + 1) or pairs (N + 1, m)
//           of - the dimension whose mean is wanted, from 0
//           along - the dimension of the segments, from 0
//
// Outputs:
//           v - the mean in every segment (s), 0 where the probability is 0
//
// See also: marginal, simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_avgVelocityOnPath.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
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

/// The sum of the probabilities of the states over all p.
std::vector<double> aux_total(const std::vector<Tensor> &p) {
    std::vector<double> total;
    for (const Tensor &q : p) {
        const std::vector<double> states = (q.ndim() == 2 ? q.sum(1) : q).data();
        total.resize(states.size());
        for (std::size_t i = 0; i < states.size(); ++i) {
            total[i] += states[i];
        }
    }
    return total;
}

/// The probability of every segment and its product with the dimension that is averaged.
struct Sums {
    std::vector<double> weight, value;
};

/// The sums over the cells, each at its center.
Sums aux_sums(const Partition &field, const std::vector<double> &total, int64_t of, int64_t along,
              std::size_t count) {
    std::vector<int64_t> cells(total.size() - 1);
    std::iota(cells.begin(), cells.end(), 0);
    const std::vector<std::vector<int64_t>> segments = field.cell_segments(cells);
    const std::vector<Tensor> centers = field.cell_center(cells);
    Sums sums{std::vector<double>(count), std::vector<double>(count)};
    for (std::size_t c = 0; c < cells.size(); ++c) {
        const auto s = std::size_t(segments[c][std::size_t(along)]);
        sums.weight[s] += total[c + 1];
        sums.value[s] += total[c + 1] * centers[c].data()[std::size_t(of)];
    }
    return sums;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::mean_along are wrong.
void aux_check_inputs(const std::vector<Tensor> &p, int64_t of, int64_t along, int64_t states,
                      int64_t n) {
    bool valid = !p.empty();
    for (const Tensor &q : p) {
        valid = valid && (q.ndim() == 1 || q.ndim() == 2) && q.size(0) == states;
    }
    if (!valid) {
        CORA_FAIL(Error::dimension_mismatch,
                  "every p must have " + std::to_string(states) + " entries or rows");
    }
    if (of < 0 || of >= n || along < 0 || along >= n) {
        CORA_FAIL(Error::out_of_domain,
                  "the dimensions must be from 0 to " + std::to_string(n - 1));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor MarkovChain::mean_along(const std::vector<Tensor> &p, int64_t of, int64_t along) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, of, along, nr_of_states(), field_.dim());
    }

    // 1. the probability of the states, summed over all p
    const std::vector<double> total = aux_total(p);
    // 2. the sums of the segments
    const auto count = std::size_t(field_.nr_of_segments()[std::size_t(along)]);
    const Sums sums = aux_sums(field_, total, of, along, count);
    // 3. the means
    std::vector<double> mean(count);
    // 4. of the segments with a probability
    for (std::size_t s = 0; s < mean.size(); ++s) {
        mean[s] = sums.weight[s] > 0 ? sums.value[s] / sums.weight[s] : 0.0;
    }
    // 5. as a vector
    return Tensor::like(p.front(), mean, {int64_t(mean.size())});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
