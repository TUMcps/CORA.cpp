// basic - the transition matrices of a Markov chain
//
// Column j of T(u) is the probability of the states after a step from state j with the input u, and
// column j of OT(u) its mean over the step.
//
// Syntax:
//           SparseMatrix T = chain.T(input);
//           SparseMatrix OT = chain.OT(input);
//
// Inputs:
//           chain - a Markov chain of N cells
//           input - the number of the input, from 0
//
// Outputs:
//           T - the transitions at the end of a step (N + 1, N + 1)
//           OT - the transitions over a step (N + 1, N + 1)
//
// See also: build, build_reach

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/get.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square matrix of the columns.
SparseMatrix aux_matrix(const std::vector<std::vector<std::pair<int64_t, double>>> &columns) {
    std::vector<int64_t> i, j;
    std::vector<double> v;
    for (std::size_t c = 0; c < columns.size(); ++c) {
        for (const auto &[state, p] : columns[c]) {
            i.push_back(state);
            j.push_back(int64_t(c));
            v.push_back(p);
        }
    }
    const auto n = int64_t(columns.size());
    return {n, n, i, j, v};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the chain has no such input.
void aux_check_inputs(int64_t input, int64_t count) {
    if (input < 0 || input >= count) {
        CORA_FAIL(Error::out_of_domain,
                  "there is no input " + std::to_string(input) + " of " + std::to_string(count));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// ============================================  T  =========================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The transitions of the input at the end of a step.
SparseMatrix MarkovChain::T(int64_t input) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, nr_of_inputs());
    }

    // 1. the matrix of the columns
    return aux_matrix(inputs_[std::size_t(input)].T);
}


// ===========================================  OT  =========================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The transitions of the input over a step.
SparseMatrix MarkovChain::OT(int64_t input) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, nr_of_inputs());
    }

    // 1. the matrix of the columns
    return aux_matrix(inputs_[std::size_t(input)].OT);
}


// =======================================  transitions  ====================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The transitions of the input; the inputs up to it are added, each with the outside only.
MarkovChain::Transitions &MarkovChain::transitions(int64_t input) {
    const auto states = std::size_t(nr_of_states()), count = std::size_t(input) + 1;
    std::vector<Column> columns(states);
    columns.front() = {{0, 1.0}};
    inputs_.resize(std::max(inputs_.size(), count), {.T = columns, .OT = columns});
    return inputs_[std::size_t(input)];
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
