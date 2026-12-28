// stretch - the Markov chain whose step is several steps of this one
//
// With the input held over all k steps, the transitions at the end are T^k and those over the step
// the mean of OT T^i for i = 0, ..., k - 1.
//
// Syntax:
//           MarkovChain longer = chain.stretch(factor);
//
// Inputs:
//           chain - a Markov chain
//           factor - the number of steps, at least 1
//
// Outputs:
//           longer - the chain of the longer step
//
// See also: build, simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/stretch.m
// CORALean: DiscrDynamics/MarkovChain/Operations/Stretch.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Column = std::vector<std::pair<int64_t, double>>;

/// The nonzero entries of p.
Column aux_nonzeros(const std::vector<double> &p) {
    Column entries;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] != 0) {
            entries.emplace_back(int64_t(i), p[i]);
        }
    }
    return entries;
}

/// Adds M p times s to the sum, for the columns M.
void aux_add_product(const std::vector<Column> &M, const Column &p, double s,
                     std::vector<double> &sum) {
    for (const auto &[j, q] : p) {
        if (M[std::size_t(j)].empty()) {
            CORA_FAIL(Error::wrong_value,
                      "the cell " + std::to_string(j - 1) + " has no transitions yet");
        }
        for (const auto &[i, v] : M[std::size_t(j)]) {
            sum[std::size_t(i)] += s * v * q;
        }
    }
}

/// M^k p for the columns M.
Column aux_steps(const std::vector<Column> &M, Column p, int64_t k) {
    for (int64_t i = 0; i < k; ++i) {
        std::vector<double> next(M.size());
        aux_add_product(M, p, 1, next);
        p = aux_nonzeros(next);
    }
    return p;
}

/// The mean of OT T^i for i below k, from the state c.
Column aux_mean(const std::vector<Column> &T, const std::vector<Column> &OT, std::size_t c,
                int64_t k) {
    std::vector<double> sum(T.size());
    if (T[c].empty()) {
        return {};
    }
    Column p{{int64_t(c), 1.0}};
    for (int64_t i = 0; i < k; ++i) {
        aux_add_product(OT, p, 1.0 / double(k), sum);
        p = aux_steps(T, p, 1);
    }
    return aux_nonzeros(sum);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::stretch are wrong.
void aux_check_inputs(int64_t factor) {
    if (factor < 1) {
        CORA_FAIL(Error::wrong_value, "factor must be at least 1, got " + std::to_string(factor));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovChain MarkovChain::stretch(int64_t factor) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(factor);
    }

    // 1. the chain, of the same partition
    MarkovChain longer = *this;
    // 2. every column of every input over the steps
    for (std::size_t u = 0; u < inputs_.size(); ++u) {
        for (std::size_t c = 0; c < inputs_[u].T.size(); ++c) {
            longer.inputs_[u].T[c] = aux_steps(inputs_[u].T, inputs_[u].T[c], factor - 1);
            longer.inputs_[u].OT[c] = aux_mean(inputs_[u].T, inputs_[u].OT, c, factor);
        }
    }
    // 3. result
    return longer;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
