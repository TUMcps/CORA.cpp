// markov_chain - the constructors of a Markov chain over a partition
//
//           p(k + 1) = T(u) p(k)
//
// The outside is never left. The columns of the matrices given are probabilities; a column of zeros
// is a state whose transitions are not known yet.
//
// Syntax:
//           MarkovChain chain(field);
//           MarkovChain chain(field, T, OT);
//
// Inputs:
//           field - the partition of the states, of N cells
//           T - the transition matrices (N + 1, N + 1) of every input; optional, default: none
//           OT - the matrices of the mean over the step of every input; optional, default: none
//
// Outputs:
//           chain - the Markov chain, without transitions if none are given
//
// See also: build, build_reach
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/markovchain.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The nonzero entries of every column of M, the rows ascending.
std::vector<std::vector<std::pair<int64_t, double>>> aux_columns(const SparseMatrix &M) {
    const SparseMatrix Mt = M.transpose();
    std::vector<std::vector<std::pair<int64_t, double>>> columns(std::size_t(M.cols()));
    for (std::size_t j = 0; j < columns.size(); ++j) {
        for (int64_t k = Mt.row_start()[j]; k < Mt.row_start()[j + 1]; ++k) {
            columns[j].emplace_back(Mt.columns()[std::size_t(k)], Mt.values()[std::size_t(k)]);
        }
    }
    return columns;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless M is of n states and every column is a probability or 0.
void aux_check_matrix(const SparseMatrix &M, int64_t n) {
    bool valid = M.rows() == n && M.cols() == n;
    if (valid) {
        for (const auto &column : aux_columns(M)) {
            double sum = 0;
            for (const auto &[state, p] : column) {
                valid = valid && p >= 0;
                sum += p;
            }
            valid = valid && (column.empty() || std::abs(sum - 1) <= numerics::kProbabilitySum);
        }
    }
    if (!valid) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "a transition matrix must be of " + std::to_string(n) +
                      " states with columns that are probabilities or 0");
    }
}

/// Raises if the inputs of MarkovChain::MarkovChain are wrong.
void aux_check_inputs(int64_t n, const std::vector<SparseMatrix> &T,
                      const std::vector<SparseMatrix> &OT) {
    if (T.size() != OT.size()) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("T and OT must have one matrix per input each"));
    }
    for (std::size_t u = 0; u < T.size(); ++u) {
        aux_check_matrix(T[u], n);
        aux_check_matrix(OT[u], n);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovChain::MarkovChain(Partition field) : field_(std::move(field)) {
    // check inputs
    InputChecks checks;

    // 1. no inputs yet: build adds them
}

MarkovChain::MarkovChain(Partition field, const std::vector<SparseMatrix> &T,
                         const std::vector<SparseMatrix> &OT)
    : field_(std::move(field)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(nr_of_states(), T, OT);
    }

    // 1. the columns of every input
    for (std::size_t u = 0; u < T.size(); ++u) {
        inputs_.push_back({aux_columns(T[u]), aux_columns(OT[u])});
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
