// joint - the Markov chain of the pairs of state and input
//
// The pair of state j and input u is j m + u for m inputs. One step without limits on the inputs is
// p+ = gamma T p; projection p is the probability of the states.
//
// Syntax:
//           JointChain J = chain.joint(gamma);
//
// Inputs:
//           chain - a Markov chain of N cells and m inputs
//           gamma - how freely the inputs change, positive
//
// Outputs:
//           J.T - the transitions at the end of a step ((N + 1) m, (N + 1) m)
//           J.OT - the transitions over a step
//           J.gamma - the change of the inputs
//           J.projection - the sum over the inputs (N + 1, (N + 1) m)
//
// See also: simulate
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/convertTransitionMatrix.m
// CORALean: DiscrDynamics/MarkovChain/Operations/ConvertTransitionMatrix.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries of a sparse matrix by their coordinates.
struct Entries {
    std::vector<int64_t> i, j;
    std::vector<double> v;

    void add(int64_t row, int64_t col, double value) {
        i.push_back(row);
        j.push_back(col);
        v.push_back(value);
    }
};

/// The matrix on the pairs that applies M[u] to those of the input u.
SparseMatrix aux_pairs(const std::vector<SparseMatrix> &M) {
    const auto m = int64_t(M.size());
    Entries e;
    for (int64_t u = 0; u < m; ++u) {
        const SparseMatrix &P = M[std::size_t(u)];
        for (int64_t r = 0; r < P.rows(); ++r) {
            for (int64_t k = P.row_start()[std::size_t(r)]; k < P.row_start()[std::size_t(r) + 1];
                 ++k) {
                e.add(r * m + u, P.columns()[std::size_t(k)] * m + u, P.values()[std::size_t(k)]);
            }
        }
    }
    const int64_t size = M.front().rows() * m;
    return {size, size, e.i, e.j, e.v};
}

/// The matrix G on the inputs of every state.
SparseMatrix aux_blocks(const Tensor &G, int64_t states) {
    const int64_t m = G.size(0);
    const std::vector<double> g = G.data();
    Entries e;
    for (int64_t s = 0; s < states; ++s) {
        for (int64_t k = 0; k < m * m; ++k) {
            e.add(s * m + k / m, s * m + k % m, g[std::size_t(k)]);
        }
    }
    return {states * m, states * m, e.i, e.j, e.v};
}

/// The sum over the inputs of every state.
SparseMatrix aux_projection(int64_t states, int64_t m) {
    Entries e;
    for (int64_t k = 0; k < states * m; ++k) {
        e.add(k / m, k, 1.0);
    }
    return {states, states * m, e.i, e.j, e.v};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::joint are wrong.
void aux_check_inputs(double gamma, int64_t inputs) {
    if (!(std::isfinite(gamma) && gamma > 0) || inputs < 1) {
        CORA_FAIL(Error::wrong_value, "gamma must be positive, got " + std::to_string(gamma) +
                                          ", and the chain needs at least one input");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

JointChain MarkovChain::joint(double gamma) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(gamma, nr_of_inputs());
    }

    // 1. the matrices of the inputs
    std::vector<SparseMatrix> ends, over;
    // 2. one input after the other
    for (int64_t u = 0; u < nr_of_inputs(); ++u) {
        ends.push_back(T(u));
        over.push_back(OT(u));
    }
    // 3. those of the pairs, the change of the inputs, and the sum over them
    return {aux_pairs(ends), aux_pairs(over),
            aux_blocks(priv_input_change(nr_of_inputs(), gamma), nr_of_states()),
            aux_projection(nr_of_states(), nr_of_inputs())};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
