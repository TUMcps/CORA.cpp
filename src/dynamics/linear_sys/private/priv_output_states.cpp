// priv_output_states - the states that the rows of an output can see
//
// For x' = A x + B u and the rows C_s C x: the states that a row reads, those that the derivative
// of one of these reads, and so on through the nonzeros of A. No other state has an effect on a
// row, so the rows of the system with these states alone are the same. A row reads the state i if
// C_s(q, j) and C(j, i) are not zero for some j; a NaN is not zero. Every state enters the search
// once, so each row of A is read at most once, of a sparse A its stored entries.
//
// Syntax:
//           std::vector<int64_t> states = priv_output_states(sys, Cs);
//           LinearSys seen = priv_select_states(sys, states);
//           Zonotope R0_seen = priv_select_states(R0, states);
//
// Inputs:
//           sys - linear system, with a dense or a sparse A
//           Cs - the rows of the halfspaces in the output, row-major
//           R0 - a set of states
//
// Outputs:
//           states - the numbers of the states, increasing
//           seen - the system of these states
//           R0_seen - the set in these coordinates
//
// See also: priv_verify_ra_support_function

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORALean: ContDynamics/LinearSys/Operations/OutputStates.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_output_states.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using cora::sets::Zonotope;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The search --------------------------------------------------------------------------------------

/// The states found so far, and those whose row of A is still to be read.
struct Search {
    std::vector<char> seen;
    std::vector<int64_t> open;
    std::size_t found = 0;

    explicit Search(int64_t n) : seen(std::size_t(n), 0) {}

    /// Adds the state i if its entry is not zero.
    void read(std::size_t i, double entry) {
        if (seen[i] == 0 && entry != 0) {
            seen[i] = 1;
            open.push_back(int64_t(i));
            ++found;
        }
    }

    /// Adds the states of the nonzero entries of a row of n entries.
    void read(const double *row) {
        for (std::size_t i = 0; i < seen.size(); ++i) {
            read(i, row[i]);
        }
    }

    /// The states found, in increasing order.
    std::vector<int64_t> states() const {
        std::vector<int64_t> out;
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i] != 0) {
                out.push_back(int64_t(i));
            }
        }
        return out;
    }
};

/// The outputs j that a row of the halfspaces reads: C_s(q, j) is not zero for some q.
std::vector<char> aux_read_outputs(const std::vector<double> &Cs, int64_t p) {
    std::vector<char> read(std::size_t(p), 0);
    for (std::size_t e = 0; e < Cs.size(); ++e) {
        if (Cs[e] != 0) {
            read[e % std::size_t(p)] = 1;
        }
    }
    return read;
}

/// The states that the outputs of the halfspaces read; the outputs are the states without C.
Search aux_read_states(const LinearSys &sys, const std::vector<double> &Cs) {
    const int64_t n = sys.dim(), p = sys.C() ? sys.C()->shape()[0] : n;
    const std::vector<char> outputs = aux_read_outputs(Cs, p);
    const std::vector<double> C = sys.C() ? sys.C()->data() : std::vector<double>();
    Search search(n);
    for (std::size_t j = 0; j < outputs.size(); ++j) {
        if (outputs[j] != 0 && sys.C()) {
            search.read(&C[j * std::size_t(n)]);
        } else if (outputs[j] != 0) {
            search.read(j, 1.0);
        }
    }
    return search;
}

/// Adds the states that the rows of A of the states found read, until none is added or all are
/// found; of a sparse A the stored entries alone.
void aux_follow(Search &search, const LinearSys &sys) {
    const SparseMatrix *S = sys.A_sparse();
    const std::vector<double> A = S ? std::vector<double>() : sys.A().data();
    while (!search.open.empty() && search.found < search.seen.size()) {
        const auto k = std::size_t(search.open.back());
        search.open.pop_back();
        if (!S) {
            search.read(&A[k * search.seen.size()]);
            continue;
        }
        const auto end = std::size_t(S->row_start()[k + 1]);
        for (auto e = std::size_t(S->row_start()[k]); e < end; ++e) {
            search.read(std::size_t(S->columns()[e]), S->values()[e]);
        }
    }
}


// The system of the states ------------------------------------------------------------------------

/// The dense rows and columns `states` of A; a sparse A is not formed for them.
Tensor aux_select(const LinearSys &sys, const std::vector<int64_t> &states) {
    const SparseMatrix *S = sys.A_sparse();
    if (!S) {
        return sys.A().take(states, 0).take(states, 1);
    }
    std::vector<int64_t> at(std::size_t(S->cols()), -1); // the new number of each state
    for (std::size_t i = 0; i < states.size(); ++i) {
        at[std::size_t(states[i])] = int64_t(i);
    }
    const std::size_t k = states.size();
    std::vector<double> A(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        const auto row = std::size_t(states[i]);
        const auto end = std::size_t(S->row_start()[row + 1]);
        for (auto e = std::size_t(S->row_start()[row]); e < end; ++e) {
            const int64_t j = at[std::size_t(S->columns()[e])];
            if (j >= 0) {
                A[i * k + std::size_t(j)] = S->values()[e];
            }
        }
    }
    return Tensor::like(*sys.B(), A, {int64_t(k), int64_t(k)});
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> priv_output_states(const LinearSys &sys, const std::vector<double> &Cs) {
    // 1. the states that the rows read
    Search search = aux_read_states(sys, Cs);
    // 2. the states that their derivatives read, until none is added
    aux_follow(search, sys);
    // 3. in increasing order
    return search.states();
}

LinearSys priv_select_states(const LinearSys &sys, const std::vector<int64_t> &states) {
    // 1. the rows and the columns of A
    const Tensor A = aux_select(sys, states);
    // 2. without inputs there is no output matrix either
    if (!sys.B()) {
        return LinearSys(A);
    }
    // 3. the outputs keep their number
    const Tensor B = sys.B()->take(states, 0);
    return sys.C() ? LinearSys(A, B, sys.C()->take(states, 1)) : LinearSys(A, B);
}

Zonotope priv_select_states(const Zonotope &Z, const std::vector<int64_t> &states) {
    // 1. the entries of the center and of every generator
    return Zonotope(Z.center().take(states, 0), Z.generators().take(states, 1));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
