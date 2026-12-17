// lift - a linear reset of some states as a reset of more states
//
// The reset A x + B u + c of n states and m inputs becomes one of N states and M inputs: the rows
// and columns state_bind carry A, the rows state_bind and the columns input_bind carry B, the rows
// state_bind carry c; every other state keeps its value with identity, else it becomes 0 (to be
// added to the resets of the other components, synchronize).
//
// Raises Error::not_supported if the reset changes the number of states;
// Error::wrong_value if the binds have the wrong lengths or leave N or M.
//
// Syntax:
//           lifted = reset.lift(N, M, state_bind, input_bind, identity);
//
// Inputs:
//           reset - a linear reset from n to n states, with m inputs
//           N - the number of states of the result
//           M - the number of inputs of the result
//           state_bind - where the n states are among the N (0-based)
//           input_bind - where the m inputs are among the M (0-based)
//           identity - whether the other states keep their values (else 0)
//
// Outputs:
//           lifted - the reset from N to N states with M inputs (no B if M = 0)
//
// See also: LinearReset::synchronize, NonlinearReset::lift, Transition::lift

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrices of the large space on the host: A (N, N), B (N, M) and c (N).
struct Blocks {
    std::vector<double> A, B, c;
};

/// The large matrices: the identity or 0 on all states, B and c zero.
Blocks aux_start(int64_t N, int64_t M, bool identity) {
    Blocks out{std::vector<double>(std::size_t(N * N), 0.0),
               std::vector<double>(std::size_t(N * M), 0.0),
               std::vector<double>(std::size_t(N), 0.0)};
    for (int64_t i = 0; i < N && identity; ++i) {
        out.A[std::size_t(i * N + i)] = 1.0;
    }
    return out;
}

/// Writes row i of the reset (a, b, c of n states and m inputs) into the row of its bound state.
void aux_place_row(Blocks &L, int64_t i, int64_t n, int64_t m, int64_t N, int64_t M,
                   const std::vector<double> &a, const std::vector<double> &b,
                   const std::vector<double> &c, const std::vector<int64_t> &state_bind,
                   const std::vector<int64_t> &input_bind) {
    const int64_t r = state_bind[std::size_t(i)];
    for (int64_t j = 0; j < n; ++j) {
        L.A[std::size_t(r * N + state_bind[std::size_t(j)])] = a[std::size_t(i * n + j)];
    }
    for (int64_t j = 0; j < m; ++j) {
        L.B[std::size_t(r * M + input_bind[std::size_t(j)])] = b[std::size_t(i * m + j)];
    }
    L.c[std::size_t(r)] = c[std::size_t(i)];
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearReset LinearReset::lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                              const std::vector<int64_t> &input_bind, bool identity) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_lift(pre_state_dim(), post_state_dim(), input_dim(), N, M, state_bind,
                        input_bind);
    }

    // 1. the matrices of the reset on the host
    const int64_t n = pre_state_dim(), m = input_dim();
    const std::vector<double> a = A_.data(), b = B_ ? B_->data() : std::vector<double>{};
    const std::vector<double> c = c_ ? c_->data() : std::vector<double>(std::size_t(n), 0.0);
    // 2. the identity or 0 on the other states
    Blocks L = aux_start(N, M, identity);
    // 3. the rows of the bound states, the columns of the bound states and inputs
    for (int64_t i = 0; i < n; ++i) {
        aux_place_row(L, i, n, m, N, M, a, b, c, state_bind, input_bind);
    }
    // 4. the reset of the large space, without B if it has no inputs
    const std::optional<Tensor> B =
        M > 0 ? std::optional(Tensor::like(A_, L.B, {N, M})) : std::nullopt;
    return LinearReset(Tensor::like(A_, L.A, {N, N}), B, Tensor::like(A_, L.c, {N}));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
