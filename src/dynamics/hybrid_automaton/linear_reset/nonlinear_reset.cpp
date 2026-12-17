// nonlinear_reset - a linear reset as a nonlinear reset
//
// The reset x+ = A x + B u + c as the nonlinear reset of the expressions sum_j A_ij x_j +
// sum_j B_ij u_j + c_i, which the reset of a transition needs when a linear and a nonlinear reset
// jump together (Transition::synchronize). Zero entries are left out.
//
// Syntax:
//           nonlin = reset.nonlinear_reset();
//
// Inputs:
//           reset - a linear reset from n to q states, with m inputs
//
// Outputs:
//           nonlin - the same map as a NonlinearReset
//
// See also: NonlinearReset, Transition::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/nonlinearReset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum c + sum_j w[j] var(offset + j) over the nonzero weights w of one row.
Expr aux_row(Expr e, const std::vector<double> &w, std::size_t at, int64_t len, int64_t offset) {
    for (int64_t j = 0; j < len; ++j) {
        const double v = w[at + std::size_t(j)];
        e = v == 0.0 ? e : e + Expr(v) * Expr::var(int(offset + j));
    }
    return e;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearReset LinearReset::nonlinear_reset() const {
    // 1. the matrices on the host
    const int64_t n = pre_state_dim(), q = post_state_dim(), m = input_dim();
    const std::vector<double> a = A_.data(), b = B_ ? B_->data() : std::vector<double>{};
    const std::vector<double> c = c_ ? c_->data() : std::vector<double>(std::size_t(q), 0.0);
    // 2. the components
    std::vector<Expr> f;
    f.reserve(std::size_t(q));
    // 3. each component: the offset, then the terms of the states and the inputs
    for (int64_t i = 0; i < q; ++i) {
        const Expr e = aux_row(Expr(c[std::size_t(i)]), a, std::size_t(i * n), n, 0);
        f.push_back(aux_row(e, b, std::size_t(i * m), m, n));
    }
    // 4. the nonlinear reset of the same map
    return NonlinearReset(std::move(f), n, m);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
