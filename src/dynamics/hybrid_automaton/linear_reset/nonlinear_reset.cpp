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
#include <optional>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Puts the terms w[j] var(offset + j) of the nonzero weights of one row in front of the sum e,
/// nested to the right.
std::optional<Expr> aux_row(std::optional<Expr> e, const std::vector<double> &w, std::size_t at,
                            int64_t len, int64_t offset) {
    for (int64_t j = len - 1; j >= 0; --j) {
        const double v = w[at + std::size_t(j)];
        if (v != 0.0) {
            const Expr term = Expr(v) * Expr::var(int(offset + j));
            e = e ? term + *e : term;
        }
    }
    return e;
}


/// The sum plus the offset, the offset alone without terms.
Expr aux_offset(const std::optional<Expr> &terms, double c) {
    return terms ? *terms + Expr(c) : Expr(c);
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
    // 3. each component: the sum of the terms of the states, then of the inputs, plus the offset
    for (int64_t i = 0; i < q; ++i) {
        const auto inputs = aux_row(std::nullopt, b, std::size_t(i * m), m, n);
        f.push_back(aux_offset(aux_row(inputs, a, std::size_t(i * n), n, 0), c[std::size_t(i)]));
    }
    // 4. the nonlinear reset of the same map
    return NonlinearReset(std::move(f), n, m);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
