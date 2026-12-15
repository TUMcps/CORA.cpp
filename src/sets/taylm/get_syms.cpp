// get_syms - the polynomial part of a Taylor model as an expression
//
// The sum of c_m a^m over the monomials m of the model, in the order of its terms, as an Expr of
// the variables a_0, ..., a_{vars - 1} (Expr::var(i)); the remainder is left out. It evaluates the
// polynomial at a point (Expr::eval), prints it (Expr::to_string) or differentiates it.
//
// Syntax:
//           p = T.get_syms();
//
// Inputs:
//           T - a Taylor model
//
// Outputs:
//           p - the polynomial part, an expression of the variables of T
//
// See also: get_coef, remainder, evaluate

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/getSyms.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <cstddef>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The term c a^m as an expression.
Expr aux_term(const Taylm::Monomial &m, double c) {
    Expr out(c);
    for (std::size_t i = 0; i < m.size(); ++i) {
        if (m[i] > 0) {
            out = out * pow(Expr::var(int(i)), m[i]);
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Expr Taylm::get_syms() const {
    // check inputs
    InputChecks checks;

    // 1. the sum of the terms, 0 for a model without one
    Expr out(0.0);
    // 2. term after term
    for (const auto &[m, c] : terms_) {
        out = out + aux_term(m, c);
    }
    // 3. the polynomial
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
