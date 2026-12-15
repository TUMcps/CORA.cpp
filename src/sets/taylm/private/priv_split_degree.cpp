// priv_split_degree - a Taylor model split by the degree of its terms
//
// The terms of degree at most d form the first model, without a remainder; the terms of higher
// degree and the remainder form the second. The two add up to the model. The bounds by linear and
// quadratic dominance split a model into its linear part and the rest.
//
// Syntax:
//           [L, H] = priv_split_degree(T, d);
//
// Inputs:
//           T - a Taylor model
//           d - the largest degree of the first part, nonnegative
//
// Outputs:
//           L - the terms of degree at most d
//           H - the terms of higher degree, with the remainder of T
//
// See also: priv_opt_lin_quad

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: optLinQuad.m splits the properties of the object (aux_splitLinHighOrder)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_opt.h"

#include <array>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::array<Taylm, 2> priv_split_degree(const Taylm &T, int d) {
    // 1. two models without terms, the second with the remainder of T
    std::array<Taylm, 2> out = {Taylm(T.vars_, T.max_order_), Taylm(T.vars_, T.max_order_)};
    out[1].rem_lo_ = T.rem_lo_;
    out[1].rem_hi_ = T.rem_hi_;
    // 2. every term to the part of its degree
    for (const auto &[m, c] : T.terms_) {
        int degree = 0;
        for (const int e : m) {
            degree += e;
        }
        out[degree <= d ? 0 : 1].terms_[m] = c;
    }
    // 3. the two parts
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
