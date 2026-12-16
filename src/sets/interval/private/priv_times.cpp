// priv_times - the entrywise product of two intervals
//
// Syntax:
//           auto [lo, hi] = priv_times(a_inf, a_sup, b_inf, b_sup);
//
// Inputs:
//           a_inf - lower bounds of the first factor (batch..., n)
//           a_sup - upper bounds of the first factor (batch..., n)
//           b_inf - lower bounds of the second factor (batch..., n), broadcast against the first
//           b_sup - upper bounds of the second factor (batch..., n), broadcast against the first
//
// Outputs:
//           lo - lower bounds of the hull of the four corner products (batch..., n)
//           hi - upper bounds of the hull of the four corner products (batch..., n)
//
// See also: priv_times.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/interval/private/priv_times.h"
#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The product with a NaN (0 * Inf) taken as 0.
Tensor aux_corner(const Tensor &a, const Tensor &b) {
    const Tensor product = a.multiply(b);
    return Tensor::where(product.isnan(), product.zeros_like(), product);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup) {
    // 1. the corner products of the lower bound of a
    const Tensor c1 = aux_corner(a_inf, b_inf), c2 = aux_corner(a_inf, b_sup);
    // 2. the corner products of the upper bound of a
    const Tensor c3 = aux_corner(a_sup, b_inf), c4 = aux_corner(a_sup, b_sup);
    // 3. the hull: the least and the largest of the four
    return {c1.minimum(c2).minimum(c3.minimum(c4)), c1.maximum(c2).maximum(c3.maximum(c4))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
