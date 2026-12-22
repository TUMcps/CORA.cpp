// priv_times - the entrywise product of two intervals
//
// A NaN operand gives NaN; only the NaN of 0 * Inf is taken as 0.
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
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

/// The product with a NaN from 0 * Inf taken as 0; a NaN operand stays.
Tensor aux_corner(const Tensor &a, const Tensor &b) {
    const Tensor product = a.multiply(b);
    const Tensor operand = a.isnan().maximum(b.isnan());
    return Tensor::where(product.isnan().multiply(operand.ones_like() - operand),
                         product.zeros_like(), product);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_keep_nan(const Tensor &a, const Tensor &b, const Tensor &c, const Tensor &d,
                     const Tensor &r) {
    // 1. where an operand is NaN
    const Tensor bad = a.isnan().maximum(b.isnan()).maximum(c.isnan().maximum(d.isnan()));
    // 2. there the sum of the operands, which is NaN; elsewhere the result
    return Tensor::where(bad, a + b + c + d, r);
}

std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup) {
    // 1. the corner products of the lower bound of a
    const Tensor c1 = aux_corner(a_inf, b_inf), c2 = aux_corner(a_inf, b_sup);
    // 2. the corner products of the upper bound of a
    const Tensor c3 = aux_corner(a_sup, b_inf), c4 = aux_corner(a_sup, b_sup);
    // 3. the hull: the least and the largest of the four
    const Tensor lo = c1.minimum(c2).minimum(c3.minimum(c4));
    const Tensor hi = c1.maximum(c2).maximum(c3.maximum(c4));
    // 4. a NaN operand gives NaN, whatever the minimum of the backend does with it
    return {priv_keep_nan(a_inf, a_sup, b_inf, b_sup, lo),
            priv_keep_nan(a_inf, a_sup, b_inf, b_sup, hi)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
