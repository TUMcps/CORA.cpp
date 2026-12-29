// priv_times - the entrywise product of two intervals
//
// A NaN operand gives NaN; priv_times takes the NaN of 0 * Inf as 0, priv_times_nan keeps it.
//
// Syntax:
//           auto [lo, hi] = priv_times(a_inf, a_sup, b_inf, b_sup);
//           auto [lo, hi] = priv_times_nan(a_inf, a_sup, b_inf, b_sup);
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

#include <limits>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The product with a NaN taken as 0, as 0 * Inf is one; an element with a NaN operand is
/// replaced by priv_times afterwards, whatever its corners are.
Tensor aux_corner(const Tensor &a, const Tensor &b) {
    const Tensor product = a.multiply(b);
    return Tensor::where(product.isnan(), product.zeros_like(), product);
}

/// Where one of a, b, c or d is NaN.
Tensor aux_any_nan(const Tensor &a, const Tensor &b, const Tensor &c, const Tensor &d) {
    return a.isnan().maximum(b.isnan()).maximum(c.isnan().maximum(d.isnan()));
}

/// The hull of the four corner products; a corner 0 * Inf is 0 with zero_times_inf, else NaN.
std::pair<Tensor, Tensor> aux_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                    const Tensor &b_sup, bool zero_times_inf) {
    const auto corner = [zero_times_inf](const Tensor &a, const Tensor &b) {
        return zero_times_inf ? aux_corner(a, b) : a.multiply(b);
    };
    // 1. the corner products of the lower bound of a
    const Tensor c1 = corner(a_inf, b_inf), c2 = corner(a_inf, b_sup);
    // 2. the corner products of the upper bound of a
    const Tensor c3 = corner(a_sup, b_inf), c4 = corner(a_sup, b_sup);
    // 3. the hull: the least and the largest of the four
    const Tensor lo = c1.minimum(c2).minimum(c3.minimum(c4));
    const Tensor hi = c1.maximum(c2).maximum(c3.maximum(c4));
    // 4. a NaN operand gives NaN, whatever the minimum of the backend does with it
    const Tensor bad = aux_any_nan(a_inf, a_sup, b_inf, b_sup), nan = a_inf + a_sup + b_inf + b_sup;
    const Tensor low = Tensor::where(bad, nan, lo), high = Tensor::where(bad, nan, hi);
    if (zero_times_inf) {
        return {low, high};
    }
    // 5. else a NaN corner stays as well
    return {priv_keep_nan(c1, c2, c3, c4, low), priv_keep_nan(c1, c2, c3, c4, high)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_keep_nan(const Tensor &a, const Tensor &b, const Tensor &c, const Tensor &d,
                     const Tensor &r) {
    // 1. where an operand is NaN the sum of the operands, which is NaN; elsewhere the result
    return Tensor::where(aux_any_nan(a, b, c, d), a + b + c + d, r);
}

std::pair<Tensor, Tensor> priv_real_ends(const Tensor &lo, const Tensor &hi) {
    // 1. infinity and the largest double
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kMax = std::numeric_limits<double>::max();
    // 2. the infinities of the wrong sign
    const Tensor above = lo.scalar_op(Tensor::Binary::equal, kInf);
    const Tensor below = hi.scalar_op(Tensor::Binary::equal, -kInf);
    // 3. the largest numbers in their place
    return {Tensor::where(above, lo.full_like(lo.shape(), kMax), lo),
            Tensor::where(below, hi.full_like(hi.shape(), -kMax), hi)};
}

std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup) {
    // 1. a corner 0 * Inf is 0
    const auto [lo, hi] = aux_times(a_inf, a_sup, b_inf, b_sup, true);
    // 2. an overflowed end is no infinity
    return priv_real_ends(lo, hi);
}

std::pair<Tensor, Tensor> priv_times_nan(const Tensor &a_inf, const Tensor &a_sup,
                                         const Tensor &b_inf, const Tensor &b_sup) {
    // 1. a corner 0 * Inf stays NaN
    return aux_times(a_inf, a_sup, b_inf, b_sup, false);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
