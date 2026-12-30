// priv_times - the entrywise product of two intervals
//
// A NaN operand gives NaN; priv_times takes the NaN of 0 * Inf as 0, priv_times_nan keeps it.
//
// Syntax:
//           auto [lo, hi] = priv_times(a_inf, a_sup, b_inf, b_sup);
//           auto [lo, hi] = priv_times_nan(a_inf, a_sup, b_inf, b_sup);
//
// Inputs:
//           a_inf - the lower bounds of the first factor
//           a_sup - the upper bounds of the first factor
//           b_inf - the lower bounds of the second factor, broadcast against those of the first
//           b_sup - the upper bounds of the second factor, broadcast against those of the first
//
// Outputs:
//           lo - the lower bounds of the hull of the four corner products
//           hi - the upper bounds of the hull of the four corner products
//
// See also: priv_matmul, prod, rdivide

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {

/// r, and NaN where one of a, b, c or d is NaN (elementwise, broadcast).
Tensor priv_keep_nan(const Tensor &a, const Tensor &b, const Tensor &c, const Tensor &d,
                     const Tensor &r);

std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup);

/// The bounds of a result of finite numbers that overflowed: a lower end +Inf is the largest
/// double and an upper end -Inf its negative, so that no product or quotient of the interval is
/// computed from an infinity that is none.
std::pair<Tensor, Tensor> priv_real_ends(const Tensor &lo, const Tensor &hi);

/// priv_times with a corner 0 * Inf kept as NaN.
std::pair<Tensor, Tensor> priv_times_nan(const Tensor &a_inf, const Tensor &a_sup,
                                         const Tensor &b_inf, const Tensor &b_sup);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
