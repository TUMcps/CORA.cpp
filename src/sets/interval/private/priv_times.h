// priv_times - the entrywise product of two intervals
//
// A NaN operand gives NaN; the NaN of 0 * Inf is taken as 0, or kept without zero_times_inf.
//
// Syntax:
//           auto [lo, hi] = priv_times(a_inf, a_sup, b_inf, b_sup);
//
// Inputs:
//           a_inf - the lower bounds of the first factor
//           a_sup - the upper bounds of the first factor
//           b_inf - the lower bounds of the second factor, broadcast against those of the first
//           b_sup - the upper bounds of the second factor, broadcast against those of the first
//
//           zero_times_inf - whether a corner 0 * Inf is 0 (else NaN); default true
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

/// The hull of the corner products; a corner 0 * Inf is 0, or stays NaN without zero_times_inf.
std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup, bool zero_times_inf = true);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
