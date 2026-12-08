// priv_times - the entrywise product of two intervals
//
// A NaN corner (0 * Inf) is taken as 0.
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
// Outputs:
//           lo - the lower bounds of the hull of the four corner products
//           hi - the upper bounds of the hull of the four corner products
//
// See also: priv_matmul, prod, rdivide

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {

std::pair<Tensor, Tensor> priv_times(const Tensor &a_inf, const Tensor &a_sup, const Tensor &b_inf,
                                     const Tensor &b_sup);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
