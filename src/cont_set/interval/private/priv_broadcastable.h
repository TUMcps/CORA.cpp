// priv_broadcastable - whether two shapes broadcast to one, as numpy's rule
//
// Syntax:
//           bool ok = priv_broadcastable(a, b);
//
// Inputs:
//           a - a shape (a list of sizes)
//           b - a shape (a list of sizes)
//
// Outputs:
//           ok - whether, from the last axis on, each pair of sizes is equal or has a 1
//
// See also: rdivide, power

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

bool priv_broadcastable(const std::vector<int64_t> &a, const std::vector<int64_t> &b);

bool priv_fits_elements(const Tensor &x, const Interval &I);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
