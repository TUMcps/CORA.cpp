// priv_bounds - the bounds of a range as host vectors
//
// See also: priv_bounds.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>
#include <utility>
#include <vector>

namespace cora::tensor {

/// The host bounds of a range, for a decision on the values.
std::pair<std::vector<double>, std::vector<double>> priv_bounds(const Range &a);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
