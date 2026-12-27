// priv_check_entries - the check of the positions of take and assign
//
// Syntax:
//           priv_check_entries(I, indices, axis);
//
// Inputs:
//           I - an interval
//           indices - positions on the axis, 0-based
//           axis - an element axis, counted from the end
//
// Outputs:
//           -
//
// See also: Interval::take, Interval::assign

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's indexing checks itself

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

/// Raises unless the axis names an element axis and every index lies on it.
void priv_check_entries(const Interval &I, const std::vector<int64_t> &indices, int axis);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
