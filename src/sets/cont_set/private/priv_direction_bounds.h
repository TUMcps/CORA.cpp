// priv_direction_bounds - the support function from a bound that takes one direction at a time
//
// The methods of the support function that branch or solve programs return a number for one
// direction. Every direction of a batch is taken in turn; the least value is the negative of the
// largest one along the opposite direction.
//
// Syntax:
//           rho = priv_direction_bounds(d, type, bound);
//           I = priv_direction_ranges(d, bound);
//
// Inputs:
//           d - the directions (..., n)
//           type - "upper" or "lower"
//           bound - an upper bound of the largest value along one direction (n); -Inf for the empty
//             set
//
// Outputs:
//           rho - the bounds (...)
//           I - the intervals (..., 1) from the lower to the upper bounds, empty for the empty set
//
// See also: ConPolyZono::support_function, PolyZonotope::support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes one direction at a time

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <functional>
#include <string>

namespace cora::sets {

/// The bounds (...) of the largest ("upper") or the least ("lower") value along the directions d
/// (..., n), from an upper bound along one direction.
Tensor priv_direction_bounds(const Tensor &d, const std::string &type,
                             const std::function<double(const Tensor &)> &bound);

/// The intervals (..., 1) from the lower to the upper bounds; empty for the empty set.
Interval priv_direction_ranges(const Tensor &d, const std::function<double(const Tensor &)> &bound);

/// The interval (..., 1) from the least values to the largest ones (...) along some directions;
/// empty if the largest are -Inf, as for the empty set.
Interval priv_range_of(const Tensor &lower, const Tensor &upper);

/// The point (..., n) of a set that is unbounded along d: Inf sign(d_i), and 0 where d_i = 0.
Tensor priv_infinite_point(const Tensor &d);

/// Raises unless d is a direction of dimension n, the type "upper" or "lower" and splits not
/// negative.
void priv_check_directions(const Tensor &d, int64_t n, const std::string &type, int splits);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
