// priv_vec - the bounds of an interval matrix stacked into one column, as reshape(I, [], 1)
//
// Syntax:
//           Interval v = priv_vec(I);
//
// Inputs:
//           I - interval of matrix bounds (..., rows, cols)
//
// Outputs:
//           v - the interval of bounds (..., rows * cols); the entry in row i and column j is at
//             position i + rows * j
//
// See also: representsa, vertices, volume

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {

Interval priv_vec(const Interval &I);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
