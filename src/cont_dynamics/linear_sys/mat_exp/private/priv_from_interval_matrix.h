// priv_from_interval_matrix - an interval matrix as a matrix zonotope
//
// The center is the midpoint of each entry and each generator carries the radius of one entry.
//
// Syntax:
//           Zonotope Z = priv_from_interval_matrix(A);
//
// Inputs:
//           A - interval matrix (..., n, m)
//
// Outputs:
//           Z - center of A and one generator per entry, the radius of that entry, in column order
//
// See also: expm_independent, interval_matrix

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"


namespace cora::dynamics {

sets::Zonotope priv_from_interval_matrix(const sets::Interval &I);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
