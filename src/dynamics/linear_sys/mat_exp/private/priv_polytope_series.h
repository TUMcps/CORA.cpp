// priv_polytope_series - the Taylor terms of the exponential of a matrix polytope
//
// Syntax:
//           const auto [sum, power] = priv_polytope_series(A, order);
//
// Inputs:
//           A - a square matrix polytope
//           order - the highest order, nonnegative
//
// Outputs:
//           sum - the matrix polytope of sum_{i=0}^{order} A^i / i!
//           power - the matrix polytope of A^order
//
// See also: expm_independent, expm_independent_mixed

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matPolytope/expmInd.m
// CORA: matrixSet/@matPolytope/expmIndMixed.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <utility>

namespace cora::dynamics {

/// Raises if A is not one square matrix polytope or an order is negative.
void priv_check_polytope_expm(const sets::Polytope &A, int64_t order, int64_t max_order);

std::pair<sets::Polytope, sets::Polytope> priv_polytope_series(const sets::Polytope &A,
                                                               int64_t order);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
