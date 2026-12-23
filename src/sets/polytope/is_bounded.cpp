// is_bounded - whether a polytope is bounded
//
// A vertex polytope is bounded unless it has an infinite vertex in one dimension. A halfspace set
// is bounded if it is empty or its support function is finite along the axes and along the diagonal
// -1 (the n + 1 directions of a simplex); a coordinate that no row restricts is free. Not a batch
// for halfspaces.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = P.is_bounded();
//
// Inputs:
//           P - polytope of dimension n
//
// Outputs:
//           res - whether the set is bounded; the empty set is
//
// See also: Polytope::is_full_dim, Polytope::representsa

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Polytope::is_bounded_impl() const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    // 2. bounded by its vertices or programs
    return priv_polytope_is_bounded(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
