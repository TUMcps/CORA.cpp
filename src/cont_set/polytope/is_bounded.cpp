// is_bounded - whether a polytope is bounded
//
// A vertex polytope is bounded unless it has an infinite vertex in one dimension. A halfspace set
// is bounded if it is empty or its support function is finite along the axes and along the diagonal
// -1 (the n + 1 directions of a simplex); a coordinate that no row restricts is free. Not a batch
// for halfspaces.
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

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Polytope::is_bounded_impl() const { return priv_polytope_is_bounded(*this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
