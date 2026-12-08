// dim - the dimension of a polytope
//
// The dimension is the number of columns of the rows A, or of the vertices V.
//
// Syntax:
//           n = P.dim();
//
// Inputs:
//           P - polytope
//
// Outputs:
//           n - the dimension of the space
//
// See also: ContSet::dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

int64_t Polytope::dim_impl() const { return is_h_rep() ? A_.shape().back() : V_.shape().back(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
