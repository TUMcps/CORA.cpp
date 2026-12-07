// dim - the dimension of a polytope, as CORA's polytope.dim
//
// Syntax:
//           int64_t n = P.dim();
//
// Inputs:
//           -
//
// Outputs:
//           n - the columns of the rows A, or the rows of the vertices V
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

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

int64_t Polytope::dim_impl() const { return is_h_rep() ? A_.shape().back() : V_.shape().back(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
