// vertices - the vertices of the whole space
//
// The corners of the interval (-Inf, Inf)^n. R^0 has no interval (Error::out_of_domain).
//
// Syntax:
//           V = F.vertices();
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           V - the 2^n corners (2^n, n), each coordinate +-Inf
//
// See also: ContSet::vertices, Interval::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Fullspace::vertices_impl() const {
    // 1. the corners of the interval
    return interval_impl().vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
