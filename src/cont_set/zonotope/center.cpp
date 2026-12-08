// center - the center of a zonotope
//
// Syntax:
//           c = Z.center();
//
// Inputs:
//           Z - a zonotope
//
// Outputs:
//           c - the point the zonotope is built around (batch..., n); a matrix zonotope has
//             (batch..., r, c)
//
// See also: generators, ContSet::center

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@zonotope/center.m
// CORA: matrixSet/@matZonotope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// the generic center is a column, as every other set's
Tensor Zonotope::center_impl() const { return c_; }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
