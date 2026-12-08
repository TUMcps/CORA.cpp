// operators - the operators that shift a polytope
//
// Syntax:
//           Polytope Pres = P - v;
//
// Inputs:
//           P - a polytope
//           v - a vector (..., n)
//
// Outputs:
//           Pres - the polytope shifted by -v, as minus

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// The polytope shifted by -v.
Polytope operator-(const Polytope &P, const Tensor &v) { return P.minus(v); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
