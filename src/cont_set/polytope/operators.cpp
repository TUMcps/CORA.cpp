// operators - the operators of Polytope
//
// See also: polytope

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// Operators, as CORA writes them: M * P maps, P + S sums, P - v shifts.
Polytope operator-(const Polytope &P, const Tensor &v) { return P.minus(v); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
