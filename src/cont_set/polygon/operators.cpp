// operators - the operators of Polygon
//
// See also: polygon

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"

#include <cmath>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

/// M * pgon, the image under the matrix M (2, 2).
Set operator*(const Tensor &M, const Polygon &P) { return P.linear_map(M); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
