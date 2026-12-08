// priv_polygon - the polygon of already checked pieces
//
// Syntax:
//           res = priv_polygon(pieces, like);
//
// Inputs:
//           pieces - the convex pieces, taken as given
//           like - a tensor (0, 2) that the dtype and device of the new tensors are taken from
//
// Outputs:
//           res - the polygon of the pieces
//
// See also: polygon

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Polygon, split from polygon.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polygon priv_polygon(std::vector<Polytope> pieces, const Tensor &like) {
    // 1. the polygon of the pieces, unchecked
    return Polygon(Polygon::Unchecked{}, std::move(pieces), like);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
