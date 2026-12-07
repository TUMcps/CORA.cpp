// priv_polygon - the priv_polygon of Polygon
//
// Syntax:
//           res = priv_polygon(pieces, like);
//
// Inputs:
//           pieces - a std::vector<Polytope>
//           like - a Tensor
//
// Outputs:
//           res - a Polygon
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
    return Polygon(Polygon::Unchecked{}, std::move(pieces), like);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
