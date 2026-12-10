// priv_union_outline - the outer outline of the union of convex pieces of the plane
//
// Syntax:
//           Tensor V = priv_union_outline(pieces, like);
//
// Inputs:
//           pieces - the vertices (..., 2) of convex pieces, one per tensor, NaN rows skipped
//           like - a tensor (batch..., n) of the set's backend
//
// Outputs:
//           V - the outline (p, 2), counter-clockwise; several regions separated by a NaN row
//
// See also: priv_union_outline.cpp, plotting::union_polygons, ContSet::vertices

// Authors:       Claude Opus 5.5
// Written:       10-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA unites the polygons of the pieces with MATLAB's polyshape

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {

Tensor priv_union_outline(const std::vector<Tensor> &pieces, const Tensor &like);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
