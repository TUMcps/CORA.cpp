// priv_plane_hull - the convex hull of points of the plane as vertex rows
//
// Syntax:
//           Tensor V = priv_plane_hull(points, like);
//
// Inputs:
//           points - tensors of points (..., 2), one per row
//           like - a tensor of the set's backend
//
// Outputs:
//           V - the vertices (p, 2) of the hull of all points, counter-clockwise
//
// See also: planar_hull, ContSet::vertices

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the polygon around a curved planar set is the hull of the vertices of its pieces

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {

Tensor priv_plane_hull(const std::vector<Tensor> &points, const Tensor &like);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
