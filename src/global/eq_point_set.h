// eq_point_set - the center points of the regions of an equal-area partition of a sphere
//
// The recursive zonal equal-area partition of Leopardi splits the unit sphere S^dim in R^(dim + 1)
// into N regions of equal area and small diameter, one cap at each pole and collars between them,
// the collars recursively into regions. The points are the centers of the regions in Cartesian
// coordinates; the first is the north pole and the last the south pole. On S^1 they are the angles
// (i - 1/2) 2 pi / N.
//
// Syntax:
//           std::vector<std::vector<double>> P = eq_point_set(dim, N);
//
// Inputs:
//           dim - the dimension of the sphere, at least 1
//           N - the number of regions, at least 1
//
// Outputs:
//           P - the N points, each with dim + 1 coordinates and unit length
//
// See also: Ellipsoid::boundary
//
// References:
//    [1] P. Leopardi. "A partition of the unit sphere into regions of equal area and small
//        diameter", Electronic Transactions on Numerical Analysis 25, 2006, pp. 309-327.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Paul Leopardi
// CORA: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_point_set.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <vector>

namespace cora {

/// The centers of the N regions of the equal-area partition of S^dim, in Cartesian coordinates.
std::vector<std::vector<double>> eq_point_set(int dim, int N);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
