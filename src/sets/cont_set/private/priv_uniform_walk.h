// priv_uniform_walk - uniformly distributed points of a bounded convex set by a random walk
//
// A walk knows the set by one function: the way from a point along a direction to the boundary, and
// the normal there. The walks are in priv_uniform_walk.cpp.
//
// Syntax:
//           std::vector<double> points = priv_uniform_walk(body, type, N, rng);
//
// Inputs:
//           body - the set: a start point, a basis of its directions, its size and its boundary
//           type - "uniform:hitAndRun", "uniform:ballWalk" or "uniform:billiardWalk"
//           N - the number of points
//           rng - the random generator
//
// Outputs:
//           points - the points, row after row (N * n)
//
// See also: Polytope::rand_point, ConZonotope::rand_point

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the walks that CORA writes once per class (randPoint_.m)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

/// What a ray meets on its way out of a set.
struct BoundaryHit {
    /// The way to the boundary, in lengths of the direction; NaN or infinite if there is none.
    double step;
    /// A normal of the boundary there (n), of any length and sign.
    std::vector<double> normal;
};

/// A bounded convex set as a walk sees it.
struct WalkBody {
    /// A point of the set (n).
    std::vector<double> start;
    /// Orthonormal vectors (n each) that span the directions of the set.
    std::vector<std::vector<double>> basis;
    /// The half width of the set along each of them.
    std::vector<double> half_widths;
    /// The boundary from the point x along d.
    std::function<BoundaryHit(const std::vector<double> &x, const std::vector<double> &d)> boundary;
};

/// N points of the walk of that type, row after row.
std::vector<double> priv_uniform_walk(const WalkBody &body, const std::string &type, int64_t N,
                                      Rng &rng);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
