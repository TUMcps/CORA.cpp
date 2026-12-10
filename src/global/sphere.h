// sphere - points spread evenly on the unit sphere, and a zonotope around the unit ball
//
// unit_sphere_points gives the Fibonacci lattice. unit_ball_generators takes the upper half of the
// lattice of 2 count points as directions d_k, one of each pair of nearly opposite ones, and
// scales them so that the zonotope sum_k [-1, 1] d_k contains the unit ball: its facets have the
// normals d_i x d_j, at the distance sum_k |d_k . n_ij| / |n_ij| from the origin, and the
// generators are divided by the least of these distances (the inradius).
//
// Syntax:
//           std::vector<Point3> p = unit_sphere_points(count);
//           std::vector<Point3> g = unit_ball_generators(count);
//
// Inputs:
//           count - the number of points or generators
//
// Outputs:
//           p - the points of the Fibonacci lattice: equal areas, golden-angle steps in longitude
//           g - the generators of a zonotope that contains the unit ball and touches it
//
// See also: Ellipsoid::vertices, Capsule::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA places the points with eq_point_set (equal-area partitions), which needs
//                the EQSP toolbox

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

namespace cora {

/// The first `count` points of the Fibonacci lattice on the unit sphere.
inline std::vector<Point3> unit_sphere_points(int count) {
    const double golden = std::numbers::pi * (3.0 - std::sqrt(5.0));
    std::vector<Point3> points;
    points.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        // z runs from near 1 to near -1 in equal steps, which gives equal areas
        const double z = 1.0 - 2.0 * (i + 0.5) / count, ring = std::sqrt(1.0 - z * z);
        points.push_back({ring * std::cos(golden * i), ring * std::sin(golden * i), z});
    }
    return points;
}

/// The `count` generators of a zonotope that contains the unit ball: directions of the upper half
/// sphere, scaled by the inverse of the inradius of their zonotope.
inline std::vector<Point3> unit_ball_generators(int count) {
    std::vector<Point3> d = unit_sphere_points(2 * count);
    d.resize(static_cast<std::size_t>(count));
    // the least distance of a facet from the origin
    double inradius = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < d.size(); ++i) {
        for (std::size_t j = i + 1; j < d.size(); ++j) {
            const Point3 normal = cross(d[i], d[j]);
            const double length = norm(normal);
            if (length <= numerics::kParallel3d) {
                continue;
            }
            double distance = 0;
            for (const Point3 &k : d) {
                distance += std::abs(dot(k, normal)) / length;
            }
            inradius = std::min(inradius, distance);
        }
    }
    for (Point3 &k : d) {
        k = scale(k, 1 / inradius);
    }
    return d;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
