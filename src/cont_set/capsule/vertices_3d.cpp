// vertices_3d - points on the surface of a capsule of dimension 3, for plots
//
// The points are those of two spheres, 200 Fibonacci points each, around c + g and c - g. Their
// convex hull is the capsule up to the spacing.
//
// Syntax:
//           V = C.vertices_3d();
//
// Inputs:
//           C - a capsule of dimension 3
//
// Outputs:
//           V - the points, one list per nonempty member
//
// See also: vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/cont_set.h"
#include "global/sphere.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Capsule::vertices_3d_impl() const {
    // 1. center, generator and radius of every member as plain numbers
    const std::vector<double> cs = cc().data(), gs = gc().data(), rs = r_.data();
    // 2. which members are empty
    const std::vector<uint8_t> empty = empty_.flags(r_.shape());
    // 3. points of a unit sphere
    const std::vector<Point3> sphere = unit_sphere_points(200);
    // 4. point sets
    std::vector<std::vector<Point3>> out;
    // 5. a sphere around each end of the axis, for each nonempty member
    for (std::size_t b = 0; b < rs.size(); ++b) {
        if (empty[b]) {
            continue;
        }
        std::vector<Point3> points;
        for (const double sign : {1.0, -1.0}) {
            for (const Point3 &u : sphere) {
                points.push_back({cs[3 * b] + sign * gs[3 * b] + rs[b] * u[0],
                                  cs[3 * b + 1] + sign * gs[3 * b + 1] + rs[b] * u[1],
                                  cs[3 * b + 2] + sign * gs[3 * b + 2] + rs[b] * u[2]});
            }
        }
        out.push_back(points);
    }
    // 6. point sets
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
