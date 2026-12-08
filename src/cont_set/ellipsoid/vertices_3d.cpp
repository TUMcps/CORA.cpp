// vertices_3d - points on the surface of a three-dimensional ellipsoid, for plots
//
// The image of 200 Fibonacci points of the unit sphere under q + G; their convex hull is the
// ellipsoid up to the spacing. CORA plots an enclosing zonotope of 100 generators.
//
// Syntax:
//           V = E.vertices_3d();
//
// Inputs:
//           -
//
// Outputs:
//           V - the points, one list per batch member
//
// See also: vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/sphere.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The solid of the ellipsoid number b: the unit sphere mapped by its generators g (3 x 3) and
/// center.
std::vector<Point3> aux_solid(const std::vector<double> &qs, const double *g, std::size_t b,
                              const std::vector<Point3> &sphere) {
    std::vector<Point3> points;
    for (const Point3 &u : sphere) {
        Point3 p = {qs[3 * b], qs[3 * b + 1], qs[3 * b + 2]};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                p[static_cast<std::size_t>(i)] += g[3 * i + j] * u[static_cast<std::size_t>(j)];
            }
        }
        points.push_back(p);
    }
    return points;
}

/// The solids of all members, centers qs and generators Gs (3 x 3 each).
std::vector<std::vector<Point3>> aux_solids(const std::vector<double> &qs,
                                            const std::vector<double> &Gs,
                                            const std::vector<Point3> &sphere) {
    std::vector<std::vector<Point3>> out;
    out.reserve(qs.size() / 3);
    for (std::size_t b = 0; b < qs.size() / 3; ++b) {
        out.push_back(aux_solid(qs, &Gs[9 * b], b, sphere));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Ellipsoid::vertices_3d_impl() const {
    // 1. empty: refused
    if (priv_is_empty(*this)) {
        CORA_FAIL(Error::empty_set, "vertices_3d: the ellipsoid is empty");
    }
    // 2. the generators
    const Tensor G = priv_generator_columns(Q_).matmul(Q_.svd()[0].matrix_transpose());
    // 3. centers and generators
    const std::vector<double> qs = q_.data(), Gs = G.data();
    // 4. the sphere
    const std::vector<Point3> sphere = unit_sphere_points(200);
    // 5. one solid per member
    return aux_solids(qs, Gs, sphere);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
