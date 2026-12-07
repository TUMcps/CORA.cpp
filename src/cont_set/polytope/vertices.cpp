// vertices - the vertices of a polytope in the plane and in space
//
// The vertices are the extreme points, found by the vertex form or by enumerating the rows. In the
// plane they come in counter-clockwise order around their mean, in space in no order. An unbounded
// set has no vertex list (Error::special_error); the empty set has none. Not a batch.
//
// Syntax:
//           V = P.vertices();
//           V = P.vertices_3d();
//
// Inputs:
//           P - bounded polytope of dimension 2 or 3, not a batch
//
// Outputs:
//           V - the corners of the plane figure, or the points of the solid
//
// See also: Polytope::constraints, Polytope::is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@polytope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The vertices of the bounded polytope as rows; refuses a batch and an unbounded set.
Rows aux_vertices(const Polytope &P) {
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    if (like.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "vertices: it supports a single polytope, not a batch");
    }
    if (!priv_polytope_is_bounded(P)) {
        CORA_FAIL(Error::special_error, "The vertices of an unbounded polytope are not defined.");
    }
    return priv_polytope_vertices(P);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Polytope::vertices_impl() const {
    // 1. the vertices
    Rows points = aux_vertices(*this);
    // 2. none
    if (points.empty()) {
        return {};
    }
    // 3. counter-clockwise around the mean
    Row mean(2, 0.0);
    // 4. the mean
    for (const Row &p : points) {
        for (std::size_t i = 0; i < 2; ++i) {
            mean[i] += p[i] / double(points.size());
        }
    }
    // 5. sorted
    std::sort(points.begin(), points.end(), [&](const Row &a, const Row &b) {
        return std::atan2(a[1] - mean[1], a[0] - mean[0]) <
               std::atan2(b[1] - mean[1], b[0] - mean[0]);
    });
    // 6. the polygon
    Outline polygon;
    // 7. its outline
    for (const Row &p : points) {
        polygon.push_back({p[0], p[1]});
    }
    // 8. the polygon
    return {polygon};
}

std::vector<std::vector<Point3>> Polytope::vertices_3d_impl() const {
    // 1. the vertices
    const Rows points = aux_vertices(*this);
    // 2. none
    if (points.empty()) {
        return {};
    }
    // 3. the solid
    std::vector<Point3> solid;
    // 4. its points
    for (const Row &p : points) {
        solid.push_back({p[0], p[1], p[2]});
    }
    // 5. the solid
    return {solid};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
