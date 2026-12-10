// vertices - the vertices of a polytope, exactly
//
// The vertices are the extreme points, found by the vertex form or by enumerating the rows, in any
// dimension. In the plane they come in counter-clockwise order around their mean. An unbounded
// set has no vertex list (Error::special_error); the empty set has none (p = 0). Not a batch.
//
// Syntax:
//           V = P.vertices();
//
// Inputs:
//           P - a bounded polytope of dimension n, not a batch
//
// Outputs:
//           V - the vertices (p, n), counter-clockwise in the plane
//
// See also: ContSet::vertices, Polytope::constraints, Polytope::is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@polytope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_vertex_tensor.h"
#include "cont_set/polytope/private/priv.h"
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

/// The points of the plane sorted counter-clockwise around their mean.
void aux_counter_clockwise(Rows &points) {
    Row mean(2, 0.0);
    for (const Row &p : points) {
        for (std::size_t i = 0; i < 2; ++i) {
            mean[i] += p[i] / double(points.size());
        }
    }
    std::sort(points.begin(), points.end(), [&](const Row &a, const Row &b) {
        return std::atan2(a[1] - mean[1], a[0] - mean[0]) <
               std::atan2(b[1] - mean[1], b[0] - mean[0]);
    });
}

/// The rows one after the other.
std::vector<double> aux_flat(const Rows &points) {
    std::vector<double> flat;
    for (const Row &p : points) {
        flat.insert(flat.end(), p.begin(), p.end());
    }
    return flat;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polytope::vertices_impl() const {
    // 1. the extreme points
    Rows points = aux_vertices(*this);
    // 2. in the plane counter-clockwise around their mean
    if (dim() == 2) {
        aux_counter_clockwise(points);
    }
    // 3. as rows (p, n) of the polytope's backend
    const Tensor &data = is_h_rep() ? A_ : V_;
    return priv_vertex_tensor({aux_flat(points)}, data.zeros_like({dim()}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
