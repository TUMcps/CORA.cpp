// vertices - the vertices of a polytope, exactly
//
// The vertices are the extreme points, found by the vertex form or by enumerating the rows, in any
// dimension. In the plane they come in counter-clockwise order around their mean. An unbounded
// set has no vertex list (Error::special_error); the empty set has none (p = 0). Not a batch. While
// the programs are checked (linprog_checked), the vertices of halfspaces are proved to hold every
// row up to rounding (priv_points_hold), and only points in the hull of the others are dropped.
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
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@polytope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/cont_set/private/priv_vertex_tensor.h"
#include "sets/polytope/private/priv.h"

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
        CORA_FAIL(Error::not_supported, "it supports a single polytope, not a batch");
    }
    if (!priv_polytope_solver_bounded(P)) {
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
    // 1. the data in a range where no point is lost
    priv_check_range({A_, b_, Ae_, be_, V_});
    // 2. the extreme points
    Rows points = aux_vertices(*this);
    // 3. checked: points of the set, a vertex form's are among the given ones
    priv_require_proved([&] {
        return is_v_rep() || priv_points_hold(priv_host_h(constraints()), points, kPointsProved);
    });
    // 4. in the plane counter-clockwise around their mean
    if (dim() == 2) {
        aux_counter_clockwise(points);
    }
    // 5. as rows (p, n) of the polytope's backend
    const Tensor &data = is_h_rep() ? A_ : V_;
    return priv_vertex_tensor({aux_flat(points)}, data.zeros_like({dim()}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
