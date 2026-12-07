// distance - the distance of a polytope to a polytope or points, as CORA's polytope.distance
//
// Inf if either set is empty, 0 if they meet (up to 1e-12). The distance of two polytopes is the
// distance of the origin to P + (-S), a polytope, by the least-distance program of
// hausdorff_distance (CORA solves a quadratic program in both sets' variables); of a point to the
// set the same program. A hyperplane is no special case (CORA divides by the squared norm of its
// normal, which is the distance only for a unit normal). Not a batch.
//
// Syntax:
//           d = P.distance(S);
//           Tensor d = P.distance(points);
//
// Inputs:
//           S - a polytope of the dimension of P
//           points - (..., n), one per row
//
// Outputs:
//           d - the distance, a number, or one per point (...)
//
// See also: Polytope::hausdorff_distance, Polytope::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@polytope/distance.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "global/blocks.h"
#include "global/format.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Raises if the call is refused: a batch.
void aux_check_inputs(const Polytope &P) {
    if ((P.is_h_rep() ? P.A() : P.V()).ndim() != 2) {
        CORA_FAIL(Error::not_supported,
                  std::string("distance: it supports a single polytope, not a batch"));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::distance are wrong.
void aux_check_inputs(const Polytope &self, const Polytope &S) {
    aux_check_inputs(self);
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "distance: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Polytope::distance are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &points) {
    aux_check_inputs(self);
    if (!(points.defined() && is_vector(points, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "distance: the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " +
                      shape_text(points.defined() ? points.shape() : Shape{}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Polytope::distance(const Polytope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. an empty set is infinitely far
    if (priv_polytope_is_empty(*this) || priv_polytope_is_empty(S)) {
        return kInf;
    }
    // 2. intersecting sets
    if (is_intersecting(S, "exact", numerics::kPolytopeDistance)) {
        return 0.0;
    }
    // 3. the origin against {x - y | x in P, y in S}
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 4. the difference set
    const Polytope difference = plus(S.linear_map(identity_block(like, dim()) * -1.0));
    // 5. its distance to the origin
    return priv_distance_to_polytope(priv_host_h(difference.constraints()),
                                     Row(std::size_t(dim()), 0.0));
}

Tensor Polytope::distance(const Tensor &points) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, points);
    }

    // 1. zero for a point in the set, else the least-distance program; none for the empty set
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 2. batch shape
    const std::vector<int64_t> batch(points.shape().begin(), points.shape().end() - 1);
    // 3. the distances
    Row distances;
    // 4. emptiness
    const bool empty = priv_polytope_is_empty(*this);
    // 5. the halfspaces
    const HostH H = empty ? HostH{} : priv_host_h(constraints());
    // 6. one distance per point
    for (const Row &y : priv_host_points(points.reshape({points.numel() / dim(), dim()}))) {
        // a point in the set has distance 0
        const Tensor point = priv_vector_tensor(like, y);
        distances.push_back(empty ? kInf
                            : contains(point, "exact", numerics::kPolytopeDistance)
                                ? 0.0
                                : priv_distance_to_polytope(H, y));
    }
    // 7. the distances
    return Tensor::like(like, distances, batch);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
