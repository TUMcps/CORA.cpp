// distance - the distance measure of points, an ellipsoid or a polytope to an ellipsoid
//
//                    d = (x - q)' Q^+ (x - q) - 1
//
// The measure is negative inside the ellipsoid and 0 on its boundary. In a direction in which Q is
// degenerate a deviation counts 1 / tol, the tolerance of the ellipsoid (a weight of the measure,
// no distance). For an ellipsoid or a
// polytope it is the least measure of their points (negative where they meet), for an ellipsoid S
// the least measure against S of the points of this ellipsoid (the points are taken from the
// full-dimensional one of the two). The distance to a hyperplane is the signed Euclidean distance
// (negative where they meet). The empty set has the distance 0 and the empty ellipsoid is
// Error::empty_set.
//
// Syntax:
//           d = E.distance(p);
//           d = E.distance(S);
//           d = E.distance(P);
//
// Inputs:
//           E - ellipsoid of dimension n, not empty
//           p - points (..., n), one per row
//           S - ellipsoid of dimension n, at least one of S and E full-dimensional
//           P - polytope of dimension n (a hyperplane if it has one equality and no inequality)
//
// Outputs:
//           d - the measure of each point (...); the distance of S or P
//
// See also: is_intersecting, ellipsoid_norm
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/distance.m
// CORA: contSet/@ellipsoid/private/priv_distancePoint.m
// CORA: contSet/@ellipsoid/private/priv_distanceHyperplane.m
// CORA: contSet/@ellipsoid/private/priv_distanceEllipsoid.m
// CORA: contSet/@ellipsoid/private/priv_distancePolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"
#include "sets/ellipsoid/private/priv.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::distance are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p, const Tensor &Q) {
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single ellipsoid, not a batch"));
    }
}

/// Raises if the inputs of Ellipsoid::distance of a set are wrong: a dimension mismatch, an empty
/// ellipsoid or a batch.
void aux_check_set(const Ellipsoid &self, int64_t n, const Tensor &Q) {
    if (!(n == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has dimension " + std::to_string(n) +
                                                 ", the ellipsoid " + std::to_string(self.dim()));
    }
    aux_check_inputs(self, self.q(), Q);
}

/// Whether the polytope is a hyperplane: one equality row and no inequality.
bool aux_is_hyperplane(const Polytope &P) { return P.representsa("hyperplane"); }

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::distance(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p, Q_);
    }

    // 1. in the basis of Q, the squared deviations weigh 1 / s_i, or 1 / tol where s_i counts as 0
    const std::array<Tensor, 3> usv = Q_.svd();
    // 2. singular values
    const Tensor &s = usv[1];
    // 3. those that count
    const Tensor kept =
        s.greater(s.zeros_like()).multiply(s.greater_equal(s.slice(0, 0, 1) * tol_));
    // 4. the weights
    const Tensor weight =
        Tensor::where(kept, s.ones_like().divide(Tensor::where(kept, s, s.ones_like())),
                      s.full_like(s.shape(), 1.0 / tol_));
    // 5. the shape of the measures: that of the points without their last axis
    const Shape batch(std::vector<int64_t>(p.shape().begin(), p.shape().end() - 1));
    // 6. the points (N, n) are rows; the kernel takes one point per column (n, N)
    const Tensor P = p.reshape({p.numel() / dim(), dim()}).matrix_transpose();
    // 7. the deviations in the basis
    const Tensor w = usv[0].matrix_transpose().matmul(P - q_.expand_dims(-1));
    // 8. the measures
    return (w.square().multiply(weight).sum(0, true) - 1.0).reshape(batch);
}

double Ellipsoid::distance(const Ellipsoid &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_set(*this, S.dim(), Q_);
        priv_check_unbatched(S);
    }

    // 1. the empty ellipsoid has distance 0 to everything (CORA)
    if (priv_is_empty(S)) {
        return 0.0;
    }
    // 2. the least measure of the points of this ellipsoid against S
    return priv_distance_ellipsoid(*this, S);
}

double Ellipsoid::distance(const Polytope &P) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_set(*this, P.dim(), Q_);
    }

    // 1. the empty polytope has distance 0
    if (P.representsa("emptySet")) {
        return 0.0;
    }
    // 2. a hyperplane has a signed distance, a polytope the least measure
    return aux_is_hyperplane(P)
               ? priv_distance_hyperplane(*this, P.Ae().reshape({dim()}), P.be().item())
               : priv_distance_polytope(*this, P);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
