// distance - the distance measure of points to an ellipsoid
//
//                    d = (x - q)' Q^+ (x - q) - 1
//
// The measure is negative inside the ellipsoid and 0 on its boundary. In a direction in which Q is
// degenerate a deviation counts 1 / tol, the tolerance of the ellipsoid. The distance to an
// ellipsoid or a polytope needs a solver and is Error::not_supported. The empty ellipsoid is
// Error::empty_set.
//
// Syntax:
//           d = E.distance(p);
//
// Inputs:
//           E - ellipsoid of dimension n
//           p - points (..., n), one per row
//
// Outputs:
//           d - the measure of each point (...)
//
// See also: is_intersecting, ellipsoid_norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/distance.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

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
        CORA_FAIL(Error::dimension_mismatch, "distance: the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("distance: the ellipsoid is empty"));
    }
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("distance: it supports a single ellipsoid, not a batch"));
    }
}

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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
