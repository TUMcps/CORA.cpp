// norm - an upper bound of the 2-norm of the points of an ellipsoid
//
// For an ellipsoid around the origin the largest norm is the root of the largest eigenvalue of Q;
// the empty ellipsoid has -Inf. Other norms are Error::no_exact_alg and a center other than 0 is
// Error::not_supported.
//
// Syntax:
//           val = E.norm();
//
// Inputs:
//           E - ellipsoid of dimension n
//
// Outputs:
//           val - the largest 2-norm (batch...)
//
// See also: radius, ContSet::norm

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/norm_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <limits>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::norm_impl(Tensor::Norm type, const std::string &) const {
    // 1. only the 2-norm
    if (type != Tensor::Norm::two) {
        CORA_FAIL(Error::no_exact_alg, "norm: the ellipsoid has only the Euclidean norm");
    }
    // 2. empty
    if (priv_is_empty(*this)) {
        return q_.full_like(Shape{}, -std::numeric_limits<double>::infinity());
    }
    // 3. not a point
    if (q_.abs().max().item() != 0.0) {
        CORA_FAIL(Error::not_supported, "norm: not yet implemented for a nonzero center");
    }
    // 4. the eigenvalues ascend, so the last is the largest
    return Q_.eigh().first.max(static_cast<int>(Q_.ndim()) - 2).squeeze(-1).sqrt();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
