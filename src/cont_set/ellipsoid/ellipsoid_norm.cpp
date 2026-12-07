// ellipsoid_norm - the norm whose unit ball is an ellipsoid
//
//                    |p|_E = sqrt(|p' Q^+ p|)
//
// For a full-rank Q the norm is computed from Q \ p. Otherwise it is computed from the singular
// value decomposition Q = U S V', with singular values and entries of U' p below 1e-10 set to zero,
// so that a direction outside the range of Q has norm Inf. The empty ellipsoid is Error::empty_set.
//
// Syntax:
//           res = E.ellipsoid_norm(p);
//
// Inputs:
//           E - ellipsoid of dimension n
//           p - vectors (..., n), the batch of E broadcast
//
// Outputs:
//           res - the norm of each vector (...)
//
// See also: generators, contains
//
// References:
//    [1] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@ellipsoid/ellipsoidNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::ellipsoid_norm are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p) {
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("ellipsoid_norm: the ellipsoid is empty"));
    }
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::wrong_value, "ellipsoid_norm: p must be a vector (..., " +
                                          std::to_string(self.dim()) + "), got the shape " +
                                          (p.defined() ? shape_text(p.shape()) : "()"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// the rows are the columns of the kernel, the result its 1 x 1 matrices
Tensor Ellipsoid::ellipsoid_norm(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the norm
    return priv_ellipsoid_norm(*this, p.expand_dims(-1)).squeeze(-1).squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
