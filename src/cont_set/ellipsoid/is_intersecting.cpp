// is_intersecting - whether an ellipsoid meets points or an ellipsoid
//
// For points the answer is whether each lies in the ellipsoid (contains). For an ellipsoid an empty
// one meets nothing, and if one is a point (up to tol) the other must contain it. Two proper
// ellipsoids need the distance of ellipsoids, which needs a solver: Error::not_supported. Not a
// batch.
//
// Syntax:
//           mask = E.is_intersecting(p);
//           mask = E.is_intersecting(p, tol);
//           mask = E.is_intersecting(p, method);
//           mask = E.is_intersecting(p, method, tol);
//           res = E.is_intersecting(S);
//           res = E.is_intersecting(S, tol);
//           res = E.is_intersecting(S, method);
//           res = E.is_intersecting(S, method, tol);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           p - points (..., n), one per row
//           S - ellipsoid of dimension n
//           method - how the sets are compared:
//             "exact" (default)   decided as described
//             "approx"            the same as "exact": the ellipsoid has one algorithm
//           tol - what counts as a point; default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           mask - for each point (...), whether it lies in E
//           res - whether E and S meet
//
// See also: contains, distance

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@ellipsoid/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/mask.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_intersecting are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Tensor &p) {
    check_tol(tol_arg, Q.dtype(), "is_intersecting");
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "is_intersecting: the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_intersecting are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const Tol &tol_arg,
                      const Tensor &Q) {
    if (!(Q.ndim() == 2 && S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("is_intersecting: it supports single ellipsoids, not a batch"));
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "is_intersecting: the ellipsoids differ in dimension, " +
                      std::to_string(self.dim()) + " and " + std::to_string(S.dim()));
    }
    check_tol(tol_arg, Q.dtype(), "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Ellipsoid::is_intersecting(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, Q_.dtype());

    // 2. a point meets the ellipsoid if it lies in it
    return contains(p, "exact", tol);
}

bool Ellipsoid::is_intersecting(const Ellipsoid &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, tol_arg, Q_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, Q_.dtype());
    // 2. empty: no
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return false;
    }

    // 3. a point meets the other ellipsoid if the other contains it
    const auto is_point = [&](const Ellipsoid &E) {
        return within_tol(E.Q_, E.Q_.zeros_like(), tol).min().item() != 0.0;
    };
    // 4. a point of this
    if (is_point(*this)) {
        return S.contains(q_, "exact", tol).all();
    }
    // 5. a point of the other
    if (is_point(S)) {
        return contains(S.q_, "exact", tol).all();
    }
    // 6. not supported
    CORA_FAIL(Error::not_supported,
              "is_intersecting: the distance of two ellipsoids needs a solver");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
