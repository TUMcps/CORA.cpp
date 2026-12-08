// intersect - the intersection of an ellipsoid with a point or an ellipsoid
//
// The ellipsoids are single, not batched. A point is contained up to the machine epsilon. The
// intersection with an ellipsoid that is a point is that point or empty, the same for either
// operand; the empty ellipsoid is the result when one operand is empty. The intersection of two
// ellipsoids that are no points needs a semidefinite program (the outer and the inner
// approximation) and is Error::not_supported.
//
// Syntax:
//           R = E.intersect(p);
//           R = E.intersect(S);
//           R = E.intersect(S, method);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           p - point (n)
//           S - ellipsoid of dimension n
//           method - which approximation of two proper ellipsoids is asked for (optional):
//             "outer" (default)   Error::not_supported
//             "inner"             Error::not_supported
//
// Outputs:
//           R - the point as an ellipsoid (Q = 0) if the ellipsoid contains it, else the empty
//             ellipsoid
//
// See also: contains, Zonotope::intersect
//
// References:
//    [1] A. Kurzhanski et al. "Ellipsoidal Toolbox manual", EECS Technical Report
//        UCB/EECS-2006-46, 2006.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point p as the result of an intersection that holds it: Q = 0 around p.
Ellipsoid aux_point(const Ellipsoid &like, const Tensor &p) {
    const int64_t n = like.dim();
    return {p, like.Q().zeros_like({n, n})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::intersect are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p) {
    if (!(p.defined() && is_vector(p, self.dim()) && p.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "intersect: the point must be a vector (" + std::to_string(self.dim()) + ")");
    }
    priv_check_unbatched(self, "intersect");
}

/// Raises if the inputs of Ellipsoid::intersect are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const std::string &method) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the ellipsoids differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "intersect: the method must be 'outer' or 'inner', got '" + method + "'");
    }
    priv_check_unbatched(self, "intersect");
    priv_check_unbatched(S, "intersect");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::intersect(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the machine epsilon is the tolerance of this test
    if (contains(p, "exact", machine_eps(Q_.dtype())).all()) {
        return aux_point(*this, p);
    }
    // 2. empty
    return empty(dim());
}

Ellipsoid Ellipsoid::intersect(const Ellipsoid &S, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, method);
    }

    // 1. an empty operand
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return empty(dim());
    }
    // 2. eps
    const double eps = machine_eps(Q_.dtype());
    // 3. a point intersects an ellipsoid in itself or in nothing
    if (priv_is_point(*this)) {
        return S.contains(q_, "exact", eps).all() ? aux_point(*this, q_) : empty(dim());
    }
    // 4. a point
    if (priv_is_point(S)) {
        return contains(S.q(), "exact", eps).all() ? aux_point(S, S.q()) : empty(dim());
    }
    // 5. the other cases need a solver
    CORA_FAIL(Error::not_supported,
              "intersect: two ellipsoids that are no points are intersected by SDP solvers, which "
              "are not available");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
