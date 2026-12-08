// mink_diff - the Minkowski difference of an ellipsoid and a vector or an ellipsoid
//
//                    E - S2 = {x | x + S2 in E}
//
// A vector shifts the center by -v. For an ellipsoid S2 two points give a point, a point minuend
// with a proper S2 the empty set, a point S2 a shift, a smaller minuend the empty set, and equal
// shape matrices a point. The general case runs over the directions of an equal-area partition,
// which is not available: Error::not_supported. An empty S2 gives the whole space.
//
// Syntax:
//           Eres = E.mink_diff(v);
//           Eres = E.mink_diff(S2);
//
// Inputs:
//           E - ellipsoid of dimension n
//           v - vector (..., n)
//           S2 - ellipsoid of dimension n
//
// Outputs:
//           Eres - the difference as an ellipsoid
//
// See also: plus, is_bigger
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::mink_diff are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &v) {
    if (!(v.defined() && is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "mink_diff: the vector must be (..., " +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 (v.defined() ? shape_text(v.shape()) : "()"));
    }
}

/// The difference of two ellipsoids of equal shape (the point of S1 at the center difference);
/// another shape needs directions of the equal-area partition of the sphere.
Ellipsoid aux_equal_shapes(const Ellipsoid &S1, const Ellipsoid &S2) {
    const double tol = std::min(S1.tol(), S2.tol());
    if (within_tol(S1.Q(), S2.Q(), tol).min().item() != 0.0) {
        return {S1.q() - S2.q(), S1.Q().zeros_like(), S1.tol()};
    }
    CORA_FAIL(Error::not_supported,
              "mink_diff: the difference of two ellipsoids needs directions of the equal-area "
              "partition of the sphere (eq_point_set)");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::mink_diff(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. empty
    if (priv_is_empty(*this)) {
        return *this;
    }
    // 2. shifted
    return {q_ - v, Q_, tol_};
}

Ellipsoid Ellipsoid::mink_diff(const Ellipsoid &S2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, S2, "mink_diff");
    }

    // 1. ranks
    const int64_t rank1 = static_cast<int64_t>(priv_rank(Q_, tol_).item()),
                  rank2 = static_cast<int64_t>(priv_rank(S2.Q_, S2.tol_).item());
    // 2. points: the difference of the centers, or nothing fits a proper S2 into a point
    if (rank1 == 0 && rank2 == 0) {
        return {q_ - S2.q_, Q_.zeros_like(), tol_};
    }
    // 3. a point minus
    if (rank1 == 0) {
        return Ellipsoid::empty(dim());
    }
    // 4. minus a point
    if (rank2 == 0) {
        return {q_ - S2.q_, Q_, tol_};
    }
    // 5. not bigger: empty
    if (!is_bigger(S2)) {
        return Ellipsoid::empty(dim());
    }
    // 6. equal shapes
    return aux_equal_shapes(*this, S2);
}

Set Ellipsoid::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &type) const {
    // 1. the method
    const std::string method = type.value_or("outer");
    // 2. only outer and inner
    if (method != "outer" && method != "inner") {
        CORA_FAIL(Error::wrong_value,
                  "mink_diff: the type must be 'outer' or 'inner', got '" + method + "'");
    }
    // 3. only ellipsoids
    if (S2.class_id() != ClassId::ellipsoid) {
        CORA_FAIL(Error::noops,
                  "mink_diff is not implemented for Ellipsoid and " + S2.class_name());
    }
    // 4. the other ellipsoid
    const Ellipsoid &E2 = static_cast<const Ellipsoid &>(S2);
    // 5. subtracting the empty set leaves everything
    if (priv_is_empty(E2)) {
        return Fullspace(dim());
    }
    // 6. the difference
    return mink_diff(E2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
