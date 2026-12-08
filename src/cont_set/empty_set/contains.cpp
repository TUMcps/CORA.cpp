// contains - whether the empty set contains a set or points
//
// The empty set contains a set exactly if that set is empty, and it contains no point: the flag of
// every point is 0, and there is no flag for N = 0. The tolerance is checked and changes nothing.
// Raises Error::dimension_mismatch if the dimension of S, or the last dimension of p, is not n.
//
// Syntax:
//           b = E.contains(S);
//           b = E.contains(S, tol);
//           b = E.contains(S, method);
//           b = E.contains(S, method, tol);
//           mask = E.contains(p);
//           mask = E.contains(p, tol);
//           mask = E.contains(p, method);
//           mask = E.contains(p, method, tol);
//
// Inputs:
//           E - the empty set of dimension n
//           S - a set of dimension n
//           p - points (..., N, n), or one point (n)
//           method - how containment is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the empty set has one algorithm
//           tol - nonnegative; checked, changes nothing; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           b - whether S is empty
//           mask - one flag per point (..., N), or one flag (...) for a point (n): all 0
//
// See also: isequal, Interval::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/empty_set/private/priv_is_empty_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/mask.h"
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
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::contains are wrong.
void aux_check_inputs(const ContSet &S, int64_t n, const Tol &tol_arg) {
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
    check_tol(tol_arg, S.center().dtype(), "contains");
}

/// Raises if the inputs of EmptySet::contains are wrong.
void aux_check_inputs(const Tensor &p, int64_t n, const Tol &tol_arg) {
    if (!(is_vector(p, n))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "contains: the points must be (..., " + std::to_string(n) +
                      "), one per row, got the shape " + shape_text(p.shape()));
    }
    check_tol(tol_arg, p.dtype(), "contains");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool EmptySet::contains(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_, tol_arg);
    }

    // 1. only the empty set
    return priv_is_empty_set(S);
}

Mask EmptySet::contains(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, n_, tol_arg);
    }

    // 1. the shape of the flags: that of the points
    Shape batch = p.shape();
    // 2. without the entries of a point
    batch.pop_back();
    // 3. no point is in the empty set
    return Mask(p.full_like(batch, 0.0));
}

Mask EmptySet::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
