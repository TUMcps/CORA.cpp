// contains - whether the empty set contains a set, as CORA's emptySet.contains_
//
// Syntax:
//           bool b = E.contains(S);
//           bool b = E.contains(S, tol);
//           bool b = E.contains(S, method);
//           bool b = E.contains(S, method, tol);
//           bool b = E.contains(p);
//           bool b = E.contains(p, tol);
//           bool b = E.contains(p, method);
//           bool b = E.contains(p, method, tol);
//
// Inputs:
//           S - a set of the dimension of E
//           p - points (..., n), one per row
//           tol - nonnegative; CORA passes it on to the emptiness test; default: the repository one
//           method - a string
//
// Outputs:
//           b - true if S is empty, and for points if there are none (no columns)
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
#include "cora/global/error.h"
#include "cora/global/settings.h"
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

bool EmptySet::contains(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, n_, tol_arg);
    }

    // 1. only no point at all, (..., 0, n), is in the empty set
    return p.numel() == 0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
