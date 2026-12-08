// is_intersecting - whether the empty set meets a set
//
// It meets none: the empty set has no point in common with any set. Raises
// Error::dimension_mismatch if the dimensions differ.
//
// Syntax:
//           b = E.is_intersecting(S);
//           b = E.is_intersecting(S, tol);
//           b = E.is_intersecting(S, method);
//           b = E.is_intersecting(S, method, tol);
//
// Inputs:
//           E - the empty set of dimension n
//           S - a set of dimension n
//           method - how the test is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the empty set has one algorithm
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - false
//
// See also: intersect, Interval::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::is_intersecting are wrong.
void aux_check_inputs(const ContSet &S, int64_t n, const Tol &tol_arg) {
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "is_intersecting: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
    check_tol(tol_arg, S.center().dtype(), "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool EmptySet::is_intersecting(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_, tol_arg);
    }

    // 1. meets nothing
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
