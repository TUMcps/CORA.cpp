// is_intersecting - whether a set meets the empty set, as CORA's emptySet.isIntersecting_
//
// Syntax:
//           bool b = E.is_intersecting(S);
//           bool b = E.is_intersecting(S, tol);
//           bool b = E.is_intersecting(S, method);
//           bool b = E.is_intersecting(S, method, tol);
//
// Inputs:
//           S - a set of the dimension of E
//           tol - nonnegative, default: the repository tolerance; relaxes nothing here
//           method - a string
//
// Outputs:
//           b - false: the empty set has no point in common with any set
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
