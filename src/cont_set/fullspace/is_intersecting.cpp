// is_intersecting - whether the whole space meets a set
//
// It meets every set that is not empty (an EmptySet or an empty interval); a point p is the
// interval [p, p]. The tolerance is checked and changes nothing. Raises Error::dimension_mismatch
// if the dimensions differ and Error::not_supported in R^0.
//
// Syntax:
//           b = F.is_intersecting(S);
//           b = F.is_intersecting(S, tol);
//           b = F.is_intersecting(S, method);
//           b = F.is_intersecting(S, method, tol);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set of dimension n
//           method - how the test is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the whole space has one algorithm
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - false if S is empty, else true
//
// See also: contains, Interval::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include "cont_set/fullspace/private/priv_represents_empty.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::is_intersecting are wrong.
void aux_check_inputs(int64_t n, const ContSet &S, const Tol &tol) {
    if (!(n > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("is_intersecting: the intersection check of R^0 is not supported"));
    }
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "is_intersecting: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
    check_tol(tol, "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Fullspace::is_intersecting(const ContSet &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n_, S, tol);
    }

    // 1. meets every nonempty set
    return !priv_represents_empty(S);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
