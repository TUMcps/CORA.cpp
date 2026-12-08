// contains - whether the whole space contains a set
//
// Every set of the dimension n lies in R^n; a point p is the interval [p, p]. The tolerance is
// checked and changes nothing. Raises Error::dimension_mismatch if the dimensions differ and
// Error::not_supported in R^0.
//
// Syntax:
//           b = F.contains(S);
//           b = F.contains(S, tol);
//           b = F.contains(S, method);
//           b = F.contains(S, method, tol);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set of dimension n
//           method - how containment is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the whole space has one algorithm
//           tol - nonnegative; checked, changes nothing; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           b - true
//
// See also: Interval::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::contains are wrong.
void aux_check_inputs(const Tol &tol, const ContSet &S, int64_t n) {
    check_tol(tol, "contains");
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!(n > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("contains: the containment check for R^0 is not supported"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Fullspace::contains(const ContSet &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, S, n_);
    }

    // 1. contains everything
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
