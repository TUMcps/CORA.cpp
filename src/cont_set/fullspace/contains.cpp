// contains - whether the whole space contains a set, as CORA's fullspace.contains_
//
// Syntax:
//           bool b = F.contains(S);
//           bool b = F.contains(S, tol);
//           bool b = F.contains(S, method);
//           bool b = F.contains(S, method, tol);
//
// Inputs:
//           S - a set of the dimension of F (points p: the interval [p, p])
//           tol - checked and otherwise unused; default: the repository tolerance
//           method - a string
//
// Outputs:
//           b - true; Error::not_supported in R^0, as CORA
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
