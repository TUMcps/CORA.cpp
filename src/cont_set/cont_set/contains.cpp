// contains - whether a set contains another one, as CORA's contSet.contains
//
// Syntax:
//           res = contains(S1, S2);
//           res = contains(S1, S2, tol);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - how far outside S2 may lie; default: the repository tolerance
//
// Outputs:
//           res - true if S2 is a subset of S1 + tol * B_inf (B_inf the unit box)
//
// See also: registry, is_intersecting, Interval::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/global/settings.h"

#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of contains are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2, const std::optional<double> &tol) {
    detail::check_operands(BinaryOp::contains, S1, S2, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool contains(const ContSet &S1, const ContSet &S2, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. dispatch to the classes of the sets
    return detail::contains_impl(S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
