// eq - whether two sets are equal, as CORA's contSet.eq
//
// Syntax:
//           res = eq(S1, S2);
//           res = eq(S1, S2, tol);
//           res = (S1 == S2);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - as isequal; default: the repository tolerance
//
// Outputs:
//           res - isequal(S1, S2, tol)
//
// See also: isequal, ne

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/eq.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/global/settings.h"

#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of eq are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2, const std::optional<double> &tol) {
    detail::check_operands(BinaryOp::isequal, S1, S2, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool eq(const ContSet &S1, const ContSet &S2, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. dispatch to the classes of the sets
    return detail::lookup(BinaryOp::isequal, S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
