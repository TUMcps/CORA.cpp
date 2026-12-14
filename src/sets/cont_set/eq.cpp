// eq - whether two sets are equal, for the operator ==
//
// It is isequal looked up in the table of binary_pairs() for the classes of the operands, with the
// check of the dimensions and of tol. A pair that is not in the table raises Error::noops, so S1 ==
// S2 raises for a pair whose classes have no isequal. What tol relaxes is the class's: the bounds
// of an interval, the center and generators of a zonotope.
//
// Syntax:
//           res = eq(S1, S2);
//           res = eq(S1, S2, tol);
//           res = (S1 == S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//           tol - how far apart the parts of the sets may be, as isequal; optional, default: the
//             repository tolerance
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

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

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
