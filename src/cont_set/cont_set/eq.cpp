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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/eq.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/registry.h"

namespace cora {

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
    if (checks.on()) aux_check_inputs(S1, S2, tol);

    checks.hand_over();

    return detail::lookup(BinaryOp::isequal, S1, S2, tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
