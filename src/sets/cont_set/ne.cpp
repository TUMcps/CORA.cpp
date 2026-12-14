// ne - whether two sets differ, for the operator !=
//
// It negates eq: the same table lookup, the same checks of the dimensions and of tol, and
// Error::noops for a pair of classes that has no isequal.
//
// Syntax:
//           res = ne(S1, S2);
//           res = ne(S1, S2, tol);
//           res = (S1 != S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//           tol - how far apart the parts of the sets may be, as isequal; optional, default: the
//             repository tolerance
//
// Outputs:
//           res - true if the sets are not equal, not isequal(S1, S2, tol)
//
// See also: isequal, eq

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ne are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2, const std::optional<double> &tol) {
    detail::check_operands(BinaryOp::isequal, S1, S2, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ne(const ContSet &S1, const ContSet &S2, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. not equal
    return !detail::lookup(BinaryOp::isequal, S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
