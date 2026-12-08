// contains - whether the first of two sets contains the second
//
// The table of binary_pairs() holds the pairs: a zonotope, a polytope, a constrained zonotope, a
// bundle, a capsule and an ellipsoid each contain sets of a few classes, the empty set contains
// only an empty one and the whole space contains every set (see the contains of the class). A pair
// that is not in the table raises Error::noops, a negative tol Error::wrong_value and sets of
// different dimension Error::dimension_mismatch. For a batch, every member must contain.
//
//           res = (S2 is a subset of S1 enlarged by tol)
//
// Syntax:
//           res = contains(S1, S2);
//           res = contains(S1, S2, tol);
//
// Inputs:
//           S1 - the containing set, of dimension n
//           S2 - the set that may lie inside, of dimension n
//           tol - how far S2 may lie outside S1, as the class of the pair relaxes it; default: the
//             repository tolerance
//
// Outputs:
//           res - true if S2 lies inside S1 up to tol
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
