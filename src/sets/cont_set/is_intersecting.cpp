// is_intersecting - whether two sets have a point in common
//
// The function of the pair of classes decides, found in the table of binary_pairs(); a pair that is
// not in it raises Error::noops, sets of different dimension Error::dimension_mismatch and a
// negative tol Error::wrong_value. Intervals decide exactly; a zonotope, a polytope, a constrained
// zonotope and a bundle by a linear program; the empty set meets nothing and the whole space meets
// every nonempty set. Two proper ellipsoids need a solver (Error::not_supported). Of a batch, every
// member must meet.
//
// Syntax:
//           res = is_intersecting(S1, S2);
//           res = is_intersecting(S1, S2, tol);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//           tol - how far apart the sets may be, absolute; optional, default: the repository
//             tolerance
//
// Outputs:
//           res - true if the sets meet up to tol
//
// See also: registry, contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isIntersecting.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"

#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of is_intersecting are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2, const std::optional<double> &tol) {
    detail::check_operands(BinaryOp::is_intersecting, S1, S2, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool is_intersecting(const ContSet &S1, const ContSet &S2, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. dispatch to the classes of the sets
    return detail::is_intersecting_impl(S1, S2, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
