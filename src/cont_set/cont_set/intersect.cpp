// intersect - the intersection of two sets of any classes
//
// The function of the pair of classes decides, found in the table of binary_pairs(); a pair that is
// not in it raises Error::noops, sets of different dimension Error::dimension_mismatch. The
// intersection is exact for intervals, polytopes, constrained zonotopes, bundles and polygons, and
// is the other set for the whole space and the empty set for the empty set; two zonotopes give an
// enclosure, and two ellipsoids only the trivial cases (a point or an empty set: otherwise
// Error::not_supported).
//
//           S contains S1 n S2
//
// Syntax:
//           S = intersect(S1, S2);
//           S = Set(S1) & Set(S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//
// Outputs:
//           S - the intersection or an enclosure of it, in the class the pair returns
//
// See also: registry, unite

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/and.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of intersect are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2) {
    detail::check_operands(BinaryOp::intersect, S1, S2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set intersect(const ContSet &S1, const ContSet &S2) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. dispatch to the classes of the sets
    return detail::intersect_impl(S1, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
