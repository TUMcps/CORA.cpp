// intersect - the intersection of two sets, as CORA's contSet.and
//
// Syntax:
//           S = intersect(S1, S2);
//           S = Set(S1) & Set(S2);
//
// Inputs:
//           S1, S2 - sets of one dimension
//
// Outputs:
//           S - a set that contains S1 ∩ S2 (exact where the pair allows)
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
