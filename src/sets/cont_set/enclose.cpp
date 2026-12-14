// enclose - a set that contains this set and a second one
//
// The second set must have the dimension of the first. The class of the first set decides which
// sets it takes: an interval and an interval give the interval enclosure of both, a zonotope and a
// zonotope the enclosing zonotope, a polytope and a polytope the convex hull, a capsule the hull of
// two capsules, a bundle member by member. An ellipsoid raises Error::not_supported (it needs a
// semidefinite program). Error::noops for a class without enclose_impl or that cannot take the
// class of S2.
//
// Syntax:
//           R = S1.enclose(S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//
// Outputs:
//           R - a set of the class of S1 that contains S1 and S2
//
// Guarantee: outer
//
// See also: convex_hull, Interval::enclose, Zonotope::enclose

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::enclose are wrong.
void aux_check_inputs(const ContSet &self, const ContSet &S2) {
    if (!(S2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::enclose(const ContSet &S2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S2);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return enclose_impl(S2);
}

Set ContSet::enclose_impl(const ContSet &S2) const { priv_noops("enclose", *this, &S2); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
