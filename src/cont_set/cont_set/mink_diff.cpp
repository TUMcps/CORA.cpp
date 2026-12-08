// mink_diff - the Minkowski difference of two sets, as CORA's contSet.minkDiff
//
// Interval takes "inner" and "exact"; Zonotope "approx", "inner", "outer", ...
//
// Syntax:
//           R = S.mink_diff(S2);
//           R = S.mink_diff(S2, method);
//
// Inputs:
//           S, S2 - sets of one dimension
//           method - the algorithm of the class of S; default: the class's own
//
// Outputs:
//           R - {x | x + S2 in S}, or an inner or outer approximation as the class defines
//
// See also: minus, Interval::mink_diff, Zonotope::mink_diff

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::mink_diff are wrong.
void aux_check_inputs(const ContSet &self, const ContSet &S2) {
    if (!(S2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "mink_diff: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::mink_diff(const ContSet &S2, const std::optional<std::string> &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S2);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return mink_diff_impl(S2, method);
}

Set ContSet::mink_diff_impl(const ContSet &, const std::optional<std::string> &) const {
    // 1. not implemented
    priv_noops("mink_diff", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
