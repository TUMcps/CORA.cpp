// reduce - the order reduction of an interval, which is the interval itself
//
// An interval has nothing to reduce. The order is only checked.
//
// Syntax:
//           R = I.reduce();
//           R = I.reduce(order);
//
// Inputs:
//           I - an interval
//           order - the zonotope order to reduce to, at least 1 (Error::wrong_value); optional,
//             default 1
//
// Outputs:
//           R - the interval itself
//
// See also: Zonotope::reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::reduce are wrong.
void aux_check_inputs(int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the zonotope order must be at least 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. itself
    return *this;
}

Set Interval::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
