// reduce - the order reduction of a box, as CORA's interval.reduce
//
// CORA's reduce of an interval returns it unchanged for every method and order.
//
// Syntax:
//           Interval R = I.reduce();
//           Interval R = I.reduce(order);
//
// Inputs:
//           order - the zonotope order to reduce to (at least 1); a box has nothing to reduce
//
// Outputs:
//           R - the box itself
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
