// horzcat - intervals joined side by side, as CORA's interval.horzcat
//
// Nothing rounds (a number is a point interval, made by the caller).
//
// Syntax:
//           Interval I = Interval::horzcat({I1, I2, ...});
//
// Inputs:
//           Is - the intervals, which agree in the number of rows
//
// Outputs:
//           I - the bounds joined as columns
//
// See also: cat, cart_prod

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/horzcat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_join.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::horzcat are wrong.
void aux_check_inputs(const std::vector<Interval> &Is) {
    if (!(!Is.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("horzcat: give at least one interval to join"));
    }
    for (const Interval &I : Is) {
        if (!(priv_joinable(Is[0], I, 2))) {
            CORA_FAIL(Error::dimension_mismatch,
                      "horzcat: the bounds must agree in the rows, got the shapes " +
                          shape_text(Is[0].inf().shape()) + " and " + shape_text(I.inf().shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::horzcat(const std::vector<Interval> &Is) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Is);
    }

    // 1. the joined matrix
    return priv_join(Is, 2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
