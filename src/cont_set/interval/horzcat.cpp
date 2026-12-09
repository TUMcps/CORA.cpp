// horzcat - intervals joined side by side
//
// The columns of the interval matrices follow each other. An interval is the column (n, 1). The
// intervals must have the same number of rows (Error::dimension_mismatch), and at least one is
// needed (Error::wrong_value).
//
// Syntax:
//           I = Interval::horzcat(Is);
//
// Inputs:
//           Is - the intervals to join, a list of intervals (batch..., n) or interval matrices
//             (batch..., r, c_i)
//
// Outputs:
//           I - the interval matrix of the bounds joined as columns (batch..., r, c_1 + c_2 + ...)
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
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <string>
#include <vector>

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
