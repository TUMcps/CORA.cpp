// vertcat - intervals stacked on top of each other
//
// The rows of the interval matrices follow each other. An interval is the column (n, 1). The
// intervals must have the same number of columns (Error::dimension_mismatch), and at least one is
// needed (Error::wrong_value).
//
// Syntax:
//           I = Interval::vertcat(Is);
//
// Inputs:
//           Is - the intervals to stack, a list of intervals (batch..., n) or interval matrices
//             (batch..., r_i, c)
//
// Outputs:
//           I - the interval of the bounds stacked as rows, (batch..., r_1 + r_2 + ..., c); an
//             interval if all operands are intervals
//
// See also: horzcat, cat

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/vertcat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_join.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::vertcat are wrong.
void aux_check_inputs(const std::vector<Interval> &Is) {
    if (!(!Is.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("vertcat: give at least one interval to stack"));
    }
    const auto same_columns = [&](const Interval &I) { return priv_joinable(Is[0], I, 1); };
    if (!(std::all_of(Is.begin(), Is.end(), same_columns))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("vertcat: the bounds must agree in the columns"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::vertcat(const std::vector<Interval> &Is) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Is);
    }

    // 1. the joined matrix
    return priv_join(Is, 1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
