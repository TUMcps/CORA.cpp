// cat - intervals joined along a dimension
//
// dim 1 joins the rows, dim 2 the columns. An interval is the column (n, 1), so dim 1 joins
// intervals into an interval. The intervals must agree in the other dimensions.
//
// Syntax:
//           I = Interval::cat(dim, Is);
//
// Inputs:
//           dim - the dimension to join along: 1 or 2; below 1 is Error::wrong_value, above 2
//             Error::not_supported
//           Is - the intervals, a list of at least one (Error::wrong_value); sizes that disagree in
//             the other dimension are Error::dimension_mismatch
//
// Outputs:
//           I - the interval of the joined bounds (batch..., elem...)
//
// See also: cart_prod

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/cat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/interval/private/priv_join.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::cat are wrong.
void aux_check_inputs(int dim, const std::vector<Interval> &Is) {
    if (!(dim >= 1)) {
        CORA_FAIL(Error::wrong_value, "dim must be positive, got " + std::to_string(dim));
    }
    if (!(dim <= 2)) {
        CORA_FAIL(Error::not_supported,
                  "dim " + std::to_string(dim) +
                      " needs n-d arrays; the leading dimensions of "
                      "CORA.cpp's bounds are batches, so only dim 1 and 2 are supported");
    }
    if (!(!Is.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("give at least one interval to join"));
    }
    for (const Interval &I : Is) {
        if (!(priv_joinable(Is[0], I, dim))) {
            CORA_FAIL(Error::dimension_mismatch, "the bounds must agree in all dimensions but " +
                                                     std::to_string(dim) + ", got the shapes " +
                                                     shape_text(Is[0].inf().shape()) + " and " +
                                                     shape_text(I.inf().shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::cat(int dim, const std::vector<Interval> &Is) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim, Is);
    }

    // 1. the joined interval
    return priv_join(Is, dim);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
