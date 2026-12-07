// cat - intervals joined along a dimension, as CORA's cat for intervals
//
// Syntax:
//           Interval I = Interval::cat(dim, {I1, I2, ...});
//
// Inputs:
//           dim - 1 (stack the rows) or 2 (join the columns)
//           Is - the intervals, which agree in the other dimensions
//
// Outputs:
//           I - the interval of the concatenated bounds; nothing rounds
//
// See also: cart_prod

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/cat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_join.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::cat are wrong.
void aux_check_inputs(int dim, const std::vector<Interval> &Is) {
    if (!(dim >= 1)) {
        CORA_FAIL(Error::wrong_value, "cat: dim must be positive, got " + std::to_string(dim));
    }
    if (!(dim <= 2)) {
        CORA_FAIL(Error::not_supported,
                  "cat: dim " + std::to_string(dim) +
                      " needs n-d arrays; the leading dimensions of "
                      "CORA.cpp's bounds are batches, so only dim 1 and 2 are supported");
    }
    if (!(!Is.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("cat: give at least one interval to join"));
    }
    for (const Interval &I : Is) {
        if (!(priv_joinable(Is[0], I, dim))) {
            CORA_FAIL(Error::dimension_mismatch,
                      "cat: the bounds must agree in all dimensions but " + std::to_string(dim) +
                          ", got the shapes " + shape_text(Is[0].inf().shape()) + " and " +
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

    // 1. the joined box
    return priv_join(Is, dim);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
