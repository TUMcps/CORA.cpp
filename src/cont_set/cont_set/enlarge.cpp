// enlarge - a set scaled about its center, as CORA's contSet.enlarge
//
// A class with its own formula (a box) overrides it.
//
// Syntax:
//           R = S.enlarge(factor);
//           R = S.enlarge(2.0);
//
// Inputs:
//           S - set of dimension n
//           factor - a number or a vector (..., n) of one factor per coordinate
//
// Outputs:
//           R - c + F (S - c) for the center c and F = diag(factor), in the class of S
//
// See also: minus, linear_map, Interval::enlarge

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/enlarge.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::enlarge are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &factor) {
    if (!(is_vector(factor, self.dim()) || factor.numel() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "enlarge: the factor must be a number or a vector of the set's dimension " +
                      std::to_string(self.dim()) + ", got the shape " + shape_text(factor.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::enlarge(const Tensor &factor) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, factor);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return enlarge_impl(factor);
}

Set ContSet::enlarge(double factor) const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return enlarge_impl(center_impl().full_like({1}, factor));
}

Set ContSet::enlarge_impl(const Tensor &factor) const {
    // 1. the center
    const Tensor c = center_impl();
    // 2. S = S - c; S = S .* factor; S = S + c
    const Tensor scale = c.ones_like().multiply(factor).expand_dims(-1).diag();

    // 3. the scaled set
    return minus(c)->linear_map_impl(scale)->translate_impl(c);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
