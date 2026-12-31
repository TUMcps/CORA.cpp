// times - a set scaled coordinate by coordinate
//
// By default the set is mapped by the diagonal matrix of the factors (linear_map); an interval has
// a product of its own. A batch of vectors (..., n) is read as one factor vector per member.
// Error::dimension_mismatch if factor is neither a number nor a vector of the dimension of the set.
//
//           R = diag(f) S
//
// Syntax:
//           R = S.times(factor);
//           R = S.times(2.0);
//
// Inputs:
//           S - a set of dimension n
//           factor - a number or a vector f (..., n), one factor per coordinate
//
// Outputs:
//           R - the scaled set, in the class of S
//
// See also: enlarge, linear_map, uminus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::times are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &factor) {
    if (const Tensor v = self.broadcast_operand(factor);
        !(is_vector(v, self.dim()) || v.numel() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the factor must be a number or a vector of the set's dimension " +
                      std::to_string(self.dim()) + ", got the shape " + shape_text(factor.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::times(const Tensor &factor) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, factor);
    }

    // 1. what the generic entry owns is checked: the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return times_impl(broadcast_operand(factor));
}

Set ContSet::times(double factor) const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return times_impl(center_impl().full_like({1}, factor));
}

Set ContSet::times_impl(const Tensor &factor) const {
    // 1. the class operation
    return map_of_entries(factor.ones_like({dim_impl()}).multiply(factor).expand_dims(-1).diag());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
