// support_function - the support of a set in a direction, checked, as CORA's supportFunc
//
// The class's support_function_impl is CORA's supportFunc_.
//
// Syntax:
//           val = S.support_function(d);
//
// Inputs:
//           d - direction (..., n) of the dimension n of S
//
// Outputs:
//           val - max_{x in S} d'x, (...)
//
// See also: interval, Zonotope::support_function_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m
// CORA: contSet/@contSet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::support_function are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &d) {
    if (!(is_vector(d, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "support_function: the direction must be a vector of the set's dimension " +

                      std::to_string(self.dim()) + ", got the shape " + shape_text(d.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::support_function(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return support_function_impl(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
