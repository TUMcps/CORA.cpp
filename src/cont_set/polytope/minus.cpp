// minus - the polytope shifted by a vector
//
//                    P - v = {x - v | x in P}
//
// The offsets become b - A v and be - Ae v, the vertices V - v. Only a vector is subtracted; the
// Minkowski difference of two sets is mink_diff.
//
// Syntax:
//           Pres = P.minus(v);
//           Pres = P - v;
//
// Inputs:
//           P - polytope of dimension n
//           v - vector (..., n)
//
// Outputs:
//           Pres - the shifted polytope
//
// See also: Polytope::plus, Polytope::mink_diff

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::minus are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &v) {
    // the checks of plus are off inside (&self) entry
    if (!(v.defined() && is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "minus: the point must be a vector (..., " + std::to_string(self.dim()) +
                      "), got the shape " +
                      (v.defined() ? shape_text(v.shape()) : std::string("()")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// shifting by -v is adding the negated vector: the same numbers as subtracting
Polytope Polytope::minus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. the sum with the negated point
    return plus(-v);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
