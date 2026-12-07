// minus - a set shifted by a vector, as CORA's contSet.minus
//
// Syntax:
//           R = S.minus(p);
//           R = ContSet::minus(p, S);
//
// Inputs:
//           S - set of dimension n
//           p - a point (..., n)
//
// Outputs:
//           R - S + (-p) and -S + p; the Minkowski difference of two sets is mink_diff
//
// See also: mink_diff, Interval::minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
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

/// Raises if the inputs of ContSet::minus are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &p) {
    if (!(is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "minus: the point must be a vector of the set's dimension " +
                      std::to_string(self.dim()) + ", got the shape " + shape_text(p.shape()));
    }
}

/// Raises if the inputs of ContSet::minus are wrong.
void aux_check_inputs(const Tensor &p, const ContSet &S) {
    if (!(is_vector(p, S.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "minus: the point must be a vector of the set's dimension " +

                      std::to_string(S.dim()) + ", got the shape " + shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::minus(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return translate_impl(-p);
}

Set ContSet::minus(const Tensor &p, const ContSet &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, S);
    }

    // 1. -S + p: the matrix -I maps, the vector translates
    checks.hand_over();

    // 2. the set plus the vector
    return S.linear_map_impl(-p.eye_like(S.dim()))->translate_impl(p);
}

Set ContSet::translate_impl(const Tensor &) const { priv_noops("minus", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
