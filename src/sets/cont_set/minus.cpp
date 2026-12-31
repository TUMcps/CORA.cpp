// minus - a set shifted by a point, or the difference of a point and a set
//
// The member form shifts the set by -p; the static form maps S by -I and shifts by p, in the class
// of S. The Minkowski difference of two sets is mink_diff. Error::dimension_mismatch if p is not a
// vector of the dimension of the set.
//
//           S - p = {x - p | x in S}, p - S = {p - x | x in S}
//
// Syntax:
//           R = S.minus(p);
//           R = ContSet::minus(p, S);
//
// Inputs:
//           S - a set of dimension n
//           p - a point (..., n)
//
// Outputs:
//           R - S - p, or p - S for the static form, in the class of S
//
// See also: mink_diff, Interval::minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_noops.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::minus are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &p) {
    if (!(is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the point must be a vector of the set's dimension " +
                                                 std::to_string(self.dim()) + ", got the shape " +
                                                 shape_text(p.shape()));
    }
}

/// Raises if the inputs of ContSet::minus are wrong.
void aux_check_inputs(const Tensor &p, const ContSet &S) {
    if (!(is_vector(p, S.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the point must be a vector of the set's dimension " +

                                                 std::to_string(S.dim()) + ", got the shape " +
                                                 shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::minus(const Tensor &point) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(point));
    }

    // 1. a point with the axes of the elements
    const Tensor p = broadcast_operand(point);

    // 2. the class checks the rest
    checks.hand_over();

    // 3. the class operation
    return translate_impl(-p);
}

Set ContSet::minus(const Tensor &p, const ContSet &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S.broadcast_operand(p), S);
    }

    // 1. -S + p: the matrix -I maps, the vector translates
    checks.hand_over();

    // 2. tensors: the negated set keeps their shape
    if (S.tensor_elements()) {
        return S.uminus_impl()->translate_impl(S.broadcast_operand(p));
    }
    // 3. the set plus the vector
    return S.linear_map_impl(-p.eye_like(S.dim()))->translate_impl(p);
}

Set ContSet::translate_impl(const Tensor &) const { priv_noops("minus", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
