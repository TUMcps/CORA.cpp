// plus - the Minkowski sum of the empty set with a set or a point
//
// The sum with the empty set is empty. Raises Error::dimension_mismatch if the dimension of S, or
// the length of v, is not n.
//
// Syntax:
//           R = E.plus(S);
//           R = E.plus(v);
//
// Inputs:
//           E - the empty set of dimension n
//           S - a set of dimension n
//           v - a point (n), the translation
//
// Outputs:
//           R - the empty set of dimension n
//
// See also: intersect, Interval::plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::plus are wrong.
void aux_check_inputs(const ContSet &S, int64_t n) {
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of EmptySet::plus are wrong.
void aux_check_inputs(const Tensor &v, int64_t n) {
    if (!(is_vector(v, n))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "plus: the point must be a vector of the dimension " + std::to_string(n) +

                      " of the set, got the shape " + shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::plus(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, n_);
    }

    // 1. empty
    return *this;
}

EmptySet EmptySet::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(v, n_);
    }

    // 1. empty
    return *this;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
