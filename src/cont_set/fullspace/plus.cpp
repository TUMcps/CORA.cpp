// plus - the Minkowski sum of the whole space and a set, as CORA's fullspace.plus
//
// S is empty if it is an EmptySet or an empty interval, where CORA returns an emptySet.
// Error::not_supported in R^0, as CORA, unless S is an EmptySet (CORA hands that sum to the empty
// set first).
//
// Syntax:
//           Set R = F.plus(S);
//
// Inputs:
//           S - a set of the dimension of F (a point p: the interval [p, p])
//
// Outputs:
//           R - the whole space, or the empty set of the dimension if S is empty
//
// See also: EmptySet::plus, Interval::plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include "cont_set/fullspace/private/priv_represents_empty.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::plus are wrong.
void aux_check_inputs(int64_t n, const ContSet &S) {
    if (!(n > 0 || S.class_id() == ClassId::empty_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("plus: the Minkowski sum of R^0 is not supported"));
    }
    if (!(S.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set Fullspace::plus(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n_, S);
    }

    // 1. an empty set stays empty
    if (priv_represents_empty(S)) {
        return Set(EmptySet(n_));
    }
    // 2. else the whole space
    return Set(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
