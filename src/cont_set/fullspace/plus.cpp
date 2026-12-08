// plus - the Minkowski sum of the whole space and a set
//
// The sum is the whole space, or the empty set if S is empty (an EmptySet or an empty interval); a
// point p is the interval [p, p]. Raises Error::dimension_mismatch if the dimensions differ and
// Error::not_supported in R^0, unless S is an EmptySet.
//
// Syntax:
//           R = F.plus(S);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set of dimension n
//
// Outputs:
//           R - the whole space, or the empty set of dimension n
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
