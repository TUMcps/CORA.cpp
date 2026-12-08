// priv_check_capsules - why two capsules cannot be combined
//
// Syntax:
//           priv_check_capsules(C, S, "contains");
//
// Inputs:
//           C - a capsule
//           S - a capsule, of the dimension of C
//           operation - the name of the operation in the message
//
// See also: Capsule::contains, Capsule::is_intersecting

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_capsules(const Capsule &C, const Capsule &S, const char *operation) {
    // 1. raise a dimension mismatch if the capsules differ in dimension
    if (S.dim() != C.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the capsules differ in dimension, " +
                      std::to_string(C.dim()) + " and " + std::to_string(S.dim()));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
