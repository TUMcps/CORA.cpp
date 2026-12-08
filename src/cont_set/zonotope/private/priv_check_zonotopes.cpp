// priv_check_zonotopes - why two zonotopes cannot be combined
//
// Syntax:
//           priv_check_zonotopes(Z, S, "contains");
//
// Inputs:
//           Z - a zonotope
//           S - a zonotope, of the dimension of Z
//           operation - the name of the operation in the message
//
// See also: Zonotope::contains, Zonotope::is_intersecting

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_zonotopes(const Zonotope &Z, const Zonotope &S, const char *operation) {
    // 1. the zonotopes have one dimension
    if (!(S.dim() == Z.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the zonotopes differ in dimension, " +
                      std::to_string(Z.dim()) + " and " + std::to_string(S.dim()));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
