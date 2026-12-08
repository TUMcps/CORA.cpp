// priv_check_box - why an interval does not fit the space of a zonotope
//
// Syntax:
//           priv_check_box(Z, I, "plus");
//           priv_check_box(Z, I, "plus", vector_zonotope);
//
// Inputs:
//           Z - zonotope
//           I - the interval that is to be of dimension n, the dimension of Z (a vector of bounds)
//           operation - the name of the operation in the message
//           vector_zonotope - false if Z is no vector zonotope, which no interval fits; optional,
//             default: true
//
// See also: Zonotope::plus, Zonotope::contains, Zonotope::is_intersecting

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_box(const Zonotope &Z, const Interval &I, const char *operation,
                    bool vector_zonotope) {
    // 1. an interval needs a vector zonotope and bounds of its dimension
    if (!(vector_zonotope && I.dim() == Z.dim() && I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the interval must be of dimension " +
                      std::to_string(Z.dim()) + " of the zonotope, got bounds of the shape " +
                      shape_text(I.inf().shape()));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
