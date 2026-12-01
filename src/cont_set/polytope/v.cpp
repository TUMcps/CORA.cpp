// v - the V of Polytope
//
// Syntax:
//           res = P.v();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Tensor
//
// See also: polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Polytope, split from polytope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //

const Tensor &Polytope::V() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_v_rep(), Error::special_error, [] {
        return std::string("The vertex representation is not available. "
                           "Call the function 'vertices'.");
    });
    // end of input checks ---

    return V_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
