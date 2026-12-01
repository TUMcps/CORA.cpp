// priv_check_order - a helper of the functions of Taylm that checks its input
//
// Syntax:
//           priv_check_order(max_order, operation);
//
// Inputs:
//           max_order - a int
//           operation - a char
//
// Outputs:
//           -
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/taylm/private/priv_check_order.h"
#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

void priv_check_order(int max_order, const char *operation) {
    detail::Validation checks; // ---
    CORA_CHECK(max_order >= 1, Error::wrong_value, [&] {
        return std::string(operation) + ": max_order must be at least 1, got " +
               std::to_string(max_order);
    });
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
