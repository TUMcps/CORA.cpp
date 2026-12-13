// priv_coordinate - what the entries that take a coordinate of the set refuse
//
// A coordinate outside [0, n).
//
// Syntax:
//           priv_check_coordinate(N, n);
//
// Inputs:
//           N - the coordinate (0-based)
//           n - the dimension of the set
//
// See also: ConZonotope::split, ZonoBundle::split

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks the coordinate in each split

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_coordinate.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_coordinate(int64_t N, int64_t n) {
    // 1. a coordinate inside [0, n) is fine
    if (N >= 0 && N < n) {
        return;
    }
    // 2. else raise the error
    CORA_FAIL(Error::wrong_value, std::string("the coordinate ") + std::to_string(N) +
                                      " is not in [0, " + std::to_string(n) + ")");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
