// priv_rand_point - what the entries of rand_point with a type refuse
//
// A negative number of points, and a type other than "standard" and "extreme".
//
// Syntax:
//           priv_check_rand_point(N, type);
//
// Inputs:
//           N - the number of points
//           type - "standard" or "extreme"
//
// See also: Zonotope::rand_point, ConZonotope::rand_point, ZonoBundle::rand_point

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks the type in each randPoint_

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_rand_point.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_rand_point(int64_t N, const std::string &type) {
    // 1. the number of points is not negative
    if (N < 0) {
        CORA_FAIL(Error::wrong_value, "rand_point: the number of points must be "
                                      "nonnegative, got " +
                                          std::to_string(N));
    }
    // 2. the type is one of the two known
    if (type != "standard" && type != "extreme") {
        CORA_FAIL(Error::wrong_value,
                  "rand_point: unknown type '" + type + "'; use \"standard\" or \"extreme\"");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
