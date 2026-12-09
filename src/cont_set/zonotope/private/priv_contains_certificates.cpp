// priv_contains_certificates - the switch of the tests of the point containment of a zonotope
//
// True by default: priv_contains_points settles points by certificates before the linear program.
// A test sets it to false for a scope to get the answers of the linear program alone and compares.
//
// Syntax:
//           bool &on = priv_contains_certificates();
//
// Outputs:
//           on - whether the certificates are used on this thread
//
// See also: priv_contains_points, Zonotope::contains

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a switch for the tests of the certificates of priv_contains_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool &priv_contains_certificates() {
    // 1. one flag per thread
    thread_local bool on = true;
    // 2. the flag itself
    return on;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
