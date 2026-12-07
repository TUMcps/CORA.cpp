// priv_rand_point - what the entries of rand_point with a type refuse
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"

#include <string>

namespace cora::sets {

void priv_check_rand_point(int64_t N, const std::string &type);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
