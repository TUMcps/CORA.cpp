// priv_coordinate - what the entries that take a coordinate of the set refuse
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>


namespace cora::sets {

void priv_check_coordinate(int64_t N, int64_t n);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
