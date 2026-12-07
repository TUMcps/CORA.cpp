// fullspace - the constructor of the whole space, checked, as CORA's fullspace constructor
//
// Syntax:
//           Fullspace F(n);
//
// Inputs:
//           n - the dimension, an integer >= 0
//
// Outputs:
//           F - the set R^n, whose dim() is n (CORA's dim)
//
// See also: inf, interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/dim.m
// CORA: contSet/@fullspace/fullspace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/dimension_set.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Fullspace::Fullspace(int64_t n) : DimensionSet(kClassId, n) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
