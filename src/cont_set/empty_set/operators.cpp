// operators - the operator that scales the empty set
//
// Syntax:
//           EmptySet R = s * E;
//
// Inputs:
//           E - the empty set
//           s - the factor, a number
//
// Outputs:
//           R - the empty set, as linear_map gives it
//
// See also: empty_set, linear_map

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The empty set scaled by the number s: the empty set.
EmptySet operator*(double s, const EmptySet &E) { return E.linear_map(s); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
