// operators - the operators that scale the whole space by a number
//
// Syntax:
//           Set R = s * F;
//           Set R = F * s;
//
// Inputs:
//           F - the whole space
//           s - the factor, a number
//
// Outputs:
//           R - the image, as linear_map gives it
//
// See also: fullspace, linear_map

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
Set operator*(double s, const Fullspace &S) { return static_cast<const ContSet &>(S).times(s); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The whole space scaled by the number s from the right.
Set operator*(const Fullspace &S, double s) { return s * S; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
