// operators - the operators that add a zonotope or an interval to a constrained zonotope
//
// Syntax:
//           ConZonotope Sres = Z + cz;
//           ConZonotope Sres = I + cz;
//
// Inputs:
//           Z - a zonotope
//           I - an interval
//           cz - a constrained zonotope
//
// Outputs:
//           Sres - the Minkowski sum, as plus

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// The sum of a zonotope and a constrained zonotope.
ConZonotope operator+(const Zonotope &Z, const ConZonotope &cz) { return cz.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// The sum of an interval and a constrained zonotope.
ConZonotope operator+(const Interval &I, const ConZonotope &cz) { return cz.plus(I); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
