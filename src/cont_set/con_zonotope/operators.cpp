// operators - the operators of ConZonotope
//
// See also: con_zonotope

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const Zonotope &Z, const ConZonotope &cz) { return cz.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const Interval &I, const ConZonotope &cz) { return cz.plus(I); }


} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
