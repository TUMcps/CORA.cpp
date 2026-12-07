// conversions - the constructors of PolyZonotope that only forward to another set class
//
// See also: poly_zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "global/format.h"

#include <algorithm>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyZonotope::PolyZonotope(const Interval &I) : PolyZonotope(I.zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
