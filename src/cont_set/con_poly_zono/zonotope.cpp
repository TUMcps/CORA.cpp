// zonotope - the zonotope of ConPolyZono
//
// Syntax:
//           res = C.zonotope();
//
// Inputs:
//           -
//
// Outputs:
//           res - a Zonotope
//
// See also: con_poly_zono

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope ConPolyZono::zonotope() const {
    // 1. the zonotope of both blocks of generators
    return {c(), Tensor::concat({generators(), independent_generators()}, 0)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
