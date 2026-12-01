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
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cmath>
#include <sstream>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope ConPolyZono::zonotope() const {
    return {c(), Tensor::concat({generators(), independent_generators()}, 0)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
