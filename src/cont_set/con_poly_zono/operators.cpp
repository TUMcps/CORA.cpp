// operators - the operators of ConPolyZono
//
// See also: con_poly_zono

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cmath>
#include <sstream>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

/// M * cPZ maps, cPZ + S sums, a point v translates.
ConPolyZono operator*(const Tensor &M, const ConPolyZono &S) { return S.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

ConPolyZono operator+(const ConPolyZono &S, const ConPolyZono &T) { return S.plus(T); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

ConPolyZono operator+(const ConPolyZono &S, const Zonotope &Z) { return S.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

ConPolyZono operator+(const ConPolyZono &S, const Tensor &v) { return S.plus(v); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
