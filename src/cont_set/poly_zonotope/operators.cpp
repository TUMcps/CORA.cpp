// operators - the operators of PolyZonotope
//
// See also: poly_zonotope

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "global/format.h"

#include <algorithm>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// M * PZ maps, PZ + S sums, a point v translates; PZ - v translates by -v.
PolyZonotope operator*(const Tensor &M, const PolyZonotope &PZ) { return PZ.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator*(const Interval &M, const PolyZonotope &PZ) { return PZ.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator+(const PolyZonotope &PZ, const PolyZonotope &S) { return PZ.plus(S); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator+(const PolyZonotope &PZ, const Zonotope &Z) { return PZ.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator+(const PolyZonotope &PZ, const Interval &I) { return PZ.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator+(const PolyZonotope &PZ, const Tensor &v) { return PZ.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator+(const Tensor &v, const PolyZonotope &PZ) { return PZ.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator-(const PolyZonotope &PZ, const Tensor &v) { return PZ.plus(v * -1.0); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
PolyZonotope operator*(double s, const PolyZonotope &S) {
    return static_cast<const ContSet &>(S).times(s).as<PolyZonotope>();
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

PolyZonotope operator*(const PolyZonotope &S, double s) { return s * S; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
