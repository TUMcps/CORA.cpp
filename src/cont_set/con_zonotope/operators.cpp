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

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// Operators, as CORA writes them: M * cz maps, s * cz scales, cz + S sums, a point v translates.
ConZonotope operator*(const Tensor &M, const ConZonotope &cz) { return cz.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const ConZonotope &cz, const ConZonotope &S) { return cz.plus(S); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const ConZonotope &cz, const Zonotope &Z) { return cz.plus(Z); }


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

ConZonotope operator+(const ConZonotope &cz, const Interval &I) { return cz.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const Interval &I, const ConZonotope &cz) { return cz.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const ConZonotope &cz, const Tensor &v) { return cz.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator+(const Tensor &v, const ConZonotope &cz) { return cz.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator-(const ConZonotope &cz, const Tensor &v) { return cz.plus(v * -1.0); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
ConZonotope operator*(double s, const ConZonotope &S) {
    return static_cast<const ContSet &>(S).times(s).as<ConZonotope>();
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

ConZonotope operator*(const ConZonotope &S, double s) { return s * S; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
