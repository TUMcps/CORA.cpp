// operators - the operators of ZonoBundle
//
// See also: zono_bundle

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

/// M * ZB maps, ZB + S sums, a point v translates; ZB - v translates by -v.
ZonoBundle operator*(const Tensor &M, const ZonoBundle &ZB) { return ZB.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator+(const ZonoBundle &ZB, const ZonoBundle &S) { return ZB.plus(S); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator+(const ZonoBundle &ZB, const Zonotope &Z) { return ZB.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator+(const ZonoBundle &ZB, const Interval &I) { return ZB.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator+(const ZonoBundle &ZB, const Tensor &v) { return ZB.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator+(const Tensor &v, const ZonoBundle &ZB) { return ZB.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator-(const ZonoBundle &ZB, const Tensor &v) { return ZB.plus(v * -1.0); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
ZonoBundle operator*(double s, const ZonoBundle &S) {
    return static_cast<const ContSet &>(S).times(s).as<ZonoBundle>();
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

ZonoBundle operator*(const ZonoBundle &S, double s) { return s * S; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
