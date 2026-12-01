// operators - the operators of Capsule
//
// See also: capsule

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// M * C, as CORA writes it.
Capsule operator*(const Tensor &M, const Capsule &C) { return C.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// C + S sums, and a point v translates, as CORA's plus; C - v translates by -v.
Capsule operator+(const Capsule &C, const Capsule &S) { return C.plus(S); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator+(const Capsule &C, const Interval &I) { return C.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator+(const Capsule &C, const Zonotope &Z) { return C.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator+(const Capsule &C, const Tensor &v) { return C.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator+(const Tensor &v, const Capsule &C) { return C.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator-(const Capsule &C, const Tensor &v) { return C.plus(v * -1.0); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
Capsule operator*(double s, const Capsule &S) {
    return static_cast<const ContSet &>(S).times(s).as<Capsule>();
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Capsule operator*(const Capsule &S, double s) { return s * S; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
