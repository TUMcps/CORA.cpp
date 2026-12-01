// operators - the operators of Polytope
//
// See also: polytope

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// Operators, as CORA writes them: M * P maps, P + S sums, P - v shifts.
Polytope operator*(const Tensor &M, const Polytope &P) { return P.linear_map(M); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

Polytope operator+(const Polytope &P, const Polytope &S) { return P.plus(S); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

Polytope operator+(const Polytope &P, const Tensor &v) { return P.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

Polytope operator+(const Tensor &v, const Polytope &P) { return P.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

Polytope operator-(const Polytope &P, const Tensor &v) { return P.minus(v); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

/// The set scaled by the number s from either side (ContSet::times), in its own class.
Polytope operator*(double s, const Polytope &S) {
    return static_cast<const ContSet &>(S).times(s).as<Polytope>();
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

Polytope operator*(const Polytope &S, double s) { return s * S; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
