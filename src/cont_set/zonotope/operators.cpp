// operators - the operators of Zonotope
//
// See also: zonotope

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator*(const Zonotope &A, const Zonotope &B) { return A.matmul(B); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator*(const Zonotope &A, const Tensor &M) { return A.matmul_right(M); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator*(const Zonotope &Z, double s) { return s * Z; }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator+(const Interval &I, const Zonotope &Z) { return Z.plus(I); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator*(double s, const Zonotope &Z) { return {Z.c_ * s, Z.G_ * s, Z.elem_rank_}; }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator-(const Zonotope &Z) { return {Z.c_ * -1.0, Z.G_ * -1.0, Z.elem_rank_}; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
