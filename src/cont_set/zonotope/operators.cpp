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

// Operators: M * Z and matmul(M, Z) map (M @ Z), matmul(Z, M) is Z @ M; see the file docstring.
Zonotope operator*(const Tensor &M, const Zonotope &Z) { return Z.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator*(const Interval &M, const Zonotope &Z) { return Z.linear_map(M); }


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

Zonotope operator+(const Zonotope &Z, const Zonotope &Z2) { return Z.plus(Z2); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator+(const Zonotope &Z, const Interval &I) { return Z.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator+(const Interval &I, const Zonotope &Z) { return Z.plus(I); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

Zonotope operator+(const Tensor &v, const Zonotope &Z) { return Z + v; }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator*(double s, const Zonotope &Z) { return {Z.c_ * s, Z.G_ * s, Z.elem_rank_}; }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator+(const Zonotope &Z, const Tensor &v) { return Z.plus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator-(const Zonotope &Z, const Tensor &v) { return Z.plus(v * -1.0); }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Zonotope operator-(const Zonotope &Z) { return {Z.c_ * -1.0, Z.G_ * -1.0, Z.elem_rank_}; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
