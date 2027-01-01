// operators - the operators that combine a zonotope with a number, a matrix or an interval
//
// Syntax:
//           Zonotope P = A * B;
//           Zonotope R = A * M;
//           Zonotope S = Z * s;
//           Zonotope S = s * Z;
//           Zonotope Zres = I + Z;
//           Zonotope N = -Z;
//
// Inputs:
//           A - a matrix zonotope
//           B - a matrix zonotope
//           M - a matrix (..., k, c)
//           Z - a zonotope
//           s - the factor
//           I - an interval
//
// Outputs:
//           P - the product, as matmul
//           R - the product with a matrix, as matmul_right
//           S - the zonotope with center and generators scaled by s
//           Zres - the sum, as plus
//           N - the zonotope with center and generators negated
//
// See also: zonotope, matmul, plus

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

/// The product A * B of two matrix zonotopes.
Zonotope operator*(const Zonotope &A, const Zonotope &B) { return A.matmul(B); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// The product A * M of a matrix zonotope and a matrix.
Zonotope operator*(const Zonotope &A, const Tensor &M) { return A.matmul_right(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// The zonotope Z scaled by the number s, from the right.
Zonotope operator*(const Zonotope &Z, double s) { return s * Z; }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// The sum of an interval and a zonotope, as a zonotope.
Zonotope operator+(const Interval &I, const Zonotope &Z) { return Z.plus(I); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

/// The zonotope Z scaled by the number s.
Zonotope operator*(double s, const Zonotope &Z) {
    Zonotope S(Z.elem_rank_, Z.c_ * s, Z.G_ * s);
    S.id_ = Z.id_;
    S.share_tensor_shape(Z);
    return S;
}


// ========================================  operator-  ======================================= //
// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

/// -Z: centre and generators negated, like ContSet::uminus.
Zonotope operator-(const Zonotope &Z) {
    Zonotope S(Z.elem_rank_, Z.c_ * -1.0, Z.G_ * -1.0);
    S.id_ = Z.id_;
    S.share_tensor_shape(Z);
    return S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
