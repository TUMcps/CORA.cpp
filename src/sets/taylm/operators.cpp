// operators - the operators of a Taylor model
//
// The sum, the difference, the negation, the product, the scaling by a number and the quotients
// forward to plus, minus, uminus, times and rdivide.
//
// Syntax:
//           T = A + B;
//           T = A - B;
//           T = -A;
//           T = A * B;
//           T = s * A;
//           T = A / B;
//           T = A / s;
//           T = s / A;
//
// Inputs:
//           A - a Taylor model
//           B - a Taylor model over the same variables
//           s - the factor, the divisor (nonzero) or the dividend, a real number
//
// Outputs:
//           T - the sum, the difference, the negation, the product, the scaled model or the
//             quotient
//
// See also: plus, times, rdivide

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of two Taylor models.
Taylm operator+(const Taylm &a, const Taylm &b) { return a.plus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The difference of two Taylor models.
Taylm operator-(const Taylm &a, const Taylm &b) { return a.minus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The negated Taylor model.
Taylm operator-(const Taylm &a) { return a.uminus(); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The product of two Taylor models.
Taylm operator*(const Taylm &a, const Taylm &b) { return a.times(b); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The Taylor model scaled by a number.
Taylm operator*(double s, const Taylm &a) { return a.times(s); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The quotient of two Taylor models.
Taylm operator/(const Taylm &a, const Taylm &b) { return a.rdivide(b); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The Taylor model divided by a number.
Taylm operator/(const Taylm &a, double s) { return a.rdivide(s); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// A number divided by a Taylor model.
Taylm operator/(double s, const Taylm &a) { return Taylm::rdivide(s, a); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
