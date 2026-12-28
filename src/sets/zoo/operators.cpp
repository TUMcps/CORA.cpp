// operators - the operators of a zoo
//
// The sum, the difference, the negation, the products and the quotient forward to plus, minus,
// uminus, times and rdivide.
//
// Syntax:
//           Z = A + B;
//           Z = A - B;
//           Z = -A;
//           Z = A * B;
//           Z = s * A;
//           Z = A / B;
//
// Inputs:
//           A - the first operand, a zoo
//           B - the second operand, a zoo over the same variables
//           s - the factor, a real number
//
// Outputs:
//           Z - the sum, the difference, the negation, the product, the scaled zoo or the quotient
//
// See also: plus, minus, times, rdivide

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zoo/zoo.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of two zoos.
Zoo operator+(const Zoo &a, const Zoo &b) { return a.plus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The difference of two zoos.
Zoo operator-(const Zoo &a, const Zoo &b) { return a.minus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The negated zoo.
Zoo operator-(const Zoo &a) { return a.uminus(); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The product of two zoos.
Zoo operator*(const Zoo &a, const Zoo &b) { return a.times(b); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The zoo scaled by a number.
Zoo operator*(double s, const Zoo &a) { return a.times(s); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The quotient of two zoos.
Zoo operator/(const Zoo &a, const Zoo &b) { return a.rdivide(b); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
