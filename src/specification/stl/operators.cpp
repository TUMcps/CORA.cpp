// operators - the operators of expressions and formulas
//
// The arithmetic operators + - * build sums, differences and products of expressions, the
// comparisons < <= > >= formulas, & | ~ conjunctions, disjunctions and negations, and << writes the
// text of an expression or a formula to a stream. Each forwards to the named member.
//
// Syntax:
//           e = a + b;
//           e = a - b;
//           e = a * b;
//           phi = a < b;
//           phi = a <= b;
//           phi = a > b;
//           phi = a >= b;
//           phi = psi & chi;
//           phi = psi | chi;
//           phi = ~psi;
//           os << a;
//           os << psi;
//
// Inputs:
//           a - an expression
//           b - an expression
//           psi - a formula
//           chi - a formula
//           os - an output stream
//
// Outputs:
//           e - the sum, difference or product of the expressions
//           phi - the comparison, conjunction, disjunction or negation
//
// See also: stl.h

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <cmath>
#include <cstdio>
#include <ostream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// Prints an expression.
std::ostream &operator<<(std::ostream &os, const StlExpr &e) { return os << e.to_string(); }


// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// Prints a formula.
std::ostream &operator<<(std::ostream &os, const Stl &phi) { return os << phi.to_string(); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of two expressions.
StlExpr operator+(const StlExpr &a, const StlExpr &b) { return a.plus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The difference of two expressions.
StlExpr operator-(const StlExpr &a, const StlExpr &b) { return a.minus(b); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The product of two expressions.
StlExpr operator*(const StlExpr &a, const StlExpr &b) { return a.times(b); }


// ========================================  operator<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the first expression is less than the second.
Stl operator<(const StlExpr &a, const StlExpr &b) { return a.lt(b); }


// =======================================  operator<=  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the first expression is less than or equal to the second.
Stl operator<=(const StlExpr &a, const StlExpr &b) { return a.le(b); }


// ========================================  operator>  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the first expression is greater than the second.
Stl operator>(const StlExpr &a, const StlExpr &b) { return a.gt(b); }


// =======================================  operator>=  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the first expression is greater than or equal to the second.
Stl operator>=(const StlExpr &a, const StlExpr &b) { return a.ge(b); }


// ========================================  operator&  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The conjunction of two formulas.
Stl operator&(const Stl &a, const Stl &b) { return a.and_(b); }


// ========================================  operator|  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The disjunction of two formulas.
Stl operator|(const Stl &a, const Stl &b) { return a.or_(b); }


// ========================================  operator~  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The negation of a formula.
Stl operator~(const Stl &a) { return a.not_(); }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
