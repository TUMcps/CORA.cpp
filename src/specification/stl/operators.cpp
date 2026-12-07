// operators - the operators of Stl
//
// See also: stl

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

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

/// Operators
/// ---------------------------------------------------------------------------------------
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
