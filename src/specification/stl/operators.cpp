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

namespace cora {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

std::ostream &operator<<(std::ostream &os, const StlExpr &e) { return os << e.to_string(); }


// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

std::ostream &operator<<(std::ostream &os, const Stl &phi) { return os << phi.to_string(); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr operator+(const StlExpr &a, const StlExpr &b) { return a.plus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr operator-(const StlExpr &a, const StlExpr &b) { return a.minus(b); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr operator*(const StlExpr &a, const StlExpr &b) { return a.times(b); }


// ========================================  operator<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator<(const StlExpr &a, const StlExpr &b) { return a.lt(b); }


// =======================================  operator<=  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator<=(const StlExpr &a, const StlExpr &b) { return a.le(b); }


// ========================================  operator>  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator>(const StlExpr &a, const StlExpr &b) { return a.gt(b); }


// =======================================  operator>=  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator>=(const StlExpr &a, const StlExpr &b) { return a.ge(b); }


// ========================================  operator&  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator&(const Stl &a, const Stl &b) { return a.and_(b); }


// ========================================  operator|  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator|(const Stl &a, const Stl &b) { return a.or_(b); }


// ========================================  operator~  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl operator~(const Stl &a) { return a.not_(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
