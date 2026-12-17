// stl_expr_isequal - whether two expressions have the same structure
//
// The kinds agree; variables by name, numbers by value, powers by exponent and base, differences
// operand by operand; sums and products in either order of their operands.
//
// Syntax:
//           res = e.isequal(f);
//
// Inputs:
//           e - an expression
//           f - an expression
//
// Outputs:
//           res - whether the two expressions are equal
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <cmath>
#include <cstdio>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool StlExpr::isequal(const StlExpr &other) const {
    // 1. different kinds differ
    if (kind() != other.kind()) {
        return false;
    }
    // 2. equal by kind
    switch (kind()) {
    case StlExprKind::variable:
        return name() == other.name();
    case StlExprKind::number:
        return value() == other.value();
    case StlExprKind::pow:
        return exponent() == other.exponent() && left().isequal(other.left());
    case StlExprKind::fun:
        return name() == other.name() && left().isequal(other.left());
    case StlExprKind::sub:
        return left().isequal(other.left()) && right().isequal(other.right());
    default:
        // sums and products commute
        return (left().isequal(other.left()) && right().isequal(other.right())) ||
               (left().isequal(other.right()) && right().isequal(other.left()));
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
