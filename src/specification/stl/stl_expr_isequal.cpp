// stl_expr_isequal - the isequal of StlExpr
//
// Syntax:
//           res = S.stl_expr_isequal(other);
//
// Inputs:
//           other - a StlExpr
//
// Outputs:
//           res - a bool
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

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
