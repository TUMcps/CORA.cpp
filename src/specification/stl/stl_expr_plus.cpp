// stl_expr_plus - the plus of StlExpr
//
// Syntax:
//           res = S.stl_expr_plus(other);
//
// Inputs:
//           other - a StlExpr
//
// Outputs:
//           res - a StlExpr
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

// The arithmetic: CORALean's STL.Expr.plus, minus, times, power (the operands arranged as CORA's).
StlExpr StlExpr::plus(const StlExpr &other) const {
    // 1. the sum node
    auto node = std::make_shared<Node>();
    // 2. of kind add
    node->kind = StlExprKind::add;
    // 3. a numeric left operand moves to the right
    // a numeric left operand moves to the right
    const bool swap = kind() == StlExprKind::number;
    // 4. left operand
    node->l = swap ? other.node_ : node_;
    // 5. right operand
    node->r = swap ? node_ : other.node_;
    // 6. the sum
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
