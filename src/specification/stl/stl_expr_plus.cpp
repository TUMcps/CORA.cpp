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
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The arithmetic: CORALean's STL.Expr.plus, minus, times, power (the operands arranged as CORA's).
StlExpr StlExpr::plus(const StlExpr &other) const {
    auto node = std::make_shared<Node>();
    node->kind = StlExprKind::add;
    // a numeric left operand moves to the right
    const bool swap = kind() == StlExprKind::number;
    node->l = swap ? other.node_ : node_;
    node->r = swap ? node_ : other.node_;
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
