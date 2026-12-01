// stl_expr_minus - the minus of StlExpr
//
// Syntax:
//           res = S.stl_expr_minus(other);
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

StlExpr StlExpr::minus(const StlExpr &other) const {
    auto node = std::make_shared<Node>();
    node->kind = StlExprKind::sub;
    node->l = node_;
    node->r = other.node_;
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
