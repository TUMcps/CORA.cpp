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

StlExpr StlExpr::minus(const StlExpr &other) const {
    // 1. the difference node
    auto node = std::make_shared<Node>();
    // 2. of kind sub
    node->kind = StlExprKind::sub;
    // 3. left operand
    node->l = node_;
    // 4. right operand
    node->r = other.node_;
    // 5. the difference
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
