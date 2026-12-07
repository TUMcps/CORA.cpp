// stl_expr_times - the times of StlExpr
//
// Syntax:
//           res = S.stl_expr_times(other);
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

StlExpr StlExpr::times(const StlExpr &other) const {
    // 1. the product node
    auto node = std::make_shared<Node>();
    // 2. of kind mul
    node->kind = StlExprKind::mul;
    // 3. the number comes first
    // the number comes first; two expressions: the right one first
    const bool keep = kind() == StlExprKind::number;
    // 4. left operand
    node->l = keep ? node_ : other.node_;
    // 5. right operand
    node->r = keep ? other.node_ : node_;
    // 6. the product
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
