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

StlExpr StlExpr::times(const StlExpr &other) const {
    auto node = std::make_shared<Node>();
    node->kind = StlExprKind::mul;
    // the number comes first; two expressions: the right one first
    const bool keep = kind() == StlExprKind::number;
    node->l = keep ? node_ : other.node_;
    node->r = keep ? other.node_ : node_;
    return StlExpr(std::shared_ptr<const Node>(node));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
