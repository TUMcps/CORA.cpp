// stl_expr_is_linear - the is_linear of StlExpr
//
// Syntax:
//           res = S.stl_expr_is_linear();
//
// Inputs:
//           -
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

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// A variable or number is linear, a product with a number as one factor is, a power is not.
bool StlExpr::is_linear() const {
    // 1. linear by kind
    switch (node_->kind) {
    case StlExprKind::variable:
    case StlExprKind::number:
        return true;
    case StlExprKind::add:
    case StlExprKind::sub:
        return left().is_linear() && right().is_linear();
    case StlExprKind::mul:
        // a product is linear with a number as one factor
        if (left().kind() == StlExprKind::number) {
            return right().is_linear();
        }
        return right().kind() == StlExprKind::number && left().is_linear();
    case StlExprKind::pow:
        return false;
    }
    // 2. any other kind is a bug
    CORA_FAIL(Error::report_to_dev, "is_linear: an unknown expression kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
