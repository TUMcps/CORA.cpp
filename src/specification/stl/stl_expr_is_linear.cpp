// stl_expr_is_linear - whether an expression is linear in the variables
//
// Variables and numbers are linear, sums and differences of linear expressions are, a product is if
// one factor is a number and the other linear, a power never is.
//
// Syntax:
//           b = e.is_linear();
//
// Inputs:
//           e - an expression
//
// Outputs:
//           b - whether e is built from variables and numbers by sums, differences and products
//             with a number
//
// See also: stl.h, is_linear_predicate

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_node.h" // IWYU pragma: keep

#include <cmath>
#include <cstdio>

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
    case StlExprKind::fun:
        return false;
    }
    // 2. any other kind is a bug
    CORA_FAIL(Error::report_to_dev, "an unknown expression kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
