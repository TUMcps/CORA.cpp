// stl_expr_times - the product of two expressions
//
// The result is a mul node. A number is stored as the left factor, so "x*2" becomes "2*x"; if
// neither factor is a number, the factors are stored in exchanged order. The operands are shared.
//
// Syntax:
//           StlExpr e = a.times(b);
//           StlExpr e = a * b;
//
// Inputs:
//           a - the left factor, an expression (or a number converted to one)
//           b - the right factor, an expression
//
// Outputs:
//           e - the expression a*b
//
// See also: stl.h, power

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdio>
#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::times(const StlExpr &other) const {
    // check inputs
    InputChecks checks;

    // 1. the product node
    auto node = std::make_shared<Node>();
    // 2. of kind mul
    node->kind = StlExprKind::mul;
    // 3. the number comes first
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
