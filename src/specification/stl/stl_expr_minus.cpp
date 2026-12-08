// stl_expr_minus - the difference of two expressions
//
// The result is a sub node with the left operand a and the right operand b. The operands are
// shared, not copied; no reordering takes place.
//
// Syntax:
//           StlExpr e = a.minus(b);
//           StlExpr e = a - b;
//
// Inputs:
//           a - the minuend, an expression (or a number converted to one)
//           b - the subtrahend, an expression
//
// Outputs:
//           e - the expression a - b
//
// See also: stl.h, power

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdio>
#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::minus(const StlExpr &other) const {
    // check inputs
    InputChecks checks;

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
