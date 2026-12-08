// stl_expr_plus - the sum of two expressions
//
// The result is an add node whose operands are the two expressions. A number on the left moves to
// the right, so that "2 + x" is stored as "x + 2". The operands are shared, not copied.
//
// Syntax:
//           StlExpr e = a.plus(b);
//           StlExpr e = a + b;
//
// Inputs:
//           a - the left operand, an expression (or a number converted to one)
//           b - the right operand, an expression
//
// Outputs:
//           e - the expression a + b
//
// See also: stl.h, power

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdio>
#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::plus(const StlExpr &other) const {
    // check inputs
    InputChecks checks;

    // 1. the sum node
    auto node = std::make_shared<Node>();
    // 2. of kind add
    node->kind = StlExprKind::add;
    // 3. a numeric left operand moves to the right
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
