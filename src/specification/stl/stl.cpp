// stl - the constructors of Stl
//
// Syntax:
//           StlExpr e = x[0] + 2.0 * x[1];   Stl phi = (e < 5.0) & ~(x[0] >= 1.0);
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/stl.m
// CORA: specification/@stl/and.m
// CORA: specification/@stl/or.m
// CORA: specification/@stl/not.m
// CORA: specification/@stl/implies.m
// CORA: specification/@stl/lt.m
// CORA: specification/@stl/le.m
// CORA: specification/@stl/gt.m
// CORA: specification/@stl/ge.m
// CORA: specification/@stl/plus.m
// CORA: specification/@stl/minus.m
// CORA: specification/@stl/times.m
// CORA: specification/@stl/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora {


// ===========================================  MAIN  =========================================== //

StlExpr::StlExpr(double c) {
    auto node = std::make_shared<Node>();
    node->value = c;
    node_ = node;
}

// A variable node: the name and the 0-based index of its state component.
StlExpr StlExpr::variable(const std::string &name, int64_t index) {
    auto node = std::make_shared<Node>();
    node->kind = StlExprKind::variable;
    node->name = name;
    node->index = index;
    return StlExpr(std::shared_ptr<const Node>(node));
}

Stl::Stl(bool value) { node_ = StlAccess::make(value ? StlKind::true_ : StlKind::false_); }

// The comparison node; the sides are arranged as CORALean's STL.Tree.compare does.
Stl Stl::compare(StlCmp op, const StlExpr &e1, const StlExpr &e2) {
    auto node = StlAccess::make(StlKind::comparison);
    const bool n1 = e1.kind() == StlExprKind::number, n2 = e2.kind() == StlExprKind::number;
    if (n2) {
        node->op = op; // a number on the right stays there
        node->e1 = e1;
        node->e2 = e2;
    } else if (n1) {
        node->op = stl_cmp_dual(op); // a number on the left swaps the sides
        node->e1 = e2;
        node->e2 = e1;
    } else {
        node->op = op; // two expressions: e1 - e2 op 0
        node->e1 = e1.minus(e2);
        node->e2 = StlExpr(0.0);
    }
    return Stl(std::shared_ptr<const Node>(node));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
