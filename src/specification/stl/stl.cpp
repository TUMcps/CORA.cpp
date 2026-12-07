// stl - the constructors of Stl
//
// Syntax:
//           StlExpr e = x[0] + 2.0 * x[1];
//           Stl phi = (e < 5.0) & ~(x[0] >= 1.0);
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <tuple>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparison with its sides arranged as CORALean's STL.Tree.compare does: a number stays on
/// the right, one on the left swaps the sides, two expressions become e1 - e2 op 0.
std::tuple<StlCmp, StlExpr, StlExpr> aux_arrange(StlCmp op, const StlExpr &e1, const StlExpr &e2) {
    if (e2.kind() == StlExprKind::number) {
        return {op, e1, e2};
    }
    if (e1.kind() == StlExprKind::number) {
        return {stl_cmp_dual(op), e2, e1};
    }
    return {op, e1.minus(e2), StlExpr(0.0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlExpr::StlExpr(double c) {
    // 1. the node
    auto node = std::make_shared<Node>();
    // 2. its value
    node->value = c;
    // 3. the node is the expression
    node_ = node;
}

// A variable node: the name and the 0-based index of its state component.
StlExpr StlExpr::variable(const std::string &name, int64_t index) {
    // 1. the node
    auto node = std::make_shared<Node>();
    // 2. of kind variable
    node->kind = StlExprKind::variable;
    // 3. its name
    node->name = name;
    // 4. its state index
    node->index = index;
    // 5. the variable
    return StlExpr(std::shared_ptr<const Node>(node));
}

Stl::Stl(bool value) { node_ = StlAccess::make(value ? StlKind::true_ : StlKind::false_); }

// The comparison node; the sides are arranged as CORALean's STL.Tree.compare does.
Stl Stl::compare(StlCmp op, const StlExpr &e1, const StlExpr &e2) {
    // 1. the node of a comparison
    auto node = StlAccess::make(StlKind::comparison);
    // 2. the sides arranged
    const auto [cmp, l, r] = aux_arrange(op, e1, e2);
    // 3. operator
    node->op = cmp;
    // 4. left side
    node->e1 = l;
    // 5. right side
    node->e2 = r;
    // 6. the comparison
    return Stl(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
