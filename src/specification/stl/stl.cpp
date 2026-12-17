// stl - the constructors of an expression and of a formula, checked
//
//           phi = e1 op e2 | ~phi | phi & phi | phi | phi | X[a] phi | O[I] phi | phi O[I] phi
//
// A formula of signal temporal logic over the state x of a trace: true, false, the comparison of
// two arithmetic expressions (sums, differences, products and integer powers of variables and
// numbers) and the operators ~, &, |, next X, finally F, globally G (O[I] phi) and until U, release
// R (phi O[I] phi), with time windows I (the openness of their ends is ignored). implies builds ~a
// | b and has no node of its own. Both classes are immutable values that share their sub-formulas.
// StlExpr is the arithmetic and never a formula, Stl the formula, so an operation on the wrong kind
// cannot be written.
//
// Syntax:
//           StlExpr e(c);
//           StlExpr e = StlExpr::variable(name, index);
//           std::vector<StlExpr> x = StlExpr::variables(name, n);
//           StlExpr e = a + b;
//           StlExpr e = a - b;
//           StlExpr e = a * b;
//           StlExpr e = a.power(k);
//           Stl phi(value);
//           Stl phi = Stl::compare(op, a, b);
//           Stl phi = Stl::proposition(name, ap);
//           Stl phi = a < b;
//           Stl phi = a <= b;
//           Stl phi = a > b;
//           Stl phi = a >= b;
//           Stl phi = ~psi;
//           Stl phi = psi & chi;
//           Stl phi = psi | chi;
//           Stl phi = psi.implies(chi);
//           Stl phi = psi.next(delay);
//           Stl phi = psi.finally(time);
//           Stl phi = psi.globally(time);
//           Stl phi = psi.until(chi, time);
//           Stl phi = psi.release(chi, time);
//
// Inputs:
//           c - a number, the value of the expression
//           name - the name of a variable, the stem of n variables name1, ..., namen, or the name
//             of an atomic proposition; not empty
//           index - the 0-based index of the state component the variable stands for
//           n - the number of variables, at least 1 (otherwise Error::wrong_input_in_constructor)
//           a - an expression
//           b - an expression
//           k - the exponent of a power, an integer (otherwise Error::not_supported)
//           value - true or false, the formula that always or never holds
//           ap - an atomic proposition, the set of states in which it holds
//           op - the comparison:
//             StlCmp::lt   <
//             StlCmp::le   <=
//             StlCmp::gt   >
//             StlCmp::ge   >=
//           psi - a formula
//           chi - a formula
//           delay - the time to wait, non-negative, not NaN (otherwise
//             Error::wrong_input_in_constructor)
//           time - the time window of the operator, not empty (otherwise Error::wrong_value)
//
// Outputs:
//           e - the expression
//           x - the n variables, the i-th of index i - 1
//           phi - the formula; a comparison with a number on the right keeps its sides, one with a
//             number on the left swaps them (dual comparison), two expressions become a - b op 0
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
// CORALean: Specification/STL/STL.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"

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

/// The comparison with its sides arranged: a number stays on the right, one on the left swaps the
/// sides, two expressions become e1 - e2 op 0.
std::tuple<StlCmp, StlExpr, StlExpr> aux_arrange(StlCmp op, const StlExpr &e1, const StlExpr &e2) {
    if (e2.kind() == StlExprKind::number) {
        return {op, e1, e2};
    }
    if (e1.kind() == StlExprKind::number) {
        return {stl_cmp_dual(op), e2, e1};
    }
    return {op, e1.minus(e2), StlExpr(0.0)};
}

/// Raises if the name of a proposition is empty.
void aux_check_inputs(const std::string &name) {
    if (!(!name.empty())) {
        CORA_FAIL(Error::wrong_input_in_constructor, "the name of a proposition must not be empty");
    }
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

// The comparison node; the sides are arranged as aux_arrange does.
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

// The proposition node: a leaf with the name and the set, no temporal operator below.
Stl Stl::proposition(const std::string &name, const AtomicProposition &ap) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(name);
    }

    // 1. the node of a proposition
    auto node = StlAccess::make(StlKind::proposition);
    // 2. its name and set
    node->name = name;
    node->ap = std::make_shared<const AtomicProposition>(ap);
    // 3. the proposition
    return Stl(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
