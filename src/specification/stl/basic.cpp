// basic - the accessors and the small constructors of expressions and formulas
//
// Each function has its own block below. StlExpr: kind, value, name, index, exponent, left and
// right, and the comparisons lt, le, gt and ge. Stl: not_, or_, implies, with_id, kind, lhs, rhs,
// expr_lhs, expr_rhs, cmp, to, temporal, name, atomic_proposition and id. An accessor reads the
// node without checking its kind, so it is meaningful only for a kind that has the part (value of
// a number, name of a variable or proposition, rhs of a binary operator).
//
// See also: stl.h

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/atomic_proposition.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// ==========================================  kind  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The kind of the expression.
StlExprKind StlExpr::kind() const { return node_->kind; }


// ==========================================  value  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The value of a number.
double StlExpr::value() const { return node_->value; }


// ==========================================  name  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The name of a variable, e.g. "x2".
const std::string &StlExpr::name() const { return node_->name; }


// ==========================================  index  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The index of the variable.
int64_t StlExpr::index() const { return node_->index; }


// ========================================  exponent  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The exponent of a power.
int64_t StlExpr::exponent() const { return node_->exponent; }


// ==========================================  left  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The operands of a sum, difference or product, the base of a power.
StlExpr StlExpr::left() const { return StlExpr(node_->l); }


// ==========================================  right  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The right operand of the expression.
StlExpr StlExpr::right() const { return StlExpr(node_->r); }


// ===========================================  lt  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula `this < other`: a number on the right stays there, one on the left swaps the sides
/// (dual comparison), two expressions become `this - other < 0`.
Stl StlExpr::lt(const StlExpr &other) const { return Stl::compare(StlCmp::lt, *this, other); }


// ===========================================  le  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the expression is less than or equal to another expression.
Stl StlExpr::le(const StlExpr &other) const { return Stl::compare(StlCmp::le, *this, other); }


// ===========================================  gt  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the expression is greater than another expression.
Stl StlExpr::gt(const StlExpr &other) const { return Stl::compare(StlCmp::gt, *this, other); }


// ===========================================  ge  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The formula that the expression is greater than or equal to another expression.
Stl StlExpr::ge(const StlExpr &other) const { return Stl::compare(StlCmp::ge, *this, other); }


// ==========================================  not_  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The negation ~this; the node remembers whether a temporal operator occurs below it.
Stl Stl::not_() const {
    auto node = StlAccess::make(StlKind::not_);
    node->l = node_;
    node->temporal = node_->temporal;
    return Stl(std::shared_ptr<const Node>(node));
}


// ===========================================  or_  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The disjunction with another formula.
Stl Stl::or_(const Stl &other) const {
    auto node = StlAccess::make(StlKind::or_);
    node->l = node_;
    node->r = other.node_;
    node->temporal = node_->temporal || other.node_->temporal;
    return Stl(std::shared_ptr<const Node>(node));
}


// =========================================  implies  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The implication of other: ~this | other, which has no node of its own.
Stl Stl::implies(const Stl &other) const { return not_().or_(other); }


// =========================================  with_id  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The same formula carrying the identifier id of an atomic sub-formula.
Stl Stl::with_id(int64_t id) const {
    auto node = std::make_shared<Node>(*node_);
    node->id = id;
    return Stl(std::shared_ptr<const Node>(node));
}


// ==========================================  kind  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The kind of the formula.
StlKind Stl::kind() const { return node_->kind; }


// ===========================================  lhs  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The operand of ~, finally, globally and next; the left operand of and, or, until, release.
Stl Stl::lhs() const { return Stl(node_->l); }


// ===========================================  rhs  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The right operand of the formula.
Stl Stl::rhs() const { return Stl(node_->r); }


// ========================================  expr_lhs  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The left expression of a comparison.
StlExpr Stl::expr_lhs() const { return node_->e1; }


// ========================================  expr_rhs  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The right expression of the comparison.
StlExpr Stl::expr_rhs() const { return node_->e2; }


// ===========================================  cmp  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The comparison of the formula.
StlCmp Stl::cmp() const { return node_->op; }


// ===========================================  to  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The end of the time interval.
double Stl::to() const { return node_->interval.supremum().value; }


// ========================================  temporal  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// Whether a temporal operator occurs in the formula.
bool Stl::temporal() const { return node_->temporal; }


// ==========================================  name  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The name of an atomic proposition.
const std::string &Stl::name() const { return node_->name; }


// ===================================  atomic_proposition  =================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The atomic proposition of a proposition node.
const AtomicProposition &Stl::atomic_proposition() const { return *node_->ap; }


// ===========================================  id  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// The identifier of an atomic sub-formula (0 for none).
int64_t Stl::id() const { return node_->id; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
