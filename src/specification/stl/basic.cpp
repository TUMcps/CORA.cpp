// basic - the small functions of Stl: accessors and shape queries
//
// See also: stl

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ==========================================  kind  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// The accessors of an expression node.
StlExprKind StlExpr::kind() const { return node_->kind; }


// ==========================================  value  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

double StlExpr::value() const { return node_->value; }


// ==========================================  name  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

const std::string &StlExpr::name() const { return node_->name; }


// ==========================================  index  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

int64_t StlExpr::index() const { return node_->index; }


// ========================================  exponent  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

int64_t StlExpr::exponent() const { return node_->exponent; }


// ==========================================  left  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr StlExpr::left() const { return StlExpr(node_->l); }


// ==========================================  right  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr StlExpr::right() const { return StlExpr(node_->r); }


// ===========================================  lt  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl StlExpr::lt(const StlExpr &other) const { return Stl::compare(StlCmp::lt, *this, other); }


// ===========================================  le  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl StlExpr::le(const StlExpr &other) const { return Stl::compare(StlCmp::le, *this, other); }


// ===========================================  gt  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl StlExpr::gt(const StlExpr &other) const { return Stl::compare(StlCmp::gt, *this, other); }


// ===========================================  ge  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl StlExpr::ge(const StlExpr &other) const { return Stl::compare(StlCmp::ge, *this, other); }


// ==========================================  not_  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// The logic nodes remember whether a temporal operator occurs below them.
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

// The implication is ~this | other, as CORA builds it.
Stl Stl::implies(const Stl &other) const { return not_().or_(other); }


// =========================================  with_id  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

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

StlKind Stl::kind() const { return node_->kind; }


// ===========================================  lhs  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl Stl::lhs() const { return Stl(node_->l); }


// ===========================================  rhs  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

Stl Stl::rhs() const { return Stl(node_->r); }


// ========================================  expr_lhs  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr Stl::expr_lhs() const { return node_->e1; }


// ========================================  expr_rhs  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlExpr Stl::expr_rhs() const { return node_->e2; }


// ===========================================  cmp  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

StlCmp Stl::cmp() const { return node_->op; }


// ===========================================  to  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

double Stl::to() const { return node_->interval.supremum().value; }


// ========================================  temporal  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

bool Stl::temporal() const { return node_->temporal; }


// ===========================================  id  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

int64_t Stl::id() const { return node_->id; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
