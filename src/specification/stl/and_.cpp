// and_ - the conjunction of two formulas
//
// The formula whose node holds the two operands. It is temporal if either operand is.
//
// Syntax:
//           psi = phi.and_(chi);
//           psi = phi & chi;
//
// Inputs:
//           phi - a formula
//           chi - a formula
//
// Outputs:
//           psi - the formula phi & chi
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdio>
#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// Conjunction and disjunction: the node of both operands.
Stl Stl::and_(const Stl &other) const {
    // 1. a node of the conjunction
    auto node = StlAccess::make(StlKind::and_);
    // 2. left operand
    node->l = node_;
    // 3. right operand
    node->r = other.node_;
    // 4. temporal if an operand is
    node->temporal = node_->temporal || other.node_->temporal;
    // 5. the formula
    return Stl(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
