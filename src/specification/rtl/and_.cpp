// and_ - the conjunction of two formulas of reachset temporal logic
//
// chi & omega holds of a sequence of reachable sets if both operands do ([1], Def. 2).
//
// Syntax:
//           psi = chi.and_(omega);
//
// Inputs:
//           chi - a formula
//           omega - a formula
//
// Outputs:
//           psi - the conjunction of chi and omega
//
// See also: rtl.h, or_
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/and.m
// CORALean: Specification/Rtl/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "specification/rtl/private/priv_rtl_node.h"

#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

Rtl Rtl::and_(const Rtl &other) const {
    // check inputs
    InputChecks checks;

    // 1. the node of the conjunction
    auto node = std::make_shared<Node>();
    node->kind = RtlKind::and_;
    // 2. its operands
    node->l = node_;
    node->r = other.node_;
    // 3. the conjunction
    return Rtl(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
