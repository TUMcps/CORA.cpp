// rtl - formulas of reachset temporal logic
//
//           psi = A phi | psi & psi | psi | psi | X[a] psi
//
// A formula of reachset temporal logic (Roehm et al. [1], Def. 2) holds of a sequence of reachable
// sets: A phi (all) holds if every state of the first set satisfies the non-temporal formula phi,
// & and | combine, and X[a] shifts by a steps. A whole a reads the set at the time point a, a + 1/2
// the set over the step from a to a + 1, so a must be a multiple of 1/2. stl2rtl of an Stl formula
// builds these formulas. The class is an immutable value that shares its sub-formulas; the
// operators & and | name and_ and or_.
//
// Syntax:
//           Rtl psi(phi);
//           Rtl psi = chi.and_(omega);
//           Rtl psi = chi.or_(omega);
//           Rtl psi = chi.next(a);
//
// Inputs:
//           phi - a formula of signal temporal logic, read on every state of a set
//           chi - a formula of reachset temporal logic
//           omega - a formula of reachset temporal logic
//           a - the shift in steps, a multiple of 1/2 (otherwise Error::wrong_value)
//
// Outputs:
//           psi - the formula
//
// See also: stl.h
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/rtl.m
// CORALean: Specification/Rtl/Rtl.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "specification/rtl/private/priv_rtl_node.h"

#include <memory>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

Rtl::Rtl(const Stl &phi) {
    // 1. the leaf all, holding the formula
    auto node = std::make_shared<Node>();
    node->phi = phi;
    // 2. the node is the formula
    node_ = node;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
