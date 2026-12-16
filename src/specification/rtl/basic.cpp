// basic - the accessors of a formula of reachset temporal logic
//
// Each function has its own block below: kind, formula, lhs, rhs and time. An accessor reads the
// node without checking its kind, so it is meaningful only for a kind that has the part (the
// formula of an all node, the shift of a next node).
//
// See also: rtl.h

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "specification/rtl/private/priv_rtl_node.h" // IWYU pragma: keep

namespace cora::specification {


// ===========================================  MAIN  =========================================== //


// ==========================================  kind  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The kind of the formula.
RtlKind Rtl::kind() const { return node_->kind; }


// =========================================  formula  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The formula of signal temporal logic of an all node.
const Stl &Rtl::formula() const { return *node_->phi; }


// ===========================================  lhs  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The operand of next, the left operand of and and or.
Rtl Rtl::lhs() const { return Rtl(node_->l); }


// ===========================================  rhs  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The right operand of and and or.
Rtl Rtl::rhs() const { return Rtl(node_->r); }


// ==========================================  time  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The shift of a next node in steps.
double Rtl::time() const { return node_->time; }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
