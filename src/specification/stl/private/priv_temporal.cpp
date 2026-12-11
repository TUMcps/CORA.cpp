// priv_temporal - a node of a temporal operator over one or two formulas and a window
//
// Syntax:
//           Stl phi = priv_temporal(StlKind::until, a, &b, window);
//
// See also: priv_temporal.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a node of a temporal operator over one or two formulas and a window

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_temporal.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/stl/private/priv_node.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

/// A node of a temporal operator over the formula l, the formula r if given, and the window.
Stl priv_temporal(StlKind kind, const Stl &l, const Stl *r, const StlInterval &window) {
    // 1. the node of the operator, with its first operand
    auto node = StlAccess::make(kind);
    node->l = StlAccess::node(l);
    // 2. the second operand, if given
    if (r != nullptr) {
        node->r = StlAccess::node(*r);
    }
    // 3. the window of the operator, marked as temporal
    node->interval = window;
    node->temporal = true;
    // 4. the formula of the node
    return StlAccess::wrap(node);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
