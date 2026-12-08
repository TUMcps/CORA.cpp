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

Stl priv_temporal(StlKind kind, const Stl &l, const Stl *r, const StlInterval &window) {
    auto node = StlAccess::make(kind);
    node->l = StlAccess::node(l);
    if (r != nullptr) {
        node->r = StlAccess::node(*r);
    }
    node->interval = window;
    node->temporal = true;
    return StlAccess::wrap(node);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
