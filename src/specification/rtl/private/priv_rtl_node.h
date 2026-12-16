// priv_rtl_node - the node of a formula of reachset temporal logic
//
// See also: rtl.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the private node of the class Rtl

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"

#include <memory>
#include <optional>

namespace cora::specification {

/// The node of a formula: its kind, the formula of an all node, the operands, the shift of a next.
struct Rtl::Node {
    RtlKind kind = RtlKind::all;
    std::optional<Stl> phi;
    std::shared_ptr<const Node> l, r;
    double time = 0;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
