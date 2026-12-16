// priv_all_prop - the times that all parents of a node have taken from its signal
//
// Syntax:
//           StlInterval P = priv_all_prop(prop);
//
// Inputs:
//           prop - for each parent, the interval up to which it has taken the signal
//
// Outputs:
//           P - [0, u] or [0, u) for the smallest end u of the intervals; empty if a parent has
//             taken nothing
//
// See also: propagate, set_propagated

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's private method getAllProp of onlineAnalyzerNode

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <vector>

namespace cora::specification {

/// The times that every parent has taken: from 0 to the smallest end, empty if one took nothing.
StlInterval priv_all_prop(const std::vector<StlInterval> &prop);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
