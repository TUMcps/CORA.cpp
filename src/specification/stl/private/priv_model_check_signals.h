// priv_model_check_signals - the verdict of a formula on the branches of a reachable set by signals
//
// Syntax:
//           bool res = priv_model_check_signals(phi, R);
//
// Inputs:
//           phi - a formula
//           R - the branches of a reachable set
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: model_check_reach_set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: one method of model_check_reach_set

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <vector>

namespace cora::specification {

/// Whether every root-to-leaf path of the branches R satisfies phi, by three-valued signals.
template <class S>
bool priv_model_check_signals(const Stl &phi, const std::vector<dynamics::ReachSet<S>> &R);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
