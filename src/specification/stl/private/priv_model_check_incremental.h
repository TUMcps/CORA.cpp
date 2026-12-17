// priv_model_check_incremental - the verdict of a formula on a reachable set by the online analyzer
//
// Syntax:
//           bool res = priv_model_check_incremental(phi, R);
//
// Inputs:
//           phi - a formula
//           R - a reachable set of one branch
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

namespace cora::specification {

/// Whether R satisfies phi, by the online analyzer of four-valued signals.
template <class S>
bool priv_model_check_incremental(const Stl &phi, const dynamics::ReachSet<S> &R);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
