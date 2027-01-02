// priv_model_check_rtl - the verdicts of a formula on a reachable set by rtl and in sampled time
//
// Syntax:
//           bool res = priv_model_check_rtl(phi, R);
//
// Inputs:
//           phi - a formula
//           R - a reachable set of one branch with a uniform step
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: model_check_reach_set

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: one method of model_check_reach_set

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

namespace cora::specification {

/// Whether R satisfies phi, by its formula of reachset temporal logic.
template <class S>
bool priv_model_check_rtl(const Stl &phi, const dynamics::ReachSet<S> &R);

/// Whether R satisfies phi, by the formula in sampled time with its predicates decided on the sets.
template <class S>
bool priv_model_check_sampled_time(const Stl &phi, const dynamics::ReachSet<S> &R);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
