// priv_step_interval - the time interval of a set over a step of a reachable set
//
// The interval is time_interval_times[k] where a jump has recorded it, else [time[k], time[k+1]]
// of an adaptive step size, else [k * time_step, (k+1) * time_step].
//
// Syntax:
//           StlInterval I = priv_step_interval(R, k);
//
// Inputs:
//           R - a reachable set
//           k - the step (0-based)
//
// Outputs:
//           I - the closed time interval of time_interval[k]
//
// See also: analyze_single, model_check_reach_set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA stores the interval with each set (R.timeInterval.time{k})

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/specification/stl_interval.h"

#include <cstddef>

namespace cora::specification {

/// The closed time interval of the set over step k of R.
template <class S>
StlInterval priv_step_interval(const dynamics::ReachSet<S> &R, std::size_t k) {
    // 1. recorded by a jump, by an adaptive step size, or by the uniform step
    if (!R.time_interval_times.empty()) {
        return {R.time_interval_times[k][0], R.time_interval_times[k][1]};
    }
    if (!R.time.empty()) {
        return {R.time[k], R.time[k + 1]};
    }
    return {static_cast<double>(k) * R.time_step, static_cast<double>(k + 1) * R.time_step};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
