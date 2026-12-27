// priv_runs - the times of the steps and the runs that specifications are checked on
//
// The time of a step of a reachable set, and the runs of a trajectory object one by one.
//
// Syntax:
//           double t = priv_step_time(R, j);
//           std::vector<Run> runs = priv_runs(x, times);
//
// Inputs:
//           R - a reachable set
//           j - the index of a step time
//           x - the values (M, S, K, n) of the M trajectories with S realizations each
//           times - the times of the samples, K or more
//
// Outputs:
//           t - the time of the step
//           runs - the M S runs, the realizations of the first trajectory first
//
// See also: Specification::check, first_violation, robustness

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Trajectory keeps its runs in one array, CORA a list of objects

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <vector>

namespace cora::specification {

/// The time of step j of a reach set: stored with the step, else j times the time step.
template <class S>
double priv_step_time(const dynamics::ReachSet<S> &R, std::size_t j) {
    return R.time.empty() ? static_cast<double>(j) * R.time_step : R.time[j];
}

/// One run: its points (K, n) and their times (K).
struct Run {
    Tensor points;
    std::vector<double> times;
};

/// The runs of the values x (M, S, K, n); the samples after the end of a run, which are NaN, are
/// left out.
std::vector<Run> priv_runs(const Tensor &x, const std::vector<double> &times);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
