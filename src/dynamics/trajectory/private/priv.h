// priv - the private helpers of the trajectory operations
//
// Not for callers of the class.
//
// Syntax:
//           std::vector<double> t = priv_times(t, K, time_step);
//
// See also: trajectory.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The time points: the given ones, or K of them from the sampling time.
std::vector<double> priv_times(std::vector<double> t, int64_t K,
                               const std::optional<double> &time_step);

/// The sampling time: the given one, or the average step of the time points (0 for fewer than two).
double priv_sampling_time(const std::vector<double> &t, const std::optional<double> &time_step);

/// Whether every step of the time points equals the sampling time.
bool priv_is_constant(const std::vector<double> &t, double time_step);

/// Raises if a given sampling time does not match the average step of the time points.
void priv_check_sampling(const std::vector<double> &t, const std::optional<double> &time_step);

/// Raises unless the realizations of every trajectory of x (M, S, K, n) start from one state.
void priv_check_initial_state(const std::optional<Tensor> &x);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
