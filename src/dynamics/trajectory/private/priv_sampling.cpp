// priv_sampling - the sampling of a trajectory in rounded arithmetic
//
// The times from a sampling time, the sampling time as the average step, the constant-step flag and
// the two checks within numerics::kSamplingMatch. No theorem covers them.
//
// Syntax:
//           std::vector<double> t = priv_times(t, K, time_step);
//           double dt = priv_sampling_time(t, time_step);
//           bool constant = priv_is_constant(t, dt);
//           priv_check_sampling(t, time_step);
//           priv_check_initial_state(x);
//
// Inputs:
//           t - the time points
//           K - the number of time points
//           time_step - the sampling time, or none
//           x - the states (M, S, K, n), or none
//
// Outputs:
//           t - the time points
//           dt - the sampling time
//           constant - whether every step equals it
//
// See also: Trajectory::Trajectory

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/trajectory/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest absolute spread of the initial states over the realizations, (M, S, K, n).
double aux_initial_spread(const Tensor &x) {
    const Tensor first = x.slice(2, 0, 1);
    return (first - first.slice(1, 0, 1)).abs().max().item();
}

/// The average step of the time points (more than one).
double aux_mean_step(const std::vector<double> &t) {
    return (t.back() - t.front()) / double(t.size() - 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_times(std::vector<double> t, int64_t K,
                               const std::optional<double> &time_step) {
    // 1. without given times, K multiples of the sampling time
    if (t.empty() && time_step) {
        for (int64_t i = 0; i < K; ++i) {
            t.push_back(double(i) * *time_step);
        }
    }
    // 2. the times
    return t;
}

double priv_sampling_time(const std::vector<double> &t, const std::optional<double> &time_step) {
    // 1. the given one, else the average step
    return time_step.value_or(t.size() > 1 ? aux_mean_step(t) : 0.0);
}

bool priv_is_constant(const std::vector<double> &t, double time_step) {
    // 1. no step off yet
    bool constant = true;
    // 2. every step against the sampling time
    for (std::size_t i = 1; i < t.size(); ++i) {
        constant = constant && std::abs(t[i] - t[i - 1] - time_step) <= numerics::kSamplingMatch;
    }
    // 3. whether all match
    return constant;
}

void priv_check_sampling(const std::vector<double> &t, const std::optional<double> &time_step) {
    // 1. a given sampling time against the average step
    if (!(t.size() < 2 || !time_step ||
          std::abs(*time_step - aux_mean_step(t)) <= numerics::kSamplingMatch)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("time points and average sampling time do not match"));
    }
}

void priv_check_initial_state(const std::optional<Tensor> &x) {
    // 1. the spread of the initial states
    if (!(!x || aux_initial_spread(*x) < numerics::kSamplingMatch)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the realizations must share the initial state"));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
