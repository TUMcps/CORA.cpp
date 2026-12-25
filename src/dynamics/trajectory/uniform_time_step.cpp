// uniform_time_step - trajectories resampled at the multiples of a time step
//
// The new times are 0, dt, ..., floor(t_end / dt) dt; every array is interpolated linearly in time
// and extrapolated beyond the last segment, as MATLAB's interp1(..., 'linear', 'extrap'). The
// interpolation is one matrix (K_new, K) of weights applied to the time axis, so it runs on the
// device of the data and passes gradients. Inputs with K - 1 points repeat their last one first.
//
// Syntax:
//           T2 = T.uniform_time_step();
//           T2 = T.uniform_time_step(0.1);
//
// Inputs:
//           T - trajectories with a time vector, time_step - the new step (default: the mean step)
//
// Outputs:
//           T2 - the trajectories at the new times (T itself if its steps are uniform already)
//
// See also: data_points

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/classes/@trajectory/uniformTimeStepSize.m
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The weights (K_new, K) of linear interpolation from the times t to the times q, extrapolated.
std::vector<double> aux_weights(const std::vector<double> &t, const std::vector<double> &q) {
    const std::size_t K = t.size();
    std::vector<double> W(q.size() * K, 0.0);
    for (std::size_t r = 0; r < q.size(); ++r) {
        // the segment [t_i, t_i+1] that holds q, or the first or last one beyond the ends
        std::size_t i = std::upper_bound(t.begin(), t.end(), q[r]) - t.begin();
        i = std::clamp<std::size_t>(i, 1, K - 1) - 1;
        const double span = t[i + 1] - t[i];
        const double s = span > 0 ? (q[r] - t[i]) / span : 0.0;
        W[r * K + i] += 1.0 - s;
        W[r * K + i + 1] += s;
    }
    return W;
}


/// Whether every step of the time points t equals dt, up to the machine precision (CORA keeps such
/// a trajectory).
bool aux_is_uniform(const std::vector<double> &t, double dt) {
    bool uniform = true;
    for (std::size_t i = 1; i < t.size(); ++i) {
        uniform = uniform && std::abs(t[i] - t[i - 1] - dt) < machine_eps();
    }
    return uniform;
}

/// The uniform grid 0, dt, 2 dt, ... up to the last time point t_end.
std::vector<double> aux_grid(double t_end, double dt) {
    std::vector<double> q;
    // past an int the grid would not fit in memory, and past 2^63 the conversion wraps to none
    if (!(t_end / dt < 2147483647.0)) {
        CORA_FAIL(Error::wrong_value, std::string("the time step is too small for the times"));
    }
    const auto count = int64_t(std::floor(t_end / dt));
    for (int64_t i = 0; i <= count; ++i) {
        q.push_back(double(i) * dt);
    }
    return q;
}

/// The array a (time axis the one before the last) interpolated to the new time points by the
/// weights W (K_new, K).
Tensor aux_resample(const Tensor &a, const std::vector<double> &W, int64_t K_new, int64_t K) {
    return Tensor::like(a, W, {K_new, K}).matmul(a);
}

/// The inputs resampled; inputs of K - 1 points repeat the last one.
Tensor aux_resample_inputs(const Tensor &u, const std::vector<double> &W, int64_t K_new,
                           int64_t K) {
    Tensor full = u;
    if (full.shape()[1] < K) {
        full = Tensor::concat({full, full.slice(1, K - 2, K - 1)}, 1);
    }
    return aux_resample(full, W, K_new, K);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::uniform_time_step are wrong.
void aux_check_inputs(const std::vector<double> &t, double dt) {
    if (!(t.size() >= 2)) {
        CORA_FAIL(Error::wrong_value, std::string("needs at least two time points"));
    }
    if (!(dt > 0 && std::isfinite(dt))) {
        CORA_FAIL(Error::wrong_value, std::string("the time step must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory Trajectory::uniform_time_step(std::optional<double> time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t_, time_step.value_or(time_step_));
    }

    // 1. the time step: given, or the one of the trajectory
    const double dt = time_step.value_or(time_step_);
    // 2. a trajectory whose steps all equal dt is kept
    if (aux_is_uniform(t_, dt)) {
        return *this;
    }
    // 3. the new time points, uniform up to the last one
    const std::vector<double> q = aux_grid(t_.back(), dt);
    // 4. the weights of the interpolation to them
    const std::vector<double> W = aux_weights(t_, q);
    // 5. the inputs interpolated
    const std::optional<Tensor> u =
        u_ ? std::optional(aux_resample_inputs(*u_, W, int64_t(q.size()), K_)) : std::nullopt;
    // 6. the states interpolated, or the initial state alone
    const std::optional<Tensor> x = x_ && x_->shape()[2] == 1 ? x_
                                    : x_ && x_->shape()[2] == K_
                                        ? std::optional(aux_resample(*x_, W, int64_t(q.size()), K_))
                                        : std::nullopt;
    // 7. the outputs interpolated
    const std::optional<Tensor> y =
        y_ ? std::optional(aux_resample(*y_, W, int64_t(q.size()), K_)) : std::nullopt;
    // 8. the trajectory on the new time points
    return Trajectory(u, x, y, q, dt, name_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
