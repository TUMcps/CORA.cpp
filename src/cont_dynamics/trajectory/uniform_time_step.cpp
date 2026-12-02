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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/classes/@trajectory/uniformTimeStepSize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cora {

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


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::uniform_time_step are wrong.
void aux_check_inputs(const std::vector<double> &t) {
    if (!(t.size() >= 2))
        CORA_FAIL(Error::wrong_value,
                  std::string("uniform_time_step: needs at least two time points"));
}

/// Raises if the inputs of Trajectory::uniform_time_step are wrong.
void aux_check_late(double dt) {
    if (!(dt > 0 && std::isfinite(dt)))
        CORA_FAIL(Error::wrong_value,
                  std::string("uniform_time_step: the time step must be positive"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory Trajectory::uniform_time_step(std::optional<double> time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(t_);

    const double dt = time_step.value_or(time_step_);

    if (checks.on()) aux_check_late(dt);

    // CORA keeps a trajectory whose steps all equal dt up to eps
    bool uniform = true;
    for (std::size_t i = 1; i < t_.size(); ++i)
        uniform = uniform && std::abs(t_[i] - t_[i - 1] - dt) < machine_eps();
    if (uniform) return *this;
    std::vector<double> q;
    const auto count = int64_t(std::floor(t_.back() / dt));
    for (int64_t i = 0; i <= count; ++i) q.push_back(double(i) * dt);
    const std::vector<double> weights = aux_weights(t_, q);
    // the time axis of every array is the one before the last, where matmul applies W
    const auto resample = [&](const Tensor &a) {
        return Tensor::like(a, weights, {int64_t(q.size()), K_}).matmul(a);
    };
    std::optional<Tensor> u, x, y;
    if (u_) {
        // inputs of K - 1 points repeat the last one
        Tensor full = *u_;
        if (full.shape()[1] < K_) full = Tensor::concat({full, full.slice(1, K_ - 2, K_ - 1)}, 1);
        u = resample(full);
    }
    if (x_ && x_->shape()[2] == K_) x = resample(*x_);
    if (x_ && x_->shape()[2] == 1) x = x_;
    if (y_) y = resample(*y_);
    return Trajectory(u, x, y, q, dt, name_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
