// trajectory - the constructor of Trajectory: the arrays brought to their batched ranks and checked
//
// u becomes (M, K_u, m), x and y (M, S, K, .); K is the most time points of any array, t is made
// from the sampling time if it is not given, and the sampling time is the mean step of t. The
// checks are CORA's: K_u is K or K - 1, x holds every time point or only the first, y every time
// point, the realizations start from one state, t increases and agrees with the sampling time.
//
// Syntax:
//           Trajectory T(u, x, y, t, time_step, name);
//
// Inputs:
//           u, x, y - the arrays (optional), t - the times, time_step - the sampling time
//
// Outputs:
//           T - the trajectories
//
// See also: concat, uniform_time_step

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: global/classes/@trajectory/trajectory.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Shapes --------------------------------------------------------------------------------------

/// The array brought to `rank` axes by leading axes of size 1; a higher rank is refused.
Tensor aux_batched(const Tensor &a, int64_t rank, const char *what) {
    if (a.ndim() < 1 || a.ndim() > rank)
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("trajectory: ") + what +
                                                         " must have 1 to " + std::to_string(rank) +
                                                         " axes, got " + std::to_string(a.ndim()));
    std::vector<int64_t> shape = a.shape();
    // a vector is one component per time point: (K) is read as (K, 1)
    if (a.ndim() == 1) shape.push_back(1);
    while (int64_t(shape.size()) < rank) shape.insert(shape.begin(), 1);
    return a.reshape(Shape(shape));
}

/// The largest absolute spread of the initial states over the realizations, (M, S, K, n).
double aux_initial_spread(const Tensor &x) {
    const Tensor first = x.slice(2, 0, 1);
    return (first - first.slice(1, 0, 1)).abs().max().item();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if none of u, x and y is given.
void aux_check_inputs(const std::optional<Tensor> &u, const std::optional<Tensor> &x,
                      const std::optional<Tensor> &y) {
    if (!(u || x || y))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: give at least one of u, x and y"));
}

/// Raises if the sampling time does not match the average of the time points.
void aux_check_sampling(const std::optional<double> &time_step, double mean) {
    if (!(!time_step || std::abs(*time_step - mean) <= numerics::kSamplingMatch))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: time points and average sampling time do not match"));
}

/// Raises if the arrays u, x, y and the times t do not fit the K time points and M trajectories.
void aux_check_formats(const std::optional<Tensor> &u, const std::optional<Tensor> &x,
                       const std::optional<Tensor> &y, const std::vector<double> &t, int64_t K,
                       int64_t M) {
    if (!(!u || (u->shape()[1] == K || u->shape()[1] == K - 1)))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: u must have K or K - 1 time points"));
    if (!(!x || x->shape()[2] == K || x->shape()[2] == 1))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: x must have every time point or only the first"));
    if (!(!y || y->shape()[2] == K))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: y must have every time point"));
    for (const auto *a : {&u, &x, &y})
        if (!(!*a || (*a)->shape()[0] == M))
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("trajectory: u, x and y must have M trajectories"));
    if (!(!x || !y || x->shape()[1] == y->shape()[1] || x->shape()[1] == 1))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: x and y must have the same realizations"));

    // the realizations of a trajectory start from one state
    if (!(!x || aux_initial_spread(*x) < numerics::kSamplingMatch))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: the realizations must share the initial state"));
    if (!(t.empty() || int64_t(t.size()) == K))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: t must have K time points"));
    for (std::size_t i = 0; i < t.size(); ++i)
        if (!(t[i] >= 0 && (i == 0 || t[i] >= t[i - 1])))
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("trajectory: t must be nonnegative and increasing"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory::Trajectory(std::optional<Tensor> u, std::optional<Tensor> x, std::optional<Tensor> y,
                       std::vector<double> t, std::optional<double> time_step, std::string name)
    : t_(std::move(t)), name_(std::move(name)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(u, x, y);

    if (u) u_ = aux_batched(*u, 3, "u");
    if (x) x_ = aux_batched(*x, 4, "x");
    if (y) y_ = aux_batched(*y, 4, "y");
    // the counts: trajectories, realizations and time points of all arrays
    for (const auto *a : {&u_, &x_, &y_})
        if (*a) M_ = std::max(M_, (*a)->shape()[0]);
    for (const auto *a : {&x_, &y_})
        if (*a) S_ = std::max(S_, (*a)->shape()[1]);
    if (S_ == 0) S_ = 1;
    if (u_) K_ = std::max(K_, u_->shape()[1]);
    for (const auto *a : {&x_, &y_})
        if (*a) K_ = std::max(K_, (*a)->shape()[2]);
    K_ = std::max<int64_t>(K_, int64_t(t_.size()));
    // the times from the sampling time, or the sampling time from the times
    if (t_.empty() && time_step) {
        for (int64_t i = 0; i < K_; ++i) t_.push_back(double(i) * *time_step);
    }
    if (t_.size() > 1) {
        const double mean = (t_.back() - t_.front()) / double(t_.size() - 1);
        if (checks.on()) aux_check_sampling(time_step, mean);
        time_step_ = time_step.value_or(mean);
        for (std::size_t i = 1; i < t_.size(); ++i)
            constant_ =
                constant_ && std::abs(t_[i] - t_[i - 1] - time_step_) <= numerics::kSamplingMatch;
    } else {
        time_step_ = time_step.value_or(0.0);
    }

    // CORA's checks of the formats
    if (checks.on()) aux_check_formats(u_, x_, y_, t_, K_, M_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
