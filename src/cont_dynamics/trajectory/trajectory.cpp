// trajectory - the constructor of Trajectory: the arrays brought to their batched ranks and checked
//
//           T = (u, x, y, t): M trajectories of S realizations over K time points
//
// u becomes (M, K_u, m), x and y (M, S, K, .); K is the most time points of any array, t is made
// from the sampling time if it is not given, and the sampling time is the mean step of t. K_u is K
// or K - 1, x holds every time point or only the first, y every time point, the realizations of a
// trajectory start from one state, t increases and agrees with the sampling time.
//
// Syntax:
//           Trajectory T(u, x, y);
//           Trajectory T(u, x, y, t);
//           Trajectory T(u, x, y, t, time_step);
//           Trajectory T(u, x, y, t, time_step, name);
//           Trajectory S = Trajectory::concat(parts);
//           Trajectory R = Trajectory::from_points(x_points);
//           Trajectory R = Trajectory::from_points(x_points, t);
//           Trajectory R = Trajectory::from_points(x_points, t, time_step);
//           Trajectory R = Trajectory::from_points(x_points, t, time_step, y_points);
//
// Inputs:
//           u - the nominal inputs (M, K_u, m) with K_u = K or K - 1, or one trajectory (K_u, m);
//             default: none
//           x - the states (M, S, K_x, n) with K_x = K or 1 (only the initial state), or one run
//             (K, n);
//             default: none
//           y - the outputs (M, S, K, p), or one run (K, p); default: none
//           t - the time vector (K), nonnegative and increasing; default: from time_step
//           time_step - the sampling time; default: the mean step of t
//           name - the name of the trajectories, any string; default: empty
//           parts - the trajectories to join, with one sampling time and the same dimensions
//           x_points - the states per time point, K tensors of equal shape (..., N, n)
//           y_points - the outputs per time point, K tensors (..., N, p); default: none
//
// Outputs:
//           T - the trajectories; at least one of u, x and y is given
//           S - the trajectories of all parts as one object, the shorter ones padded with NaN
//           R - the trajectories of the points: one per row and leading index, each with one
//             realization
//
// Errors:
//           Error::wrong_input_in_constructor - none of u, x and y, an array of too many axes, a
//             count that
//             does not fit (K_u, K_x, M, S), realizations that start from different states, t that
//               is
//             decreasing or negative or of other length than K, a sampling time that does not match
//               t,
//             or no points or too few outputs in from_points
//
// See also: concat, uniform_time_step

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: global/classes/@trajectory/trajectory.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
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
#include <tuple>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Shapes --------------------------------------------------------------------------------------

/// The array brought to `rank` axes by leading axes of size 1; a higher rank is refused.
Tensor aux_batched(const Tensor &a, int64_t rank, const char *what) {
    if (a.ndim() < 1 || a.ndim() > rank) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("trajectory: ") + what +
                                                         " must have 1 to " + std::to_string(rank) +
                                                         " axes, got " + std::to_string(a.ndim()));
    }
    std::vector<int64_t> shape = a.shape();
    // a vector is one component per time point: (K) is read as (K, 1)
    if (a.ndim() == 1) {
        shape.push_back(1);
    }
    while (int64_t(shape.size()) < rank) {
        shape.insert(shape.begin(), 1);
    }
    return a.reshape(Shape(shape));
}

/// The largest absolute spread of the initial states over the realizations, (M, S, K, n).
double aux_initial_spread(const Tensor &x) {
    const Tensor first = x.slice(2, 0, 1);
    return (first - first.slice(1, 0, 1)).abs().max().item();
}


/// The number of trajectories M, realizations S and time points K of the arrays u, x, y (each
/// batched or not given) and of nt time points.
std::tuple<int64_t, int64_t, int64_t> aux_counts(const std::optional<Tensor> &u,
                                                 const std::optional<Tensor> &x,
                                                 const std::optional<Tensor> &y, std::size_t nt) {
    int64_t M = 0, S = 0, K = 0;
    for (const auto *a : {&u, &x, &y}) {
        if (*a) {
            M = std::max(M, (*a)->shape()[0]);
        }
    }
    for (const auto *a : {&x, &y}) {
        if (*a) {
            S = std::max(S, (*a)->shape()[1]);
        }
    }
    if (S == 0) {
        S = 1;
    }
    if (u) {
        K = std::max(K, (*u).shape()[1]);
    }
    for (const auto *a : {&x, &y}) {
        if (*a) {
            K = std::max(K, (*a)->shape()[2]);
        }
    }
    return {M, S, std::max<int64_t>(K, int64_t(nt))};
}

/// The time points: the given ones, or K of them from the sampling time.
std::vector<double> aux_times(std::vector<double> t, int64_t K,
                              const std::optional<double> &time_step) {
    if (t.empty() && time_step) {
        for (int64_t i = 0; i < K; ++i) {
            t.push_back(double(i) * *time_step);
        }
    }
    return t;
}

/// The average step of the time points (more than one).
double aux_mean_step(const std::vector<double> &t) {
    return (t.back() - t.front()) / double(t.size() - 1);
}

/// The sampling time: the given one, or the average step of the time points (0 for fewer than two).
double aux_sampling_time(const std::vector<double> &t, const std::optional<double> &time_step) {
    return time_step.value_or(t.size() > 1 ? aux_mean_step(t) : 0.0);
}

/// Whether every step of the time points equals the sampling time.
bool aux_is_constant(const std::vector<double> &t, double time_step) {
    bool constant = true;
    for (std::size_t i = 1; i < t.size(); ++i) {
        constant = constant && std::abs(t[i] - t[i - 1] - time_step) <= numerics::kSamplingMatch;
    }
    return constant;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the sampling time does not match the average of the time points.
void aux_check_sampling(const std::optional<double> &time_step, double mean) {
    if (!(!time_step || std::abs(*time_step - mean) <= numerics::kSamplingMatch)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: time points and average sampling time do not match"));
    }
}

/// Raises if the arrays u, x, y and the times t do not fit the K time points and M trajectories.
void aux_check_formats(const std::optional<Tensor> &u, const std::optional<Tensor> &x,
                       const std::optional<Tensor> &y, const std::vector<double> &t, int64_t K,
                       int64_t M) {
    if (!(!u || (u->shape()[1] == K || u->shape()[1] == K - 1))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: u must have K or K - 1 time points"));
    }
    if (!(!x || x->shape()[2] == K || x->shape()[2] == 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: x must have every time point or only the first"));
    }
    if (!(!y || y->shape()[2] == K)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: y must have every time point"));
    }
    for (const auto *a : {&u, &x, &y}) {
        if (!(!*a || (*a)->shape()[0] == M)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("trajectory: u, x and y must have M trajectories"));
        }
    }
    if (!(!x || !y || x->shape()[1] == y->shape()[1] || x->shape()[1] == 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: x and y must have the same realizations"));
    }

    // the realizations of a trajectory start from one state
    if (!(!x || aux_initial_spread(*x) < numerics::kSamplingMatch)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: the realizations must share the initial state"));
    }
    if (!(t.empty() || int64_t(t.size()) == K)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: t must have K time points"));
    }
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!(t[i] >= 0 && (i == 0 || t[i] >= t[i - 1]))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("trajectory: t must be nonnegative and increasing"));
        }
    }
}

/// Raises if none of u, x and y is given, or the arrays, the time points and the sampling time do
/// not fit each other.
void aux_check_inputs(const std::optional<Tensor> &u, const std::optional<Tensor> &x,
                      const std::optional<Tensor> &y, const std::vector<double> &t,
                      const std::optional<double> &time_step) {
    if (!(u || x || y)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("trajectory: give at least one of u, x and y"));
    }
    // the arrays batched, the counts and the time points that follow from them
    const std::optional<Tensor> ub = u ? std::optional(aux_batched(*u, 3, "u")) : std::nullopt;
    const std::optional<Tensor> xb = x ? std::optional(aux_batched(*x, 4, "x")) : std::nullopt;
    const std::optional<Tensor> yb = y ? std::optional(aux_batched(*y, 4, "y")) : std::nullopt;
    const auto [M, S, K] = aux_counts(ub, xb, yb, t.size());
    const std::vector<double> times = aux_times(t, K, time_step);
    if (times.size() > 1) {
        aux_check_sampling(time_step, aux_mean_step(times));
    }
    aux_check_formats(ub, xb, yb, times, K, M);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory::Trajectory(std::optional<Tensor> u, std::optional<Tensor> x, std::optional<Tensor> y,
                       std::vector<double> t, std::optional<double> time_step, std::string name)
    : t_(std::move(t)), name_(std::move(name)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(u, x, y, t_, time_step);
    }

    // 1. the inputs, batched to (M, K, m)
    if (u) {
        u_ = aux_batched(*u, 3, "u");
    }
    // 2. the states, batched to (M, S, K, n)
    if (x) {
        x_ = aux_batched(*x, 4, "x");
    }
    // 3. the outputs, batched to (M, S, K, p)
    if (y) {
        y_ = aux_batched(*y, 4, "y");
    }
    // 4. the counts: trajectories, realizations and time points of all arrays
    std::tie(M_, S_, K_) = aux_counts(u_, x_, y_, t_.size());
    // 5. the times from the sampling time, if none are given
    t_ = aux_times(std::move(t_), K_, time_step);
    // 6. the sampling time: given, or the average step of the times
    time_step_ = aux_sampling_time(t_, time_step);
    // 7. whether every step equals the sampling time
    constant_ = aux_is_constant(t_, time_step_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
