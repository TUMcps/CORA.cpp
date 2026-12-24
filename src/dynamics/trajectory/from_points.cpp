// from_points - the trajectories of the points that a simulation gives at each time point
//
// The simulations of the systems give the points x[k] (..., N, n) at time point k; the leading
// dimensions and the rows N become the trajectories, in row-major order, each with one realization.
// Raises Error::wrong_input_in_constructor if there are no points, the points have fewer than two
// axes, or the number of outputs is not the number of points.
//
// Syntax:
//           Trajectory T = Trajectory::from_points(x);
//           Trajectory T = Trajectory::from_points(x, t);
//           Trajectory T = Trajectory::from_points(x, t, time_step);
//           Trajectory T = Trajectory::from_points(x, t, time_step, y);
//
// Inputs:
//           x - the states per time point, K tensors of equal shape (..., N, n)
//           t - the time points (K); optional, default: none, they follow from time_step
//           time_step - the sampling time, if t is empty; optional, default: none
//           y - the outputs per time point, K tensors (..., N, p); optional, default: none
//
// Outputs:
//           T - the trajectories M = N times the leading dimensions, with x (M, 1, K, n) and y (M,
//             1, K, p)
//
// See also: points_at, trajectory

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp
// CORA.cpp: coracpp/global/trajectory
// CORALean: Global/TrajectoryFloat.lean: trajectoryFromPointsFloat

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every time point as (M, 1, 1, n), joined along the time axis.
Tensor aux_stack(const std::vector<Tensor> &points) {
    const int64_t n = points[0].shape().back();
    const int64_t M = points[0].numel() / n;
    std::vector<Tensor> steps;
    steps.reserve(points.size());
    for (const Tensor &p : points) {
        steps.push_back(p.reshape(Shape{M, 1, 1, n}));
    }
    return Tensor::concat(steps, 2);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::from_points are wrong.
void aux_check_inputs(const std::vector<Tensor> &x, const std::vector<Tensor> &y) {
    if (!(!x.empty() && x[0].ndim() >= 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("from_points needs points (..., N, n) per time"));
    }
    if (!(y.empty() || y.size() == x.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("from_points needs as many outputs as points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory Trajectory::from_points(const std::vector<Tensor> &x, std::vector<double> t,
                                   std::optional<double> time_step, const std::vector<Tensor> &y) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, y);
    }

    // 1. the states and the outputs, every time point as (M, 1, 1, n) along the time axis
    return Trajectory(std::nullopt, aux_stack(x),
                      y.empty() ? std::nullopt : std::optional<Tensor>(aux_stack(y)), std::move(t),
                      time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
