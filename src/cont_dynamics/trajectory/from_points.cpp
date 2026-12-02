// from_points - a Trajectory from the points of a simulation, one set of points per time point
//
// The simulations of every system give x[k] (..., N, n) at time point k; the leading dimensions and
// the rows N become the trajectories, in row-major order, each with the one realization.
//
// Syntax:
//           T = Trajectory::from_points(x);
//           T = Trajectory::from_points(x, t);
//           T = Trajectory::from_points(x, t, time_step);
//           T = Trajectory::from_points(x, t, time_step, y);
//
// Inputs:
//           x - the points per time point (K of them, equal shapes)
//           t - the time points (or empty), time_step - the sampling time if t is empty
//           y - the outputs likewise (or empty)
//           time_step - a number; optional
//
// Outputs:
//           T - the trajectories: x (M, 1, K, n) and y (M, 1, K, p)
//
// See also: points_at, trajectory

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Trajectory Trajectory::from_points(const std::vector<Tensor> &x, std::vector<double> t,
                                   std::optional<double> time_step, const std::vector<Tensor> &y) {
    detail::Entry entry;
    CORA_CHECK(!x.empty() && x[0].ndim() >= 2, Error::wrong_input_in_constructor, [] {
        return std::string("trajectory: from_points needs points (..., N, n) per time");
    });
    CORA_CHECK(y.empty() || y.size() == x.size(), Error::wrong_input_in_constructor, [] {
        return std::string("trajectory: from_points needs as many outputs as points");
    });
    // every time point as (M, 1, 1, n), joined along the time axis
    const auto stack = [](const std::vector<Tensor> &points) {
        const int64_t n = points[0].shape().back();
        const int64_t M = points[0].numel() / n;
        std::vector<Tensor> steps;
        steps.reserve(points.size());
        for (const Tensor &p : points) steps.push_back(p.reshape(Shape{M, 1, 1, n}));
        return Tensor::concat(steps, 2);
    };
    return Trajectory(std::nullopt, stack(x),
                      y.empty() ? std::nullopt : std::optional<Tensor>(stack(y)), std::move(t),
                      time_step);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
