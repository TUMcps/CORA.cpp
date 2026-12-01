// points_at - the points of a Trajectory at one time point
//
// The inverse of from_points: the states (or the outputs) of the first realization of every
// trajectory at time point k.
//
// Syntax:
//           X = T.points_at(k);
//           Y = T.points_at(k, true);
//           std::vector<Tensor> all = T.points();
//
// Inputs:
//           k - the time point (0-based)
//           outputs - the outputs y instead of the states x
//
// Outputs:
//           X - the points (M, n) (or (M, p)), or those of every time point
//
// See also: from_points, trajectory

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

Tensor Trajectory::points_at(int64_t k, bool outputs) const {
    detail::Entry entry;
    // the array asked for, and the time point against its length
    const std::optional<Tensor> &a = outputs ? y_ : x_;
    CORA_CHECK(a.has_value(), Error::empty_property, [&] {
        return std::string("trajectory: points_at needs the ") +
               (outputs ? "outputs y" : "states x") + " of the trajectories";
    });
    CORA_CHECK(k >= 0 && k < a->shape()[2], Error::wrong_value, [&] {
        return "trajectory: the time point " + std::to_string(k) + " is not in 0.." +
               std::to_string(a->shape()[2] - 1);
    });
    // the time point first: slicing the long axis first copies the whole run for every point
    return a->slice(2, k, k + 1).slice(1, 0, 1).reshape(Shape{M_, a->shape()[3]});
}

std::vector<Tensor> Trajectory::points(bool outputs) const {
    detail::Entry entry;
    // the points of every time point
    std::vector<Tensor> all;
    const int64_t K = num_steps();
    all.reserve(std::size_t(K));
    for (int64_t k = 0; k < K; ++k) all.push_back(points_at(k, outputs));
    return all;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
