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
//           outputs - the outputs y instead of the states x; optional, default false
//
// Outputs:
//           X - the points (M, n) (or (M, p)), or those of every time point
//
// See also: from_points, trajectory

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       01-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp
// CORA.cpp: coracpp/global/trajectory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::points_at are wrong: the array asked for, and the time
/// point against its length.
void aux_check_inputs(const std::optional<Tensor> &a, int64_t k, bool outputs) {
    if (!(a.has_value())) {
        CORA_FAIL(Error::empty_property, std::string("points_at needs the ") +
                                             (outputs ? "outputs y" : "states x") +
                                             " of the trajectories");
    }
    if (!(k >= 0 && k < a->shape()[2])) {
        CORA_FAIL(Error::wrong_value, "the time point " + std::to_string(k) + " is not in 0.." +
                                          std::to_string(a->shape()[2] - 1));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Trajectory::points_at(int64_t k, bool outputs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(outputs ? y_ : x_, k, outputs);
    }

    // 1. the array asked for
    const std::optional<Tensor> &a = outputs ? y_ : x_;

    // 2. the time point first: slicing the long axis first copies the whole run for every point
    return a->slice(2, k, k + 1).slice(1, 0, 1).reshape(Shape{M_, a->shape()[3]});
}

std::vector<Tensor> Trajectory::points(bool outputs) const {
    // check inputs
    InputChecks checks;

    // 1.a the number of time points of the array asked for: the outputs may end a step earlier
    const std::optional<Tensor> &a = outputs ? y_ : x_;
    const int64_t K = a ? a->shape()[2] : num_steps();

    // 1.b the points, none yet
    std::vector<Tensor> all;

    // 1.c room for the points of each time point
    all.reserve(std::size_t(K));

    // 2. the points of every time point
    for (int64_t k = 0; k < K; ++k) {
        all.push_back(points_at(k, outputs));
    }

    // 3. the points
    return all;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
