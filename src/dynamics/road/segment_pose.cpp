// segment_pose - the center of a deviation segment and the heading of its segment
//
//           c = (p_k + p_(k+1)) / 2 + (d + 1/2 - D/2) (w / D) n(a_k)
//
// n(a) = (cos(a - pi/2), sin(a - pi/2)) points to the right of the heading a. The last segment
// is its own end.
//
// Syntax:
//           auto [c, angle] = R.segment_pose(segment, deviation);
//
// Inputs:
//           R - a road
//           segment - 0 ... N - 1
//           deviation - 0 ... D - 1
//
// Outputs:
//           c - the center (2)
//           angle - the heading a_k (1)
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segData.m
// CORA: discrDynamics/ProbOccupancyPrediction/segmentData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, double> Road::segment_pose(int64_t segment, int64_t deviation) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_indices({segment}, nr_of_segments(), "segment");
        priv_check_indices({deviation}, deviations_, "deviation segment");
    }

    // 1. the middle of the chord, the last segment being its own end
    const auto i = std::size_t(segment);
    const std::size_t end = segment + 1 < nr_of_segments() ? i + 1 : i;
    const double x = x_[i] + 0.5 * (x_[end] - x_[i]);
    // 2. and across
    const double y = y_[i] + 0.5 * (y_[end] - y_[i]);
    // 3. moved across the lane
    const double across = angle_[i] - 0.5 * std::numbers::pi;
    const double step = width_ / double(deviations_);
    const double offset = double(deviation) + 0.5 - 0.5 * double(deviations_);
    // 4. the center and the heading
    const Tensor center = Tensor::like(
        like_, {x + offset * (std::cos(across) * step), y + offset * (std::sin(across) * step)},
        {2});
    return {center, angle_[i]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
