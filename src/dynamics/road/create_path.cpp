// create_path - the path of pieces of constant change of the heading
//
//           a(j+1) = a(j) + d_i,   p(j+1) = p(j) + l (cos a(j), sin a(j))
//
// Syntax:
//           Road P = R.create_path(start, delta_angles, steps);
//           Road P = R.create_path(start, delta_angles, steps, segment_length);
//
// Inputs:
//           R - a road
//           start - the heading, x and y of the first point (3)
//           delta_angles - the change of the heading per segment of every piece
//           steps - the number of segments of every piece, not negative
//           segment_length - l; optional, default: the segment length of R
//
// Outputs:
//           P - the road with 1 + sum(steps) points
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/createPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForPath.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Appends `steps` segments that turn by delta each to the path.
void aux_extend(std::vector<double> &x, std::vector<double> &y, std::vector<double> &angle,
                double delta, int64_t steps, double length) {
    for (int64_t step = 0; step < steps; ++step) {
        const double a = angle.back();
        x.push_back(x.back() + length * std::cos(a));
        y.push_back(y.back() + length * std::sin(a));
        angle.push_back(a + delta);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless start has 3 entries, the pieces fit and the length is positive.
void aux_check_inputs(const Tensor &start, const std::vector<double> &delta_angles,
                      const std::vector<int64_t> &steps, double segment_length) {
    if (!(start.ndim() == 1 && start.size(0) == 3)) {
        CORA_FAIL(Error::dimension_mismatch, "start must be (heading, x, y)");
    }
    if (delta_angles.size() != steps.size()) {
        CORA_FAIL(Error::dimension_mismatch, "one number of steps per change of the heading");
    }
    for (const int64_t s : steps) {
        if (s < 0) {
            CORA_FAIL(Error::wrong_value, "the steps must not be negative");
        }
    }
    if (!(segment_length > 0.0 && std::isfinite(segment_length))) {
        CORA_FAIL(Error::wrong_value, "the segment length must be positive and finite");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Road Road::create_path(const Tensor &start, const std::vector<double> &delta_angles,
                       const std::vector<int64_t> &steps,
                       std::optional<double> segment_length) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(start, delta_angles, steps, segment_length.value_or(segment_length_));
    }

    // 1. the first point
    const std::vector<double> first = start.data();
    Road path(width_, segment_length_, deviations_);
    path.like_ = Tensor::like(start, {}, {0});
    // 2. its heading and position
    path.angle_ = {first[0]};
    path.x_ = {first[1]};
    path.y_ = {first[2]};
    // 3. every piece goes on from the last point
    for (std::size_t i = 0; i < delta_angles.size(); ++i) {
        aux_extend(path.x_, path.y_, path.angle_, delta_angles[i], steps[i],
                   segment_length.value_or(segment_length_));
    }
    // 4. the path
    return path;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
