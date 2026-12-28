// road - a path of straight segments with lanes cut into lateral deviation segments
//
//           segment k from point p_k with heading a_k to point p_(k+1)
//
// Segments are numbered 0, ..., N-1 with N the number of points; the last has no end, so it is its
// own end. The lane of width w is cut across into D deviation segments 0, ..., D-1, segment d at
// the lateral offset (d + 1/2 - D/2) w / D to the right of the heading.
//
// Syntax:
//           Road R(width, segment_length, nr_of_deviations);
//           Road R(width, segment_length, nr_of_deviations, points, angles);
//
// Inputs:
//           width - the width of the lane [m], positive and finite
//           segment_length - the length of a segment [m], positive and finite
//           nr_of_deviations - the number of deviation segments, at least 1
//           points - the start points of the segments (N, 2), finite
//           angles - their headings (N), radians
//
// Outputs:
//           R - the road; without points it has no path yet
//
// See also: Road::create_path

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/road.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the sizes are positive and there is a deviation segment.
void aux_check_inputs(double width, double segment_length, int64_t deviations) {
    if (!(width > 0.0 && std::isfinite(width))) {
        CORA_FAIL(Error::wrong_value, "the width of the lane must be positive and finite");
    }
    if (!(segment_length > 0.0 && std::isfinite(segment_length))) {
        CORA_FAIL(Error::wrong_value, "the segment length must be positive and finite");
    }
    if (deviations < 1) {
        CORA_FAIL(Error::wrong_value, "the number of deviation segments must be at least 1");
    }
}

/// Raises unless points (N, 2) and angles (N) fit and are finite.
void aux_check_path(const Tensor &points, const Tensor &angles) {
    if (!(points.ndim() == 2 && points.size(1) == 2 && angles.ndim() == 1 &&
          points.size(0) == angles.size(0))) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (N, 2) and the angles (N)");
    }
    const std::vector<double> xy = points.data();
    const std::vector<double> a = angles.data();
    for (const std::vector<double> *values : {&xy, &a}) {
        for (const double v : *values) {
            if (!std::isfinite(v)) {
                CORA_FAIL(Error::wrong_value, "the path must be finite");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Road::Road(double width, double segment_length, int64_t nr_of_deviations)
    : width_(width), segment_length_(segment_length), deviations_(nr_of_deviations),
      like_(Tensor::zeros({0})) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(width, segment_length, nr_of_deviations);
    }
}

Road::Road(double width, double segment_length, int64_t nr_of_deviations, const Tensor &points,
           const Tensor &angles)
    : Road(width, segment_length, nr_of_deviations) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_path(points, angles);
    }

    // 1. the points and headings, kept as numbers on the backend and dtype of the points
    const std::vector<double> xy = points.data();
    // 2. the start points
    for (std::size_t k = 0; k < xy.size(); k += 2) {
        x_.push_back(xy[k]);
        y_.push_back(xy[k + 1]);
    }
    // 3. the headings and the backend
    angle_ = angles.data();
    like_ = Tensor::like(points, {}, {0});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
